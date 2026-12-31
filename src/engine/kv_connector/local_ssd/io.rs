use super::super::{BlockRef, ConnectorMeta, LoadResult, WorkerConnector};
use crate::config::LocalSsdConfig;
use crate::engine::KVBytes;
use crate::error::{Error, Result};
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{Builder, JoinHandle};

pub(super) struct Job {
    pub id: u64,
    pub slots: Vec<u64>,
}

struct ReadBlock {
    buffer: Vec<u8>,
    last: Option<LoadResult>,
}

struct Threads(Vec<JoinHandle<()>>);

impl Drop for Threads {
    fn drop(&mut self) {
        for thread in self.0.drain(..) {
            let _ = thread.join();
        }
    }
}

pub(super) struct Queues {
    pub read: Sender<Job>,
    pub write: Sender<Job>,
    pub loaded: Receiver<LoadResult>,
    pub stored: Receiver<(u64, bool)>,
    pub ready: Arc<AtomicBool>,
    // Drop both halves' channels before joining a thread waiting on one.
    _threads: Arc<Threads>,
}

pub(super) struct Worker {
    loads: VecDeque<BlockRef>,
    saves: VecDeque<(u64, std::vec::IntoIter<BlockRef>)>,
    staged: Vec<u64>,
    read: Receiver<ReadBlock>,
    recycle: Sender<Vec<u8>>,
    loaded: Sender<LoadResult>,
    empty: Receiver<Vec<u8>>,
    write: Sender<Vec<u8>>,
    ready: Arc<AtomicBool>,
    window: usize,
    _threads: Arc<Threads>,
}

pub(super) fn open(config: &LocalSsdConfig, block_bytes: usize) -> Result<(Queues, Worker)> {
    let slots = config.slots(block_bytes)?;
    let file = tempfile::Builder::new()
        .prefix("slm-kv-")
        .tempfile_in(&config.directory)?;
    file.as_file().set_len(slots * block_bytes as u64)?;
    // Reopen gives the reader its own cursor. The name is removed on conversion.
    let reader = file.reopen()?;
    start(reader, file.into_file(), block_bytes)
}

fn start(
    mut reader: impl Read + Seek + Send + 'static,
    mut writer: impl Write + Seek + Send + 'static,
    block_bytes: usize,
) -> Result<(Queues, Worker)> {
    let (read, reads) = channel::<Job>();
    let (write, writes) = channel::<Job>();
    let (loaded, load_results) = channel();
    let (stored, save_results) = channel();
    let (recycle, read_buffers) = channel();
    let (filled, incoming) = channel();
    let (returned, empty) = channel();
    let (outgoing, payloads) = channel::<Vec<u8>>();
    let window = LocalSsdConfig::window(block_bytes);
    // A fixed number of buffers circulate in each direction. Neither side
    // can enqueue an additional block without getting a buffer back.
    for _ in 0..window {
        recycle.send(vec![0; block_bytes]).unwrap();
        returned.send(vec![0; block_bytes]).unwrap();
    }

    let ready = Arc::new(AtomicBool::new(false));
    let readable = ready.clone();
    let read_thread = Builder::new().name("slm-ssd-read".into()).spawn(move || {
        for job in reads {
            let mut success = true;
            let length = job.slots.len();
            for (i, slot) in job.slots.into_iter().enumerate() {
                let Ok(mut buffer) = read_buffers.recv() else {
                    return;
                };
                success = success
                    && reader
                        .seek(SeekFrom::Start(slot * block_bytes as u64))
                        .and_then(|_| reader.read_exact(&mut buffer))
                        .is_ok();
                let last = (i + 1 == length).then_some(LoadResult {
                    request_id: job.id,
                    success,
                });
                if filled.send(ReadBlock { buffer, last }).is_err() {
                    return;
                }
                readable.store(true, Ordering::Release);
            }
        }
    })?;
    let writable = ready.clone();
    let write_thread = Builder::new().name("slm-ssd-write".into()).spawn(move || {
        for job in writes {
            let mut success = true;
            for slot in job.slots {
                let Ok(buffer) = payloads.recv() else { return };
                success = success
                    && writer
                        .seek(SeekFrom::Start(slot * block_bytes as u64))
                        .and_then(|_| writer.write_all(&buffer))
                        .is_ok();
                if returned.send(buffer).is_err() {
                    return;
                }
                writable.store(true, Ordering::Release);
            }
            if stored.send((job.id, success)).is_err() {
                return;
            }
            writable.store(true, Ordering::Release);
        }
    })?;
    let threads = Arc::new(Threads(vec![read_thread, write_thread]));
    Ok((
        Queues {
            read,
            write,
            loaded: load_results,
            stored: save_results,
            ready: ready.clone(),
            _threads: threads.clone(),
        },
        Worker {
            loads: VecDeque::new(),
            saves: VecDeque::new(),
            staged: Vec::new(),
            read: incoming,
            recycle,
            loaded,
            empty,
            write: outgoing,
            ready,
            window,
            _threads: threads,
        },
    ))
}

fn stopped<T>(_: T) -> Error {
    Error::Cache("SSD transfer thread stopped".into())
}

impl Worker {
    fn stage_saves(&mut self, bytes: &KVBytes) -> Result<()> {
        for _ in 0..self.window {
            let Some((id, blocks)) = self.saves.front_mut() else {
                break;
            };
            let Ok(mut buffer) = self.empty.try_recv() else {
                break;
            };
            let block = blocks.next().expect("nonempty save");
            bytes.copy_block(block.block_id, &mut buffer);
            self.write.send(buffer).map_err(stopped)?;
            if blocks.len() == 0 {
                self.staged.push(*id);
                self.saves.pop_front();
            }
        }
        Ok(())
    }
}

impl WorkerConnector for Worker {
    fn bind_connector_meta(&mut self, meta: ConnectorMeta) {
        self.loads.extend(meta.loads);
        for (id, blocks) in meta.saves {
            self.saves.push_back((id, blocks.into_iter()));
        }
    }

    fn start_load_kv(&mut self, bytes: &mut KVBytes) -> Result<()> {
        self.ready.swap(false, Ordering::AcqRel);
        self.stage_saves(bytes)?;
        self.poll_loads(bytes)
    }

    fn poll_loads(&mut self, bytes: &mut KVBytes) -> Result<()> {
        // Reads can start at admission. Only the batch owning the destinations
        // (or a later batch) may install them, after fresh pages are zeroed.
        for _ in 0..self.window {
            let Some(block) = self.loads.front() else {
                break;
            };
            let Ok(read) = self.read.try_recv() else {
                break;
            };
            bytes.write_block(block.block_id, &read.buffer);
            self.loads.pop_front();
            self.recycle.send(read.buffer).map_err(stopped)?;
            if let Some(last) = read.last {
                self.loaded.send(last).map_err(stopped)?;
            }
        }
        Ok(())
    }

    fn wait_for_save(&mut self, bytes: &KVBytes) -> Result<Vec<u64>> {
        self.stage_saves(bytes)?;
        Ok(std::mem::take(&mut self.staged))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::kv_connector::BlockKind;
    use crate::kernels::{CacheFormat, KvLayout};
    use std::io::{self, Cursor};
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(5);

    struct Gate {
        started: Sender<()>,
        resume: Receiver<()>,
    }

    impl Seek for Gate {
        fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
            self.started.send(()).unwrap();
            self.resume.recv_timeout(TIMEOUT).unwrap();
            Ok(0)
        }
    }

    impl Read for Gate {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            buf.fill(7);
            Ok(buf.len())
        }
    }

    impl Write for Gate {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            assert_eq!(buf, [5; 64]);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn transfers(queues: &Queues, worker: &mut Worker) -> KVBytes {
        let mut bytes = KVBytes::new(
            KvLayout {
                n_kv_heads: 1,
                head_dim: 2,
                block_tokens: 4,
                pages_per_block: 2,
                format: CacheFormat::F16,
            },
            64,
            vec![],
            2,
        );
        bytes.write_block(0, &[5; 64]);
        let block = |block_id| BlockRef {
            block_id,
            kind: BlockKind::KeyValue,
            hash: 11 + block_id as u128,
        };
        queues
            .read
            .send(Job {
                id: 1,
                slots: vec![0],
            })
            .unwrap();
        queues
            .write
            .send(Job {
                id: 2,
                slots: vec![1],
            })
            .unwrap();
        worker.bind_connector_meta(ConnectorMeta {
            loads: vec![block(1)],
            saves: vec![(2, vec![block(0)])],
        });
        worker.start_load_kv(&mut bytes).unwrap();
        assert_eq!(worker.wait_for_save(&bytes).unwrap(), [2]);
        // The runner can now reuse the source even while the writer is stalled.
        bytes.write_block(0, &[3; 64]);
        bytes
    }

    fn finish(queues: &Queues, worker: &mut Worker, bytes: &mut KVBytes) -> LoadResult {
        let start = Instant::now();
        loop {
            worker.start_load_kv(bytes).unwrap();
            if let Ok(load) = queues.loaded.try_recv() {
                return load;
            }
            assert!(start.elapsed() < TIMEOUT);
            std::thread::yield_now();
        }
    }

    #[test]
    fn stalled_reads_and_writes_overlap_and_leave_the_runner_free() {
        let (started, events) = channel();
        let (read, resume_read) = channel();
        let (write, resume_write) = channel();
        let (queues, mut worker) = start(
            Gate {
                started: started.clone(),
                resume: resume_read,
            },
            Gate {
                started,
                resume: resume_write,
            },
            64,
        )
        .unwrap();
        let mut bytes = transfers(&queues, &mut worker);
        events.recv_timeout(TIMEOUT).unwrap();
        events.recv_timeout(TIMEOUT).unwrap();
        worker.start_load_kv(&mut bytes).unwrap();
        assert!(worker.wait_for_save(&bytes).unwrap().is_empty());
        assert!(queues.loaded.try_recv().is_err());
        assert!(queues.stored.try_recv().is_err());
        assert_eq!(bytes.read_block(1), [0; 64]);
        read.send(()).unwrap();
        assert_eq!(
            finish(&queues, &mut worker, &mut bytes),
            LoadResult {
                request_id: 1,
                success: true
            }
        );
        assert_eq!(bytes.read_block(1), [7; 64]);
        assert!(queues.stored.try_recv().is_err());
        write.send(()).unwrap();
        assert_eq!(queues.stored.recv_timeout(TIMEOUT).unwrap(), (2, true));
    }

    #[test]
    fn short_files_report_failure_in_both_directions() {
        let (queues, mut worker) = start(Cursor::new([0; 16]), Cursor::new([0; 65]), 64).unwrap();
        let mut bytes = transfers(&queues, &mut worker);
        assert_eq!(
            finish(&queues, &mut worker, &mut bytes),
            LoadResult {
                request_id: 1,
                success: false
            }
        );
        assert_eq!(queues.stored.recv_timeout(TIMEOUT).unwrap(), (2, false));
    }
}
