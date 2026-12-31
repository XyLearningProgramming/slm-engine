use crate::error::Error;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gguf::file_error;
use memmap2::Mmap;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quant {
    F32,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl Quant {
    fn from_gguf_type(ty: u32) -> Result<Self> {
        Ok(match ty {
            0 => Self::F32,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            other => {
                return Err(Error::Gguf(format!(
                    "ggml tensor type {other} is not supported"
                )));
            }
        })
    }

    pub const fn block_values(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::Q8_0 => 32,
            _ => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }
}

/// The bytes behind tensors: the file's memory map, or a buffer in tests. It is shared, so a
/// tensor owns its view of them and a model holding tensors can move to another thread.
#[derive(Clone)]
struct Bytes(std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>);

impl Bytes {
    fn get(&self) -> &[u8] {
        AsRef::<[u8]>::as_ref(&*self.0)
    }
}

#[derive(Clone)]
pub struct Tensor {
    data: Bytes,
    start: usize,
    len: usize,
    format: Quant,
    in_dim: usize,
    out_dim: usize,
}

impl Tensor {
    pub fn format(&self) -> Quant {
        self.format
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data.get()[self.start..][..self.len]
    }

    pub fn row(&self, r: usize) -> &[u8] {
        let len = self.row_len();
        &self.bytes()[r * len..][..len]
    }

    #[cfg(test)]
    pub(crate) fn from_parts(format: Quant, in_dim: usize, out_dim: usize, bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        Self {
            data: Bytes(std::sync::Arc::new(bytes)),
            start: 0,
            len,
            format,
            in_dim,
            out_dim,
        }
    }

    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        self.bytes().chunks_exact(self.row_len())
    }

    fn row_len(&self) -> usize {
        self.in_dim / self.format.block_values() * self.format.block_bytes()
    }
}

struct Entry {
    format: Quant,
    in_dim: usize,
    out_dim: usize,
    start: usize,
    len: usize,
}

pub struct Weights {
    data: Bytes,
    tensors: HashMap<String, Entry>,
}

/// Keeps the weights in memory: every token reads the whole file, so a page evicted under a memory
/// limit is read from disk again on the next token. Locking is a request the system may refuse (a
/// limit on locked memory); a refusal leaves the mapping as it is and is said once, here.
#[cfg(unix)]
fn pin(map: &Mmap) {
    match map.lock() {
        Ok(()) => log::info!("weights locked in memory"),
        Err(error) => log::info!("weights stay mapped and may be evicted: {error}"),
    }
}

#[cfg(not(unix))]
fn pin(_: &Mmap) {}

impl Weights {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let path = gguf.path();
        // The file is never modified while it is mapped.
        let map = unsafe { Mmap::map(&gguf.file) }.map_err(|error| file_error(path, error))?;
        pin(&map);
        let data = Bytes(std::sync::Arc::new(map));
        let data_start = usize::try_from(gguf.data_offset())
            .map_err(|_| Error::Gguf("the data offset overflows usize".into()))?;
        if data_start > data.get().len() {
            return Err(Error::Gguf(
                "the tensor data starts past the end of the file".into(),
            ));
        }

        let mut tensors = HashMap::with_capacity(gguf.tensors().len());
        for t in gguf.tensors() {
            let format = Quant::from_gguf_type(t.tensor_type)?;
            let (in_dim, out_dim) = match t.dims.as_slice() {
                [i] => (
                    usize::try_from(*i)
                        .map_err(|_| Error::Gguf("a dimension overflows usize".into()))?,
                    1,
                ),
                [i, o] => (
                    usize::try_from(*i)
                        .map_err(|_| Error::Gguf("a dimension overflows usize".into()))?,
                    usize::try_from(*o)
                        .map_err(|_| Error::Gguf("a dimension overflows usize".into()))?,
                ),
                _ => {
                    return Err(Error::Gguf(format!(
                        "`{}` has {} dimensions, only 1 and 2 are supported",
                        t.name,
                        t.dims.len()
                    )));
                }
            };
            if in_dim == 0 || out_dim == 0 {
                return Err(Error::Gguf(format!("`{}` has an empty dimension", t.name)));
            }
            if in_dim % format.block_values() != 0 {
                return Err(Error::Gguf(format!(
                    "`{}` has {in_dim} values per row, not a multiple of {}",
                    t.name,
                    format.block_values()
                )));
            }
            let len = (in_dim / format.block_values())
                .checked_mul(format.block_bytes())
                .and_then(|row| row.checked_mul(out_dim))
                .ok_or_else(|| Error::Gguf(format!("`{}` overflows in size", t.name)))?;
            let start = data_start
                .checked_add(
                    usize::try_from(t.offset)
                        .map_err(|_| Error::Gguf("a tensor offset overflows usize".into()))?,
                )
                .ok_or_else(|| Error::Gguf(format!("`{}` overflows its offset", t.name)))?;
            if start
                .checked_add(len)
                .is_none_or(|end| end > data.get().len())
            {
                return Err(Error::Gguf(format!("`{}` overruns the file", t.name)));
            }
            if tensors
                .insert(
                    t.name.clone(),
                    Entry {
                        format,
                        in_dim,
                        out_dim,
                        start,
                        len,
                    },
                )
                .is_some()
            {
                return Err(Error::Gguf(format!("duplicate tensor `{}`", t.name)));
            }
        }

        Ok(Self { data, tensors })
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Gguf(format!("no tensor `{name}`")))?;
        Ok(Tensor {
            data: self.data.clone(),
            start: e.start,
            len: e.len,
            format: e.format,
            in_dim: e.in_dim,
            out_dim: e.out_dim,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.tensors.values().map(|e| e.len as u64).sum()
    }
}
