use crate::error::Error;
use crate::error::Result;
use sha2::Digest;
use sha2::Sha256;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use tempfile::NamedTempFile;

pub const HUGGING_FACE_ENDPOINT: &str = "https://huggingface.co";
pub const HUGGING_FACE_CACHE_DIR: &str = ".cache/huggingface/hub";

pub fn model_path(model: &str) -> Result<PathBuf> {
    resolve(model, cache_dir()?, endpoint())
}

fn cache_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("HF_HUB_CACHE") {
        return Ok(PathBuf::from(dir));
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return Ok(PathBuf::from(home).join("hub"));
    }
    std::env::home_dir()
        .map(|home| home.join(HUGGING_FACE_CACHE_DIR))
        .ok_or_else(|| Error::Hub("no home directory for the Hugging Face cache".into()))
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").unwrap_or_else(|_| HUGGING_FACE_ENDPOINT.to_string())
}

#[derive(Debug, PartialEq)]
struct Remote<'a> {
    owner: &'a str,
    repo: &'a str,
    revision: &'a str,
    file: &'a str,
}

fn valid_component(name: &str) -> bool {
    !matches!(name, "" | "." | "..")
        && !name.contains(['/', '\\', ':', '?', '#', '%'])
        && !name.chars().any(char::is_control)
}

fn parse_spec(model: &str) -> Result<Remote<'_>> {
    let bad = || {
        Error::Hub(format!(
            "`{model}` is neither an existing file nor `owner/repo[@commit]:file`"
        ))
    };
    let (repo, file) = model.split_once(':').ok_or_else(bad)?;
    let (owner, rest) = repo.split_once('/').ok_or_else(bad)?;
    let (name, revision) = rest.split_once('@').unwrap_or((rest, "main"));
    if ![owner, name, revision].into_iter().all(valid_component)
        || !file.split('/').all(valid_component)
    {
        return Err(bad());
    }
    Ok(Remote {
        owner,
        repo: name,
        revision,
        file,
    })
}

fn resolve(model: &str, cache_dir: PathBuf, endpoint: String) -> Result<PathBuf> {
    if Path::new(model).is_file() {
        return Ok(PathBuf::from(model));
    }
    let remote = parse_spec(model)?;
    let repo_dir = cache_dir.join(format!("models--{}--{}", remote.owner, remote.repo));
    if let Some(snapshot) = cached_snapshot(&repo_dir, &remote) {
        return Ok(snapshot);
    }
    fetch(&repo_dir, &endpoint, &remote)
}

fn cached_snapshot(repo_dir: &Path, remote: &Remote<'_>) -> Option<PathBuf> {
    let commit = if remote.revision == "main" {
        std::fs::read_to_string(repo_dir.join("refs").join("main")).ok()?
    } else {
        remote.revision.to_string()
    };
    let commit = commit.trim();
    if !valid_component(commit) {
        return None;
    }
    let snapshot = repo_dir.join("snapshots").join(commit).join(remote.file);
    snapshot.is_file().then_some(snapshot)
}

fn fetch(repo_dir: &Path, endpoint: &str, remote: &Remote<'_>) -> Result<PathBuf> {
    let url = format!(
        "{endpoint}/{}/{}/resolve/{}/{}",
        remote.owner, remote.repo, remote.revision, remote.file
    );
    let head = agent(0)
        .head(&url)
        .call()
        .map_err(|e| Error::Hub(format!("HEAD {url}: {e}")))?;
    let header = |name: &str| {
        head.headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
    };
    let commit = match remote.revision {
        "main" => header("x-repo-commit")
            .ok_or_else(|| Error::Hub(format!("{url}: no x-repo-commit header")))?,
        commit => commit,
    };
    if !valid_component(commit) {
        return Err(Error::Hub("invalid commit in Hub response".into()));
    }
    let size = header("x-linked-size").and_then(|s| s.parse::<u64>().ok());
    let sha256 = header("x-linked-etag")
        .map(|etag| etag.trim_matches('"'))
        .filter(|etag| etag.len() == 64 && etag.bytes().all(|b| b.is_ascii_hexdigit()));

    let snapshot = repo_dir.join("snapshots").join(commit).join(remote.file);
    if !snapshot.is_file() {
        match sha256 {
            Some(sha256) => {
                let blob = repo_dir.join("blobs").join(sha256);
                if !blob.is_file() {
                    let size =
                        size.ok_or_else(|| Error::Hub(format!("{url}: no x-linked-size header")))?;
                    download(&agent(10), &url, &blob, Some((size, Some(sha256))))?;
                }
                link(repo_dir, &blob, &snapshot)?;
            }
            None => download(&agent(10), &url, &snapshot, size.map(|size| (size, None)))?,
        }
    }
    if remote.revision == "main" {
        write_ref(repo_dir, commit)?;
    }
    Ok(snapshot)
}

fn agent(max_redirects: u32) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .max_redirects(max_redirects)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .build(),
    )
}

fn download(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    verify: Option<(u64, Option<&str>)>,
) -> Result<()> {
    let mut out = temporary_file(dest)?;
    let response = agent
        .get(url)
        .call()
        .map_err(|e| Error::Hub(format!("GET {url}: {e}")))?;
    let mut hasher = Sha256::new();
    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 64 * 1024];
    let mut written = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        written += n as u64;
    }
    if let Some((size, sha256)) = verify {
        if written != size {
            return Err(Error::Hub(format!(
                "{url}: wrote {written} bytes, expected {size}"
            )));
        }
        if let Some(sha256) = sha256 {
            let digest: String = hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            if digest != sha256 {
                return Err(Error::Hub(format!(
                    "{url}: sha256 {digest}, expected {sha256}"
                )));
            }
        }
    }
    out.persist(dest).map_err(|e| e.error)?;
    Ok(())
}

fn temporary_file(dest: &Path) -> Result<NamedTempFile> {
    let parent = dest
        .parent()
        .ok_or_else(|| Error::Hub("missing cache directory".into()))?;
    std::fs::create_dir_all(parent)?;
    Ok(NamedTempFile::new_in(parent)?)
}

fn link(repo_dir: &Path, blob: &Path, snapshot: &Path) -> Result<()> {
    let parent = snapshot.parent().unwrap();
    std::fs::create_dir_all(parent)?;
    #[cfg(unix)]
    {
        let mut target = PathBuf::new();
        for _ in parent.strip_prefix(repo_dir).unwrap().components() {
            target.push("..");
        }
        target.push(blob.strip_prefix(repo_dir).unwrap());
        match std::os::unix::fs::symlink(target, snapshot) {
            Ok(()) => return Ok(()),
            Err(_) if snapshot.is_file() => return Ok(()),
            Err(_) => {}
        }
    }
    let copy = temporary_file(snapshot)?;
    std::fs::copy(blob, copy.path())?;
    copy.persist(snapshot).map_err(|e| e.error)?;
    Ok(())
}

fn write_ref(repo_dir: &Path, commit: &str) -> Result<()> {
    let dest = repo_dir.join("refs").join("main");
    let mut file = temporary_file(&dest)?;
    file.write_all(commit.as_bytes())?;
    file.persist(dest).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "slm-engine-hub-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn parse_spec_accepts_main_and_a_pinned_commit() {
        assert_eq!(
            parse_spec("unsloth/Qwen3.5-0.8B-GGUF:Qwen3.5-0.8B-Q4_K_M.gguf").unwrap(),
            Remote {
                owner: "unsloth",
                repo: "Qwen3.5-0.8B-GGUF",
                revision: "main",
                file: "Qwen3.5-0.8B-Q4_K_M.gguf",
            }
        );
        assert_eq!(
            parse_spec("o/r@6ab461498e2023f6e3c1baea90a8f0fe38ab64d0:f.gguf")
                .unwrap()
                .revision,
            "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0"
        );
        for bad in [
            "just-a-name",
            "owner/repo",
            "a/b/c:f",
            "owner/:file",
            ":file",
            "owner/repo:",
            "owner/repo:f:extra",
            "owner/repo@:f",
            "owner/repo:/absolute",
            "owner/repo@..:f",
            "owner/repo:dir/../f",
            "owner/repo:dir\\f",
        ] {
            assert!(parse_spec(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn resolve_returns_an_existing_file_as_is() {
        let dir = TempDir::new();
        let gguf = dir.0.join("model.gguf");
        std::fs::write(&gguf, b"gguf").unwrap();
        let path = resolve(gguf.to_str().unwrap(), dir.0.join("hf"), "unused".into()).unwrap();
        assert_eq!(path, gguf);
    }

    #[test]
    fn resolve_reuses_a_snapshot_tracked_by_refs_main() {
        let dir = TempDir::new();
        let repo_dir = dir.0.join("models--o--r");
        let snapshot = repo_dir
            .join("snapshots")
            .join("6ab461498e2023f6")
            .join("model.gguf");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"gguf").unwrap();
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), "6ab461498e2023f6\n").unwrap();

        let path = resolve(
            "o/r:model.gguf",
            dir.0.clone(),
            "https://huggingface.co".into(),
        )
        .unwrap();
        assert_eq!(path, snapshot);
    }

    #[test]
    fn resolve_reuses_a_pinned_snapshot_without_a_ref() {
        let dir = TempDir::new();
        let snapshot = dir
            .0
            .join("models--o--r")
            .join("snapshots")
            .join("6ab461498e2023f6")
            .join("model.gguf");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"gguf").unwrap();

        let path = resolve(
            "o/r@6ab461498e2023f6:model.gguf",
            dir.0.clone(),
            "https://huggingface.co".into(),
        )
        .unwrap();
        assert_eq!(path, snapshot);
    }

    #[test]
    fn resolve_rejects_a_spec_that_is_neither_file_nor_hub_id() {
        let dir = TempDir::new();
        let err = resolve(
            "not-a-file-at-all",
            dir.0.clone(),
            "https://huggingface.co".into(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::Hub(_)));
    }

    #[test]
    fn concurrent_nested_snapshots_resolve_to_a_complete_blob() {
        let dir = TempDir::new();
        let repo = dir.0.join("models--o--r");
        let blob = repo.join("blobs").join("hash");
        let snapshot = repo.join("snapshots").join("version").join("q4/model.gguf");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"gguf").unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    link(&repo, &blob, &snapshot).unwrap();
                    write_ref(&repo, "version").unwrap();
                    let path =
                        resolve("o/r:q4/model.gguf", dir.0.clone(), "unused".into()).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"gguf");
                });
            }
        });
    }
}
