use slm_engine::error::Error;
use slm_engine::gguf::Gguf;
use slm_engine::models::Model;
use slm_engine::weights::Weights;
use std::io::{Seek, Write};

#[test]
fn load_rejects_an_unknown_architecture() {
    let path = std::env::temp_dir().join(format!(
        "slm-engine-unknown-arch-{}.gguf",
        std::process::id()
    ));
    {
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();
        f.write_all(&1u64.to_le_bytes()).unwrap();
        put_string(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        put_string(&mut f, "bogus");
        while !f.stream_position().unwrap().is_multiple_of(32) {
            f.write_all(&[0]).unwrap();
        }
    }

    let gguf = Gguf::open(&path).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let err = match Model::from_gguf(&gguf, &weights) {
        Err(e) => e,
        Ok(_) => panic!("an unknown architecture must be rejected"),
    };
    assert!(matches!(err, Error::ModelConfig(_)));
    assert!(err.to_string().contains("only `qwen35` is supported"));

    std::fs::remove_file(&path).unwrap();
}

fn put_string(f: &mut impl Write, s: &str) {
    f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
    f.write_all(s.as_bytes()).unwrap();
}
