use serde_json::Value;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::models::qwen35;
use slm_engine::tokenizer::Tokenizer;

const CONTROL: i32 = 3;

#[test]
fn tokenizer_matches_llama_cpp() {
    let fixture = std::fs::read_to_string("tests/fixtures/tokenizer_qwen35.json")
        .expect("tests/fixtures/tokenizer_qwen35.json is missing");
    let fixture: Value = serde_json::from_str(&fixture).unwrap();

    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();

    let special_tokens: Vec<&str> = gguf
        .string_array("tokenizer.ggml.tokens")
        .unwrap()
        .iter()
        .copied()
        .zip(
            gguf.i32_array("tokenizer.ggml.token_type")
                .unwrap()
                .iter()
                .copied(),
        )
        .filter(|&(_, ty)| ty == CONTROL)
        .map(|(token, _)| token)
        .collect();

    for case in fixture["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let expected: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();

        let encoded = tokenizer.encode(text).unwrap();
        assert_eq!(encoded, expected, "encode: {text:?}");

        if !special_tokens.iter().any(|token| text.contains(token)) {
            assert_eq!(
                encoded
                    .iter()
                    .map(|&id| tokenizer.token_bytes(id).unwrap())
                    .sum::<usize>(),
                text.len()
            );
            assert_eq!(
                tokenizer.decode(&encoded).unwrap(),
                text,
                "decode: {text:?}"
            );
        }
    }
}
