#![cfg(feature = "chat")]

use serde_json::{Value, json};
use slm_engine::chat::{ChatOptions, ChatTemplate};
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::models::qwen35::MODEL_QWEN3_5_0_8B;
use slm_engine::tokenizer::Tokenizer;

// Captured from llama.cpp b13880 /apply-template and /tokenize with the
// pinned GGUF and explicit chat_template_kwargs.enable_thinking.
#[test]
fn qwen35_matches_llama_cpp_prompt_text_and_token_ids() {
    let gguf = Gguf::open(model_path(MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let chat = ChatTemplate::from_gguf(&gguf).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    drop(gguf);
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/chat_qwen35.json")).unwrap();
    for case in cases {
        let messages = case["messages"].as_array().unwrap();
        let options = ChatOptions {
            enable_thinking: case["enable_thinking"].as_bool(),
            ..Default::default()
        };
        let prompt = chat.render(messages, options).unwrap();
        assert_eq!(prompt, case["prompt"]);
        assert_eq!(json!(tokenizer.encode(&prompt).unwrap()), case["tokens"]);
        if options.enable_thinking == Some(false) {
            assert_eq!(
                chat.render(messages, ChatOptions::default()).unwrap(),
                prompt
            );
        }
    }
}

#[test]
fn qwen35_rejects_bad_roles_and_can_omit_the_generation_prompt() {
    let gguf = Gguf::open(model_path(MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let chat = ChatTemplate::from_gguf(&gguf).unwrap();
    let user = json!({"role":"user", "content":"{{ 2 + 2 }}"});
    let system = json!({"role":"system", "content":"late"});
    let options = ChatOptions {
        add_generation_prompt: false,
        ..Default::default()
    };
    assert_eq!(
        chat.render(std::slice::from_ref(&user), options).unwrap(),
        "<|im_start|>user\n{{ 2 + 2 }}<|im_end|>\n"
    );
    let error = chat.render(&[user, system], options).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("System message must be at the beginning"),
        "{error}"
    );
}

#[test]
fn tools_and_assistant_history_are_template_inputs() {
    let gguf = Gguf::open(model_path(MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let chat = ChatTemplate::from_gguf(&gguf).unwrap();
    let messages = [
        json!({"role":"user","content":"Time in UTC?"}),
        json!({"role":"assistant","content":null,"reasoning_content":"Use clock.",
               "tool_calls":[{"function":{"name":"clock","arguments":{"zone":"UTC"}}}]}),
        json!({"role":"tool","content":"13:00"}),
    ];
    let tools = [json!({"type":"function","function":{"name":"clock"}})];
    let prompt = chat
        .render(
            &messages,
            ChatOptions {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(prompt.contains("<tools>\n{"));
    assert!(prompt.contains("<think>\nUse clock.\n</think>"));
    assert!(prompt.contains("<function=clock>\n<parameter=zone>\nUTC\n</parameter>"));
    assert!(prompt.contains("<tool_response>\n13:00\n</tool_response>"));
}
