use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::models::qwen35;
use slm_engine::models::qwen35::Qwen35Config;

#[test]
fn reads_the_qwen35_model_config() {
    let path = model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap();
    let gguf = Gguf::open(path).unwrap();
    let config = Qwen35Config::from_gguf(&gguf).unwrap();

    assert_eq!(config.block_count, 24);
    assert_eq!(config.context_length, 262144);
    assert_eq!(config.embedding_length, 1024);
    assert_eq!(config.feed_forward_length, 3584);
    assert_eq!(config.attention_head_count, 8);
    assert_eq!(config.attention_head_count_kv, 2);
    assert_eq!(config.attention_key_length, 256);
    assert_eq!(config.attention_value_length, 256);
    assert_eq!(config.rope_dimension_count, 64);
    assert_eq!(config.rope_dimension_sections, [11, 11, 10, 0]);
    assert_eq!(config.rope_freq_base, 10000000.0);
    assert_eq!(config.attention_layer_norm_rms_epsilon, 1e-6);
    assert_eq!(config.ssm_conv_kernel, 4);
    assert_eq!(config.ssm_state_size, 128);
    assert_eq!(config.ssm_group_count, 16);
    assert_eq!(config.ssm_time_step_rank, 16);
    assert_eq!(config.ssm_inner_size, 2048);
    assert_eq!(config.full_attention_interval, 4);
    assert_eq!(config.eos_token_id, 248046);
    assert_eq!(config.name, "Qwen3.5-0.8B");

    assert_eq!(gguf.tensors().len(), 320);
}
