mod common;

use serde_json::Value;
use slm_engine::config::Config;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::kernels::CacheFormat;
use slm_engine::models;
use slm_engine::models::qwen35;
use slm_engine::weights::Weights;

use common::Runner;
use common::prefill;
use common::sequence;
use common::step as run_step;

const CLEAR_GAP: f64 = 0.3;
const MEDIAN_DRIFT: f64 = 0.05;
const MAX_DRIFT: f64 = 1.0;

struct Choice {
    id: u32,
    logprob: f64,
}

#[test]
fn f16_matches_llama_cpp_token_by_token() {
    check_generation(Some(CacheFormat::F16), 0);
}

#[test]
fn default_q4_stays_within_its_measured_clear_choice_error() {
    // Four clear disagreements on the pinned histories with the original 16-value Q4 packer.
    check_generation(None, 4);
}

fn check_generation(kv_cache_dtype: Option<CacheFormat>, max_clear_misses: usize) {
    // The engine splits its operations over the available CPUs by default.
    slm_engine::kernels::set_count(slm_engine::kernels::default_count(
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    ));
    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/generation_qwen35.json")
            .expect("tests/fixtures/generation_qwen35.json is missing"),
    )
    .unwrap();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let config = Config {
        memory_limit_bytes: Some(1 << 30),
        kv_cache_dtype,
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    let format = config.cache.kv_cache_dtype;
    assert_eq!(format, kv_cache_dtype.unwrap_or(CacheFormat::Q4));
    drop(gguf);
    let mut runner = Runner::new(model, config).unwrap();

    let mut drifts = Vec::new();
    let mut disagreements = Vec::new();
    let (mut steps, mut equal, mut clear, mut clear_equal) = (0, 0, 0, 0);
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    for case in cases {
        let prompt = case["prompt"].as_str().unwrap();
        let prompt_ids = ids(case, "prompt_ids");
        let reference = ids(case, "tokens");
        assert_eq!(reference.len(), 32);
        assert_eq!(top(case).len(), 32);

        let mut sequence = sequence(prompt_ids);
        let mut logits_row = prefill(&mut runner, &mut sequence);
        for (step, (&token, top)) in reference.iter().zip(top(case)).enumerate() {
            let logits = runner.logits(logits_row);
            let ours = top_choice(logits);
            let theirs = Choice {
                id: top[0][0].as_u64().unwrap() as u32,
                logprob: top[0][1].as_f64().unwrap(),
            };
            drifts.push((logprob(logits, theirs.id) - theirs.logprob).abs());
            let gap = match top.get(1) {
                Some(second) => theirs.logprob - second[1].as_f64().unwrap(),
                None => f64::INFINITY,
            };
            steps += 1;
            equal += usize::from(ours.id == theirs.id);
            if gap >= CLEAR_GAP {
                clear += 1;
                clear_equal += usize::from(ours.id == theirs.id);
            }
            if ours.id != theirs.id && gap >= CLEAR_GAP {
                disagreements.push(format!(
                    "{prompt:?} step {step}: ours {} ({:.4}), llama.cpp {} ({:.4}), gap {gap:.4}",
                    ours.id, ours.logprob, theirs.id, theirs.logprob
                ));
            }
            sequence.push(token);
            logits_row = run_step(&mut runner, std::slice::from_mut(&mut sequence), &[(0, 1)])[0].1;
        }
        runner.free(&mut sequence);
    }

    assert_eq!(steps, 256);
    drifts.sort_by(f64::total_cmp);
    let median = drifts[drifts.len() / 2];
    let largest = drifts[drifts.len() - 1];
    println!(
        "{format:?} generation parity: {equal}/{steps} steps choose llama.cpp's token, {clear_equal}/{clear} where its top two are {CLEAR_GAP} or more apart; log-probability drift median {median:.3}, largest {largest:.3}"
    );
    assert!(
        disagreements.len() <= max_clear_misses,
        "{format:?} exceeded {max_clear_misses} clear disagreements at gap {CLEAR_GAP}:\n{}",
        disagreements.join("\n")
    );
    assert!(
        median <= MEDIAN_DRIFT,
        "log-probability drift {median:.4} above the median limit {MEDIAN_DRIFT}"
    );
    assert!(
        largest <= MAX_DRIFT,
        "log-probability drift {largest:.4} above the limit {MAX_DRIFT}"
    );
}

fn ids(case: &Value, key: &str) -> Vec<u32> {
    case[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
}

fn top(case: &Value) -> &[Value] {
    case["top"].as_array().unwrap().as_slice()
}

fn top_choice(logits: &[f32]) -> Choice {
    let id = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(id, _)| id)
        .unwrap() as u32;
    Choice {
        id,
        logprob: logprob(logits, id),
    }
}

fn logprob(logits: &[f32], id: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max as f64).exp()).sum();
    logits[id as usize] as f64 - max as f64 - sum.ln()
}
