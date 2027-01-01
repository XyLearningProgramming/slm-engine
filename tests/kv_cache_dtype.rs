mod common;

use serde_json::Value;
use slm_engine::config::Config;
use slm_engine::engine::CacheSpec;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::kernels::CacheFormat;
use slm_engine::models;
use slm_engine::models::ModelConfig;
use slm_engine::models::qwen35;
use slm_engine::weights::Weights;

use common::Runner;
use common::prefill;
use common::sequence;
use common::step as run_step;
use slm_engine::engine::AsyncLLM;
use slm_engine::tokenizer::Tokenizer;

const STEPS: usize = 32;

struct Step {
    /// Greedy choice, log-probability of the token fed back and the greedy decision margin.
    id: u32,
    logprob: f64,
    gap: f64,
}

fn top_choice(logits: &[f32]) -> (u32, f64, f64) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max as f64).exp()).sum();
    let norm = sum.ln();
    let logprob = |&l: &f32| l as f64 - max as f64 - norm;
    let (mut id, mut best) = (0, f64::NEG_INFINITY);
    let mut second = f64::NEG_INFINITY;
    for (id_, &l) in logits.iter().enumerate() {
        let value = logprob(&l);
        if value > best {
            second = best;
            best = value;
            id = id_;
        } else if value > second {
            second = value;
        }
    }
    (id as u32, best, best - second)
}

fn run(
    gguf: &Gguf,
    weights: &Weights,
    format: CacheFormat,
    prompt_ids: Vec<u32>,
    history: Option<&[Step]>,
) -> Vec<Step> {
    let model = models::from_config(ModelConfig::from_gguf(gguf).unwrap(), weights).unwrap();
    let config = Config {
        memory_limit_bytes: Some(1 << 30),
        kv_cache_dtype: Some(format),
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    let mut runner = Runner::new(model, config).unwrap();

    let mut sequence = sequence(prompt_ids);
    let mut logits_row = prefill(&mut runner, &mut sequence);
    let mut steps = Vec::with_capacity(STEPS);
    for i in 0..STEPS {
        let logits = runner.logits(logits_row);
        let (id, best, gap) = top_choice(logits);
        let token = history.map_or(id, |reference| reference[i].id);
        let logprob = best + (logits[token as usize] as f64 - logits[id as usize] as f64);
        assert!(logprob.is_finite());
        steps.push(Step { id, logprob, gap });
        if i + 1 < STEPS {
            sequence.push(token);
            logits_row = run_step(&mut runner, std::slice::from_mut(&mut sequence), &[(0, 1)])[0].1;
        }
    }
    runner.free(&mut sequence);
    steps
}

#[test]
fn q4_against_f16_answers_on_the_fixed_prompts() {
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
    let state_bytes = models::from_config(ModelConfig::from_gguf(&gguf).unwrap(), &weights)
        .unwrap()
        .cache_specs()
        .into_iter()
        .find_map(|spec| match spec {
            CacheSpec::RecurrentState {
                bytes_per_sequence, ..
            } => Some(bytes_per_sequence),
            _ => None,
        })
        .unwrap();

    // The startup line's numbers for both formats, and the engine's memory.
    for format in [CacheFormat::F16, CacheFormat::Q4] {
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            kv_cache_dtype: Some(format),
            ..Config::default()
        };
        let model = models::from_config(ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let resolved = config.resolve(model.as_ref()).unwrap();
        println!(
            "{format:?}: max_model_len {}, block size {}, cache blocks {} of {} bytes, state page {} blocks, pool {} bytes",
            resolved.scheduler.max_model_len,
            resolved.cache.block_size,
            resolved.cache.num_blocks,
            resolved.cache.bytes_per_block,
            state_bytes.div_ceil(resolved.cache.bytes_per_block),
            resolved.cache.num_blocks * resolved.cache.bytes_per_block,
        );
        let memory = AsyncLLM::new(model, Tokenizer::from_gguf(&gguf).unwrap(), &config)
            .unwrap()
            .memory();
        println!(
            "{format:?}: memory model {} cache {} step {} bytes",
            memory.model_bytes, memory.cache_bytes, memory.step_bytes
        );
    }

    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    let mut total_same = 0;
    let mut total_steps = 0;
    let mut identical = 0;
    let mut aligned_same = 0;
    let mut clear = 0;
    let mut changed = 0;
    let mut all_drifts = Vec::new();
    let mut largest_gap_at_difference = 0.0f64;
    println!(
        "\n| prompt | identical | free-run agreement | first differing step | aligned drift median | aligned drift largest | gap at the first differing choice |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (p, case) in cases.iter().enumerate() {
        let prompt_ids: Vec<u32> = case["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect();
        let f16 = run(&gguf, &weights, CacheFormat::F16, prompt_ids.clone(), None);
        let aligned = run(
            &gguf,
            &weights,
            CacheFormat::Q4,
            prompt_ids.clone(),
            Some(&f16),
        );
        let first_diff = f16
            .iter()
            .zip(&aligned)
            .position(|(a, b)| a.id != b.id)
            .unwrap_or(STEPS);
        let mut drifts = Vec::with_capacity(STEPS);
        for (a, b) in f16.iter().zip(&aligned) {
            aligned_same += usize::from(a.id == b.id);
            if a.gap >= 0.3 {
                clear += 1;
                changed += usize::from(a.id != b.id);
            }
            drifts.push((a.logprob - b.logprob).abs());
        }
        // After the first disagreement a free run measures agreement between answers.
        let same = if first_diff == STEPS {
            STEPS
        } else {
            let free = run(&gguf, &weights, CacheFormat::Q4, prompt_ids, None);
            assert_eq!(
                first_diff,
                f16.iter()
                    .zip(&free)
                    .position(|(a, b)| a.id != b.id)
                    .unwrap()
            );
            f16.iter().zip(&free).filter(|(a, b)| a.id == b.id).count()
        };
        drifts.sort_by(f64::total_cmp);
        let (median, largest) = (drifts[STEPS / 2], drifts[STEPS - 1]);
        let gap = if first_diff < STEPS {
            f16[first_diff].gap
        } else {
            0.0
        };
        println!(
            "| {} | {} | {}/{} | {} | {:.4} | {:.4} | {:.4} |",
            p + 1,
            if same == STEPS { "yes" } else { "no" },
            same,
            STEPS,
            if first_diff < STEPS {
                (first_diff + 1).to_string()
            } else {
                "—".into()
            },
            median,
            largest,
            gap
        );
        identical += usize::from(same == STEPS);
        total_same += same;
        total_steps += STEPS;
        all_drifts.extend(drifts);
        largest_gap_at_difference = largest_gap_at_difference.max(gap);
    }
    assert_eq!(all_drifts.len(), cases.len() * STEPS);
    all_drifts.sort_by(f64::total_cmp);
    println!(
        "\ntotal: {identical}/8 prompts identical, {total_same}/{total_steps} free-run choices match, {aligned_same}/{total_steps} aligned choices match, {changed}/{clear} clear F16 choices change, aligned log-probability drift median {:.4}, largest {:.4}, largest gap at a first differing choice {:.4}",
        all_drifts[all_drifts.len() / 2],
        all_drifts[all_drifts.len() - 1],
        largest_gap_at_difference
    );
}
