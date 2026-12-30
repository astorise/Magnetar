//! A weight held in half precision and a packed one in one model, on a real
//! Provider (`qualify-reduced-precision-across-models`, tasks 2.1 to 2.3; box 5
//! of #579).
//!
//! The Provider is the optimized CPU Provider (`NativeCpuProvider`): it holds a
//! dense weight whose values are all exactly F16 as its 2-byte bits (from
//! [`HALF_MIN_VALUES`] values), keeps a Q8_0 matrix packed, and declines packed
//! weights when asked to. The Reference CPU Provider holds every weight as `f32`
//! and expands a packed one at load, so it is the reference for the numbers; it
//! is not where the packed case runs.
//!
//! The model is a one-layer `qwen2` GGUF written here, sized so that three of
//! its weights are what the tasks name:
//!
//! - `ffn_gate`: 65,536 values, every one exactly F16: held in half precision;
//! - `ffn_up`: the same size with values F16 cannot hold: held as `f32`;
//! - `ffn_down`: 65,536 values as Q8_0 blocks: held packed.
//!
//! Every other weight is smaller than the compaction threshold and stays `f32`.

use crate::test_support::{
    VOCAB_SIZE, real_component_for_architecture_family, register_real_qwen_component, tensor_values,
};
use crate::tests_gguf_loading_e2e::{
    GgufTensor, build_gguf, f32_bytes, kv_string, kv_string_array, kv_uint32,
};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_provider_api::quantization::{
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS, f16_to_f32, f32_to_f16,
};
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::tokenizer::Tokenizer;
use magnetar_runtime::weight_storage::{DequantizedReason, WeightStorageForm, WeightStorageReport};
use magnetar_runtime::{
    GenerationParameters, ModelArtifactSource, ProductionGenerationRequest, ProductionLoadedModel,
    PromptInput, Provider, StopConditions, production_model_fixture,
};
use std::{fs, ops::ControlFlow, path::Path, sync::Arc};

const HIDDEN: u64 = 32;
const HEADS: u64 = 2;
const HEAD_DIMENSION: u64 = 16;
const INTERMEDIATE: u64 = 2048;
/// The values of `ffn_gate`, `ffn_up` and `ffn_down`: the least a CPU Provider
/// compacts (`COMPACT_WEIGHT_MIN_ELEMENTS`).
const MATRIX_VALUES: u64 = HIDDEN * INTERMEDIATE;
const HALF_MIN_VALUES: u64 = 65_536;
const NEW_TOKENS: usize = 6;

/// The part of a weight's canonical name that tells it from the others.
const GATE: &str = "mlp.gate_proj";
const UP: &str = "mlp.up_proj";
const DOWN: &str = "mlp.down_proj";

/// How the model is written.
#[derive(Clone, Copy)]
struct Fixture {
    /// Every value of `ffn_gate` is exactly F16. When it is not, one value is
    /// not, and the weight cannot be held in half precision.
    gate_is_half: bool,
    /// A weight written as a wrong read of it would give: the sensitivity of
    /// the comparison, not a model the Providers are asked about.
    misread: Option<Misread>,
}

/// What a Provider that read a weight in the wrong format would hold.
#[derive(Clone, Copy)]
enum Misread {
    /// The gate's values truncated to bfloat16: the low 16 bits of each `f32`
    /// cleared, which rounds each value towards zero. This is the mildest
    /// misread that can be written here; reading the F16 bits as bfloat16 bits
    /// moves the values by far more.
    GateAsBfloat16,
    /// The down matrix's block scales one F16 step off.
    DownScaleOneStepOff,
}

/// The nearest F16 value of `value`, as an `f32`.
fn to_half(value: f32) -> f32 {
    f16_to_f32(f32_to_f16(value))
}

/// `values` as Q8_0 blocks, each with its F16 scale: the encoding of GGUF.
fn q8_0_blocks(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() as u64 % Q8_0_BLOCK_ELEMENTS, 0);
    let mut bytes = Vec::new();
    for block in values.chunks(Q8_0_BLOCK_ELEMENTS as usize) {
        let largest = block
            .iter()
            .fold(0.0_f32, |largest, v| largest.max(v.abs()));
        let scale = f32_to_f16(largest / 127.0);
        let scale_value = f16_to_f32(scale);
        bytes.extend(scale.to_le_bytes());
        for value in block {
            let quantized = if scale_value == 0.0 {
                0
            } else {
                (value / scale_value).round().clamp(-127.0, 127.0) as i8
            };
            bytes.push(quantized as u8);
        }
    }
    assert_eq!(
        bytes.len() as u64,
        values.len() as u64 / Q8_0_BLOCK_ELEMENTS * Q8_0_BLOCK_BYTES
    );
    bytes
}

fn write_model(dir: &Path, fixture: Fixture) {
    let q_dim = HEADS * HEAD_DIMENSION;
    let kvs = vec![
        kv_string("general.architecture", "qwen2"),
        kv_uint32("qwen2.embedding_length", HIDDEN as u32),
        kv_uint32("qwen2.feed_forward_length", INTERMEDIATE as u32),
        kv_uint32("qwen2.block_count", 1),
        kv_uint32("qwen2.attention.head_count", HEADS as u32),
        kv_uint32("qwen2.attention.head_count_kv", HEADS as u32),
        kv_uint32("tokenizer.ggml.bos_token_id", 0),
        kv_uint32("tokenizer.ggml.eos_token_id", 1),
        kv_string("tokenizer.ggml.model", "gpt2"),
        kv_string_array(
            "tokenizer.ggml.tokens",
            &[
                "<bos>", "<eos>", "hi", "h", "i", " ", "t", "e", "r", "wo", "ld", "!", "a", "b",
                "c", "d",
            ][..VOCAB_SIZE as usize],
        ),
        kv_string_array("tokenizer.ggml.merges", &[]),
    ];
    // (seed, GGUF name, `ne`): the seed makes the values those of a
    // Hugging Face-named tensor, as the other GGUF tests do.
    let entries: Vec<(&str, &str, Vec<u64>)> = vec![
        (
            "model.embed_tokens.weight",
            "token_embd.weight",
            vec![HIDDEN, VOCAB_SIZE],
        ),
        ("model.norm.weight", "output_norm.weight", vec![HIDDEN]),
        ("lm_head.weight", "output.weight", vec![HIDDEN, VOCAB_SIZE]),
        ("l.input_layernorm", "blk.0.attn_norm.weight", vec![HIDDEN]),
        ("l.q_proj", "blk.0.attn_q.weight", vec![HIDDEN, q_dim]),
        ("l.k_proj", "blk.0.attn_k.weight", vec![HIDDEN, q_dim]),
        ("l.v_proj", "blk.0.attn_v.weight", vec![HIDDEN, q_dim]),
        ("l.o_proj", "blk.0.attn_output.weight", vec![q_dim, HIDDEN]),
        (
            "l.post_attention_layernorm",
            "blk.0.ffn_norm.weight",
            vec![HIDDEN],
        ),
        (
            "l.gate_proj",
            "blk.0.ffn_gate.weight",
            vec![HIDDEN, INTERMEDIATE],
        ),
        (
            "l.up_proj",
            "blk.0.ffn_up.weight",
            vec![HIDDEN, INTERMEDIATE],
        ),
        (
            "l.down_proj",
            "blk.0.ffn_down.weight",
            vec![INTERMEDIATE, HIDDEN],
        ),
    ];
    let tensors: Vec<GgufTensor> = entries
        .into_iter()
        .map(|(seed, name, ne)| {
            let count: u64 = ne.iter().product();
            let mut values = tensor_values(seed, count);
            if name.ends_with("ffn_gate.weight") {
                for value in &mut values {
                    *value = to_half(*value);
                    if matches!(fixture.misread, Some(Misread::GateAsBfloat16)) {
                        *value = f32::from_bits(value.to_bits() & 0xFFFF_0000);
                    }
                }
                if !fixture.gate_is_half {
                    // 0.1 is between two F16 values.
                    values[7] = 0.1;
                    assert_ne!(to_half(0.1), 0.1);
                }
            }
            if name.ends_with("ffn_up.weight") {
                // F16 cannot hold it: the weight stays `f32`.
                values[7] = 0.1;
            }
            let (ggml_type, data) = if name.ends_with("ffn_down.weight") {
                let mut blocks = q8_0_blocks(&values);
                if matches!(fixture.misread, Some(Misread::DownScaleOneStepOff)) {
                    for block in blocks.chunks_mut(Q8_0_BLOCK_BYTES as usize) {
                        let scale = u16::from_le_bytes([block[0], block[1]]) + 1;
                        block[..2].copy_from_slice(&scale.to_le_bytes());
                    }
                }
                (8, blocks)
            } else {
                (0, f32_bytes(&values))
            };
            GgufTensor {
                name: name.into(),
                ne,
                ggml_type,
                data,
            }
        })
        .collect();
    fs::write(dir.join("model.gguf"), build_gguf(&kvs, &tensors, 32)).unwrap();
}

/// The model of `dir` on `provider`, with the Qwen Component its family selects.
fn load(dir: &Path, provider: Arc<dyn Provider>) -> ProductionLoadedModel {
    register_real_qwen_component();
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.to_path_buf()),
        dir.to_path_buf(),
    );
    let ingested = GgufIngestor::new()
        .ingest(&source)
        .expect("the file ingests");
    let bytes = fs::read(dir.join("model.gguf")).unwrap();
    let artifact = magnetar_format_gguf::parse(&bytes).unwrap();
    let tokenizer = magnetar_loader_gguf::GgufTokenizer::from_gguf_metadata(
        &artifact.metadata,
        "mixed-weights",
        Some(VOCAB_SIZE),
    )
    .expect("the tokenizer builds");
    let metadata = tokenizer.metadata().clone();
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> = Arc::new(tokenizer);
    let fixture = production_model_fixture(ingested.manifest.clone(), metadata, tokenizer)
        .expect("the fixture builds");
    let component = real_component_for_architecture_family(&ingested.manifest.architecture.family);
    ProductionLoadedModel::load_with_component(
        fixture,
        ingested.payload_source.as_ref(),
        ModelTrustStore::default().trust_digest(ingested.manifest.id.digest.value.clone()),
        provider,
        Some(component),
    )
    .expect("the model loads")
}

fn reference_cpu() -> Arc<dyn Provider> {
    Arc::new(magnetar_provider_cpu::ReferenceCpuProvider::new())
}

/// The optimized CPU Provider with `f32` activations (so that the numbers are
/// those of the weights alone, as in `logit_comparison::cpu_providers`), and
/// packed weights accepted or declined.
fn native_cpu(packed_weights: bool) -> Arc<dyn Provider> {
    use magnetar_provider_cpu::native::{NativeCpuExecutor, NativeCpuProvider};
    Arc::new(NativeCpuProvider::with_executor(
        NativeCpuExecutor::with_settings(packed_weights, false, 1),
    ))
}

/// Greedy tokens and every step's logits.
fn generate(model: &mut ProductionLoadedModel) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut steps = Vec::new();
    let outcome = model
        .generate_streaming_with_logits(
            ProductionGenerationRequest {
                prompt: PromptInput::TokenIds(vec![2, 3]),
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions::default(),
                max_new_tokens: Some(NEW_TOKENS),
                max_generation_millis: None,
            },
            None,
            &mut |_| ControlFlow::Continue(()),
            &mut |logits| steps.push(logits.to_vec()),
        )
        .expect("the model generates");
    (outcome.result.output.generated_token_ids, steps)
}

/// The largest difference between two runs' logits.
fn largest_difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len(), "the same number of steps");
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(x, y)| (x - y).abs()))
        .fold(0.0, f32::max)
}

/// The form of the weight whose canonical name has `word` in it, once.
fn form_of(storage: &WeightStorageReport, word: &str) -> (String, WeightStorageForm) {
    let mut found = storage.iter().filter(|(name, _)| name.contains(word));
    let (name, weight) = found.next().unwrap_or_else(|| {
        panic!(
            "no weight named *{word}*: {:?}",
            storage.iter().map(|(name, _)| name).collect::<Vec<_>>()
        )
    });
    assert!(found.next().is_none(), "one weight is named *{word}*");
    (name.to_owned(), weight.form)
}

/// The bytes the Provider holds of the weight whose name has `word` in it.
fn held_of(model: &ProductionLoadedModel, word: &str) -> Option<u64> {
    let held = model.held_weights().expect("the Provider is asked");
    let mut found = held.iter().filter(|(name, _)| name.contains(word));
    let (_, weight) = found.next().expect("the weight is reported");
    assert!(found.next().is_none(), "one weight is named *{word}*");
    weight.held
}

/// What a run reads packed: the suite's rule (`packed_weights_quality`), a run
/// counts as packed when a weight is packed and none was dequantized.
fn counts_as_packed(storage: &WeightStorageReport) -> bool {
    let packed = storage
        .iter()
        .filter(|(_, weight)| matches!(weight.form, WeightStorageForm::Packed(_)))
        .count();
    packed > 0 && storage.dequantized().count() == 0
}

/// What a Provider holds of each weight of the model, in bytes, as it reports
/// them: the optimized CPU Provider counts the bits and the Q8_0 blocks as they
/// are (34 bytes a block of 32); the CUDA Provider counts a compact weight's
/// bits and a one-value `f32` placeholder, and a packed Q8_0 weight as 32
/// quants and an `f32` scale a block and the same placeholder.
struct Held {
    gate: u64,
    up: u64,
    down: u64,
}

/// Task 2.2 for one Provider: a half-held weight and a packed weight in one
/// model give the Reference CPU's greedy tokens and logits within `limit` of
/// them, and each weight is held in the form it was read in.
fn check_mixed_model(provider: Arc<dyn Provider>, name: &str, limit: f32, expected: Held) {
    let dir = tempfile::tempdir().unwrap();
    write_model(
        dir.path(),
        Fixture {
            gate_is_half: true,
            misread: None,
        },
    );

    let mut reference = load(dir.path(), reference_cpu());
    let (reference_tokens, reference_logits) = generate(&mut reference);
    assert_eq!(reference_tokens.len(), NEW_TOKENS);

    let mut model = load(dir.path(), provider);
    let storage = model
        .weight_storage()
        .expect("the form of every weight")
        .clone();
    eprintln!("[mixed weights] {name}: {storage}");
    for (weight_name, weight) in storage.iter() {
        eprintln!(
            "  {weight_name}: {} ({} accounted)",
            weight.form, weight.bytes
        );
    }

    // `ffn_down` is read packed, as Q8_0; nothing was dequantized, so the
    // run counts as packed.
    let (down_name, down) = form_of(&storage, DOWN);
    assert!(
        matches!(down, WeightStorageForm::Packed(_)),
        "{name}, {down_name}: {down}"
    );
    assert!(counts_as_packed(&storage), "{name}: {storage}");
    // Held as f32 instead of packed, the down matrix would give the Reference
    // CPU's logits to float rounding: only the form and the bytes held below
    // catch it, not the logits.

    // The Provider holds each in the form it is read in: the gate as half
    // precision bits, the up in four bytes a value, the down as Q8_0.
    let held = |word| held_of(&model, word);
    eprintln!(
        "[mixed weights] {name} holds: gate {:?}, up {:?}, down {:?}",
        held(GATE),
        held(UP),
        held(DOWN)
    );
    assert_eq!(held(GATE), Some(expected.gate), "{name}, gate: F16 bits");
    assert_eq!(held(UP), Some(expected.up), "{name}, up: f32");
    assert_eq!(held(DOWN), Some(expected.down), "{name}, down: Q8_0");
    assert_eq!(
        MATRIX_VALUES, HALF_MIN_VALUES,
        "the least a Provider compacts"
    );

    let (tokens, logits) = generate(&mut model);
    let difference = largest_difference(&reference_logits, &logits);
    eprintln!(
        "[mixed weights] {name}: largest logit difference from the Reference CPU: {difference:e}"
    );
    assert_eq!(tokens, reference_tokens, "{name}: the same greedy tokens");
    assert!(
        difference < limit,
        "{name}: {difference:e} from the Reference CPU, which holds every weight as f32"
    );
}

#[test]
fn a_half_held_weight_and_a_packed_weight_give_the_reference_tokens_and_logits() {
    check_mixed_model(
        native_cpu(true),
        "the optimized CPU Provider",
        LOGIT_LIMIT,
        Held {
            gate: 2 * MATRIX_VALUES,
            up: 4 * MATRIX_VALUES,
            down: MATRIX_VALUES / Q8_0_BLOCK_ELEMENTS * Q8_0_BLOCK_BYTES,
        },
    );
}

/// The same model on the CUDA Provider (task 2.4), run by
/// `.github/workflows/turboquant-kv-gains.yml` with its `mixed_weights` input
/// on the GPU runner. Without a CUDA-capable Device it says it was skipped
/// (and fails under `MAGNETAR_REQUIRE_CUDA=1`), as the other `_on_cuda` tests do.
#[test]
fn mixed_weight_storage_on_cuda() {
    let Some((cuda, _)) = crate::tests_gguf_real_checkpoint_smoke::cuda_provider() else {
        return;
    };
    let blocks = MATRIX_VALUES / Q8_0_BLOCK_ELEMENTS;
    check_mixed_model(
        cuda,
        "the CUDA Provider",
        LOGIT_LIMIT,
        Held {
            // The bits and the one-value f32 placeholder no Kernel reads.
            gate: 2 * MATRIX_VALUES + 4,
            up: 4 * MATRIX_VALUES,
            // 32 i8 quants and an f32 scale a block, and the placeholder.
            down: blocks * (Q8_0_BLOCK_ELEMENTS + 4) + 4,
        },
    );
}

/// The most the logits of a Provider may differ from the Reference CPU's.
/// Float rounding of the same sums gave 1.6e-6 (run on `main` at the commit of
/// this test); the mildest misreads that can be written, the gate's values
/// truncated to bfloat16 and the down matrix's block scales one F16 step off, gave
/// 2.2e-3 and 3.6e-4 (`a_misread_of_either_weight_moves_the_logits_by_more_than_the_limit`).
/// The CUDA Provider, whose Kernels sum on a GPU, gave 1.2e-6 on an RTX 3060
/// (run 52678369233), so the same limit holds for it.
const LOGIT_LIMIT: f32 = 1e-4;

#[test]
fn a_weight_with_one_value_f16_cannot_hold_is_held_as_f32() {
    // The check above would not tell a half-held weight from an f32 one by its
    // numbers: F16 holds the values exactly. It tells by what is held.
    let dir = tempfile::tempdir().unwrap();
    write_model(
        dir.path(),
        Fixture {
            gate_is_half: false,
            misread: None,
        },
    );
    let native = load(dir.path(), native_cpu(true));
    assert_eq!(
        held_of(&native, GATE),
        Some(4 * MATRIX_VALUES),
        "one value F16 cannot hold"
    );
    assert_ne!(held_of(&native, GATE), Some(2 * MATRIX_VALUES));
}

#[test]
fn a_provider_that_declines_a_format_is_reported_with_the_weight_and_its_fallback() {
    let dir = tempfile::tempdir().unwrap();
    write_model(
        dir.path(),
        Fixture {
            gate_is_half: true,
            misread: None,
        },
    );

    let mut reference = load(dir.path(), reference_cpu());
    let (reference_tokens, reference_logits) = generate(&mut reference);

    // The bool: whether the Provider says what it holds (the optimized CPU
    // Provider always does; the Reference CPU Provider may not).
    for (label, provider, says_what_it_holds) in [
        (
            "the optimized CPU Provider, declining packed weights",
            native_cpu(false),
            true,
        ),
        ("the Reference CPU Provider", reference_cpu(), false),
    ] {
        let mut model = load(dir.path(), provider);
        let storage = model
            .weight_storage()
            .expect("the form of every weight")
            .clone();
        eprintln!("[declined] {label}: {storage}");

        let declined: Vec<_> = storage.dequantized().collect();
        assert_eq!(declined.len(), 1, "{label}: one weight is Q8_0: {storage}");
        let (name, weight) = declined[0];
        assert!(name.contains(DOWN), "{label}: the weight named is {name}");
        assert!(
            matches!(
                weight.form,
                WeightStorageForm::Dequantized {
                    reason: DequantizedReason::DeclinedByProvider,
                    ..
                }
            ),
            "{label}: {}",
            weight.form
        );
        // The line of the report names the format and why, and the run does
        // not count as packed.
        assert!(
            weight.form.to_string().contains("declined by the Provider"),
            "{label}: {}",
            weight.form
        );
        assert!(!counts_as_packed(&storage), "{label}: {storage}");
        // The fallback is f32, as the bytes held say.
        if says_what_it_holds {
            let held = held_of(&model, DOWN).expect("the optimized CPU Provider reports its bytes");
            assert_eq!(held, 4 * MATRIX_VALUES, "{label}: the fallback is f32");
        } else if let Some(held) = held_of(&model, DOWN) {
            // The Reference CPU Provider may not report its bytes; when it does, they are f32.
            assert_eq!(held, 4 * MATRIX_VALUES, "{label}: the fallback is f32");
        }

        // What it falls back to gives the numbers of the reference.
        let (tokens, logits) = generate(&mut model);
        assert_eq!(tokens, reference_tokens, "{label}");
        assert!(
            largest_difference(&reference_logits, &logits) < LOGIT_LIMIT,
            "{label}"
        );
    }
}

#[test]
fn a_misread_of_either_weight_moves_the_logits_by_more_than_the_limit() {
    // What the comparison is worth: the same model with the gate truncated to
    // bfloat16, or the down matrix's scales one F16 step off, run on the
    // Reference CPU, is far from the model itself.
    let dir = tempfile::tempdir().unwrap();
    write_model(
        dir.path(),
        Fixture {
            gate_is_half: true,
            misread: None,
        },
    );
    let (_, right) = generate(&mut load(dir.path(), reference_cpu()));
    for misread in [Misread::GateAsBfloat16, Misread::DownScaleOneStepOff] {
        let wrong_dir = tempfile::tempdir().unwrap();
        write_model(
            wrong_dir.path(),
            Fixture {
                gate_is_half: true,
                misread: Some(misread),
            },
        );
        let (_, wrong) = generate(&mut load(wrong_dir.path(), reference_cpu()));
        let difference = largest_difference(&right, &wrong);
        eprintln!(
            "[mixed weights] misread, {}: {difference:e}",
            misread.label()
        );
        assert!(
            difference > 3.0 * LOGIT_LIMIT,
            "{}: {difference:e} is not far enough from the model",
            misread.label()
        );
    }
}

impl Misread {
    fn label(self) -> &'static str {
        match self {
            Self::GateAsBfloat16 => "the gate truncated to bfloat16",
            Self::DownScaleOneStepOff => "the down scales one step off",
        }
    }
}
