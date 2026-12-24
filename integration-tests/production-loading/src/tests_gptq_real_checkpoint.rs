//! A real, public GPTQ checkpoint, pinned by exact revision and content
//! digest (`execute-direct-quantized-weights`, B04): its symmetric
//! projections stay packed, as `Q4_0` blocks, from the file to the
//! Provider's Kernels.
//!
//! `#[ignore]`d by default, for a manual or scheduled run. To run it,
//! download `config.json`, `generation_config.json`, `tokenizer.json`,
//! `tokenizer_config.json` and `model.safetensors` of [`QWEN_GPTQ`]'s
//! revision into one directory, name it in
//! `MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR`, and run
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml
//! real_public_gptq_checkpoint -- --include-ignored --nocapture`.

use crate::{
    tests_gguf_real_checkpoint_smoke::{cuda_provider, generate_ingested, native_cpu_provider},
    tests_real_checkpoint_smoke::{RealCheckpointProfile, verified_profile_source},
};
use magnetar_loader_huggingface::{
    HuggingFaceIngestor, HuggingFaceTokenizer, parse_tokenizer_config,
};
use magnetar_runtime::{
    Provider, packed_weight::PackedWeightFormat,
    production_model_ingestion::ProductionModelArtifactIngestor, weight_storage::WeightStorageForm,
};
use std::{fs, path::PathBuf, sync::Arc, time::Instant};

/// <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/commit/c34a4a91629f09f73a285f32dbd26106b033c654>
/// (Apache-2.0): 4 bits, `group_size: 128`, `sym: true`, `desc_act: false`.
const QWEN_GPTQ: RealCheckpointProfile = RealCheckpointProfile {
    id: "qwen2.5-0.5b-instruct-gptq-int4",
    repo: "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
    revision: "c34a4a91629f09f73a285f32dbd26106b033c654",
    weights_sha256: "sha256:44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a",
    vocab_size: 151_936,
};

/// Its 24 layers each quantize four attention and three feed-forward
/// projections.
const PROJECTIONS: usize = 24 * 7;

#[test]
#[ignore = "downloads/holds a ~460MB real quantized checkpoint"]
fn real_public_gptq_checkpoint_generates_on_native_cpu() {
    let (provider, devices) = native_cpu_provider();
    generate("cpu-native gptq", provider, 1, &devices);
}

#[test]
#[ignore = "downloads/holds a ~460MB real quantized checkpoint and needs a CUDA Device"]
fn real_public_gptq_checkpoint_generates_on_cuda() {
    if let Some((cuda, device_count)) = cuda_provider() {
        let devices = format!("{device_count} GPU(s)");
        generate("cuda gptq", cuda, device_count, &devices);
    }
}

/// Generates from the checkpoint. Every projection must be kept as `Q4_0`
/// blocks, or, with the Provider's packed weights turned off, be recorded as
/// dequantized from them.
fn generate(label: &str, provider: Arc<dyn Provider>, device_count: usize, devices: &str) {
    let dir = std::env::var_os("MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "MAGNETAR_QWEN_GPTQ_REAL_CHECKPOINT_DIR is not set. Download {} revision {} \
                 into a directory and name it there -- see this file's own module doc comment",
                QWEN_GPTQ.repo, QWEN_GPTQ.revision
            )
        });
    let source = verified_profile_source(&dir, &QWEN_GPTQ);
    let load_started = Instant::now();
    let ingested = HuggingFaceIngestor::new()
        .ingest(&source)
        .expect("the real GPTQ bundle ingests");
    let tokenizer_config = parse_tokenizer_config(
        &fs::read(dir.join("tokenizer_config.json")).expect("tokenizer_config.json is readable"),
    )
    .expect("tokenizer_config.json parses");
    let tokenizer = HuggingFaceTokenizer::from_bytes(
        &fs::read(dir.join("tokenizer.json")).expect("tokenizer.json is readable"),
        Some(&tokenizer_config),
        QWEN_GPTQ.id,
        Some(QWEN_GPTQ.vocab_size),
    )
    .expect("tokenizer.json loads and matches the declared vocab_size");

    let weights = generate_ingested(
        label,
        "The capital of France is",
        ingested,
        Arc::new(tokenizer),
        load_started,
        provider,
        device_count,
        devices,
    );
    let packed = weights
        .iter()
        .filter(|(_, weight)| weight.form == WeightStorageForm::Packed(PackedWeightFormat::Q4_0))
        .count();
    let dequantized = weights.dequantized().count();
    let declined = [
        "MAGNETAR_CUDA_PACKED_WEIGHTS",
        "MAGNETAR_CPU_PACKED_WEIGHTS",
    ]
    .iter()
    .any(|variable| std::env::var(variable).as_deref() == Ok("0"));
    assert_eq!(
        (packed, dequantized),
        if declined {
            (0, PROJECTIONS)
        } else {
            (PROJECTIONS, 0)
        },
        "projections kept as Q4_0 blocks, and dequantized: {weights}"
    );
}
