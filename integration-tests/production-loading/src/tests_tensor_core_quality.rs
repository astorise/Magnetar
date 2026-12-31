//! What the CUDA Provider's Tensor Core matmuls change in a prompt's results,
//! against its CUDA-core Kernels, on a real checkpoint with bf16 weights
//! (`run-short-prompts-on-tensor-cores`).
//!
//! One checkpoint, loaded twice on one GPU: with `MAGNETAR_CUDA_TENSOR_CORES=0`,
//! the reference, which multiplies the `f32` activations themselves; then as the
//! Provider runs it by default, which cuts each into bf16 terms. Both run the
//! texts of the pinned corpus as [`crate::tests_kv_precision_quality`] does, cut
//! to a few prompt lengths:
//! 128 greedy tokens, then the logits and the loss over the tokens that follow
//! each text. A decode step reads one row, which both compute alike, so what
//! differs comes from the prompt.
//!
//! The Tensor Cores are the default path, so A3 of `docs/owner-decisions.md`
//! gates them: the same 128 tokens on every text and a perplexity within 0.5 %.
//!
//! To run it, put the files of
//! [`crate::tests_real_checkpoint_smoke::QWEN2_5_0_5B_INSTRUCT`] in the
//! directory `MAGNETAR_QWEN_GPTQ_REFERENCE_DIR` names, then
//! `cargo test --release --manifest-path integration-tests/production-loading/Cargo.toml
//! tensor_core_prompts_keep_the_quality_on_cuda -- --ignored --nocapture`.
//! The `tensor-cores` suite of `gpu-runner-smoke.yml` does so, with
//! `MAGNETAR_REQUIRE_CUDA=1`: without it, a machine that has no GPU skips.
//! `MAGNETAR_TENSOR_CORE_QUALITY_CASES` changes the lengths and the number of
//! texts, and `MAGNETAR_TENSOR_CORE_QUALITY_REPORT` names a file for the tables.

use crate::tests_gguf_real_checkpoint_smoke::{cuda_provider, load_ingested};
use crate::tests_gptq_real_checkpoint::{UNQUANTIZED, ingest};
use crate::tests_kv_precision_quality::{
    Case, Quality, Run, commit_label, corpus, corpus_prompts, parse_cases, quality_report, run,
};
use crate::tests_turboquant_kv_gains::env_or;
use magnetar_inference_qualification::campaign::{CheckpointIdentity, EvidenceClass};
use magnetar_inference_qualification::quality::{
    COMPARED_NEW_TOKENS as NEW_TOKENS, QualityComparison,
};
use magnetar_provider_cuda::kernels::TENSOR_CORES_ENV;
use magnetar_runtime::KvPrecisions;
use std::path::PathBuf;

/// The paths' names, the reference first.
const PATHS: [&str; 2] = ["CUDA cores", "Tensor Cores"];

/// Lengths on both sides of 64 rows, where the activations go from three terms
/// to two. None has 16 rows or fewer: both paths run those on the CUDA cores.
const DEFAULT_CASES: &str = "24x48,40x48,63x48,64x48,512x48";

#[test]
#[ignore = "downloads/holds a ~1GB real checkpoint and needs a CUDA Device"]
fn tensor_core_prompts_keep_the_quality_on_cuda() {
    if cuda_provider().is_none() {
        return;
    }
    let cases = parse_cases(&env_or("MAGNETAR_TENSOR_CORE_QUALITY_CASES", DEFAULT_CASES));
    let commit = commit_label(std::env::var("GITHUB_SHA").ok().as_deref());
    let mut report = String::new();
    let mut failures = Vec::new();
    for case in cases {
        let (table, compared) = measure(&commit, case);
        report.push_str(&table);
        failures.extend(
            compared
                .iter()
                .flat_map(|comparison| &comparison.failures)
                .map(|failure| format!("{} tokens: {failure}", case.prompt_tokens)),
        );
        if let Some(path) = std::env::var_os("MAGNETAR_TENSOR_CORE_QUALITY_REPORT") {
            std::fs::write(PathBuf::from(path), &report).expect("the report is writable");
        }
    }
    assert!(failures.is_empty(), "A3 refuses a default: {failures:#?}");
}

/// `case`'s table and the comparison behind it, the checkpoint loaded for each
/// path in turn.
fn measure(commit: &str, case: Case) -> (String, Vec<QualityComparison>) {
    let dataset = corpus();
    let mut prompts = Vec::new();
    // The reference's logits stay in memory: 3.7 GB of them for 48 texts.
    let mut reference: Vec<Run> = Vec::new();
    let mut rows: Vec<Quality> = Vec::new();
    for path in PATHS {
        // SAFETY: the test runs alone in its process, one test selected, and
        // holds no model or Provider here, so no thread of ours reads the
        // environment.
        unsafe {
            if path == PATHS[0] {
                std::env::set_var(TENSOR_CORES_ENV, "0");
            } else {
                std::env::remove_var(TENSOR_CORES_ENV);
            }
        }
        let (mut ingested, tokenizer, _) = ingest(UNQUANTIZED.dir_env, UNQUANTIZED.profile);
        if prompts.is_empty() {
            prompts = corpus_prompts(tokenizer.as_ref(), case);
        }
        let checkpoint = CheckpointIdentity {
            name: UNQUANTIZED.profile.id.into(),
            revision: Some(UNQUANTIZED.profile.revision.into()),
            weights_digest: Some(ingested.manifest.id.digest.value.clone()),
            digest_verified: true,
        };
        let (provider, _) = cuda_provider().expect("it was available");
        let mut model = load_ingested(&mut ingested, tokenizer, provider, NEW_TOKENS as u32);
        let mut row = Quality::new(
            path.into(),
            ("cuda", EvidenceClass::RealCheckpoint),
            &checkpoint,
            &dataset,
        );
        for (index, text) in prompts.iter().enumerate() {
            let run = run(&mut model, KvPrecisions::default(), &text.0, &text.1);
            if rows.is_empty() {
                row.add(text, &run, &run);
                reference.push(run);
            } else {
                row.add(text, &reference[index], &run);
            }
        }
        rows.push(row);
        model.unload().expect("the checkpoint unloads");
    }
    let (table, comparisons) = quality_report(
        &format!("Prompt matmuls: {}", UNQUANTIZED.profile.id),
        "Kernels",
        commit,
        case,
        &rows,
    );
    eprintln!("{table}");
    // The mean distance between the logits of the two runs. Another order of
    // additions moves the last bits, so none at all means that the second run
    // fell back to the Kernels of the first.
    assert!(
        rows[1].logits.mean_abs() > 0.0,
        "{} gave the very logits of {}: they did not run",
        PATHS[1],
        PATHS[0]
    );
    (table, comparisons)
}
