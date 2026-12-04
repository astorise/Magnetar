//! The Qwen Model Component (`components/qwen`, checked in as
//! `magnetar-runtime/fixtures/components/qwen-real.component.wasm`) run by
//! the Reference CPU Provider on a tiny random Qwen4-Exp checkpoint
//! (`fixtures/qwen4_exp/`, see its README), against `transformers` 5.23's
//! `Qwen4ExpForCausalLM` in float32 (`support-qwen38-flash-next`).
//!
//! Four residual streams mixed by learned gates, gated-delta linear
//! attention with a gated query attention, and a mixture of four experts
//! with a gated shared expert in every layer. The Runtime keeps the
//! mixers' convolution and recurrent states across the prefill and every
//! decode step, and KV history for the attention layers only.

use crate::logit_comparison::{
    Format, TableAccess, Timings, compare_on, compare_with_reference, compare_with_tables,
    compare_with_decode_programs, compare_with_decode_programs_and_tables, compare_with_tables_in,
    cpu_providers,
};

#[test]
fn a_qwen4_exp_dense_bundle_matches_transformers() {
    let difference =
        compare_with_reference("qwen4_exp", "dense", Format::HuggingFace, "qwen4_exp_text");
    eprintln!("dense: max |logit difference| {difference:.3e}");
}

/// The same model as a GGUF file in the conventions of the ISTA-DASLab export
/// of Qwen3.8-Flash-Next (`make_qwen4_exp_gguf.py`): llama.cpp's names and keys,
/// the gated-delta layers' value heads in the tiled order (the output matrix's
/// columns included), `ssm_a` as `-exp(A_log)`, every zero-centered norm stored
/// as `1 + w`, the n-gram table outside the blocks. The loader puts the
/// weights back as the Component reads them and tells the Runtime the heads
/// are tiled; the logits are `transformers`'.
#[test]
fn a_qwen4exp_gguf_in_the_exports_conventions_matches_transformers() {
    for (provider, label) in cpu_providers() {
        let difference = compare_on(
            provider,
            label,
            "qwen4_exp",
            "gguf",
            Format::Gguf,
            "qwen4exp",
        );
        eprintln!("GGUF export conventions, {label}: max |logit difference| {difference:.3e}");
    }
}

/// The GGUF file's n-gram table (a tensor outside the blocks, named for its
/// layer by the loader) mapped from the file and read by row, never staged:
/// the same logits.
#[test]
fn a_qwen4exp_gguf_ngram_table_read_by_row_matches_transformers() {
    use std::sync::atomic::Ordering;
    for (provider, label) in cpu_providers() {
        let (difference, usage, _) = compare_with_tables_in(
            Format::Gguf,
            provider,
            label,
            "qwen4_exp",
            "gguf",
            "qwen4exp",
            TableAccess::Mapped(".ple.table"),
            false,
        );
        let usage = usage.expect("the tables were counted");
        let mapped = usage.mapped.lock().unwrap().clone();
        assert_eq!(mapped.len(), 1, "{label}: the one n-gram table: {mapped:?}");
        assert!(
            usage.read_whole.lock().unwrap().is_empty(),
            "{label}: no table is read whole: {:?}",
            usage.read_whole.lock().unwrap()
        );
        assert!(
            usage.reads.load(Ordering::Relaxed) > 0,
            "{label}: rows are read"
        );
        eprintln!(
            "GGUF n-gram table by row, {label}: max |logit difference| {difference:.3e}, \
             {} row reads",
            usage.reads.load(Ordering::Relaxed)
        );
    }
}

/// The routed experts as block-quantized GGUF tensors (`Q8_0` gate, `Q4_0`
/// up and down: 16 experts of width 64, top 2), the logits `transformers`
/// computes on what the blocks decode to (`make_qwen4_exp_gguf.py
/// --quantize-experts`). A Provider that reads expert tables
/// (`support-qwen38-flash-next` task 4.1, design D11) has each projection
/// mapped, never staged, and reads a layer's chosen experts only; the
/// Reference Provider has the Runtime stage them as it does any weight.
#[test]
fn a_qwen4exp_gguf_with_quantized_experts_matches_transformers() {
    use std::sync::atomic::Ordering;
    const LAYERS: u64 = 4;
    const EXPERTS: u64 = 16;
    const TOP_K: u64 = 2;
    // One expert's blocks across its three projections: gate `Q8_0`
    // (64 rows of one 34-byte block), up `Q4_0` (64 rows of one 18-byte block),
    // down `Q4_0` (32 rows of two 18-byte blocks).
    const EXPERT_BYTES: u64 = 64 * 34 + 64 * 18 + 32 * 2 * 18;
    for (provider, label) in cpu_providers() {
        let (difference, usage, _) = compare_with_tables_in(
            Format::Gguf,
            provider,
            label,
            "qwen4_exp",
            "gguf_experts",
            "qwen4exp",
            TableAccess::Mapped(".moe.experts_"),
            false,
        );
        let usage = usage.expect("the tables were counted");
        let mapped = usage.mapped.lock().unwrap().clone();
        let whole = usage.read_whole.lock().unwrap().clone();
        if label == "magnetar-provider-cpu-reference" {
            assert!(
                mapped.is_empty(),
                "{label}: it stages the experts: {mapped:?}"
            );
            assert_eq!(whole.len() as u64, 3 * LAYERS, "{label}: {whole:?}");
            eprintln!("quantized experts, {label}: max |logit difference| {difference:.3e}");
            continue;
        }
        assert_eq!(
            mapped.len() as u64,
            3 * LAYERS,
            "{label}: gate, up and down of every layer are mapped: {mapped:?}"
        );
        assert!(
            whole.is_empty(),
            "{label}: no expert is read whole: {whole:?}"
        );
        let reference: serde_json::Value = serde_json::from_slice(
            &std::fs::read(format!(
                "{}/fixtures/qwen4_exp/gguf_experts/reference.json",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap(),
        )
        .unwrap();
        let prompt = reference["prompt_token_ids"].as_array().unwrap().len() as u64;
        let generated = reference["generated_token_ids"].as_array().unwrap().len() as u64;
        // The prefill routes `prompt` tokens to at most `prompt * TOP_K`
        // experts of a layer, each decode step one token to `TOP_K`.
        let per_layer = (prompt * TOP_K).min(EXPERTS) + (generated - 1) * TOP_K;
        let bound = LAYERS * per_layer * EXPERT_BYTES;
        let dense = LAYERS * EXPERTS * generated * EXPERT_BYTES;
        let read = usage.bytes_read.load(Ordering::Relaxed);
        assert!(read > 0, "{label}: experts are read from the mapping");
        assert!(
            read <= bound,
            "{label}: {read} bytes read, over the {bound} of the chosen experts alone"
        );
        assert!(
            usage.prefetches.load(Ordering::Relaxed) > 0,
            "{label}: hinted"
        );
        eprintln!(
            "quantized experts, {label}: max |logit difference| {difference:.3e}, \
             {read} bytes read (at most {bound}; every expert at every step: {dense})"
        );
    }
}

/// The linear layers' output gate a sigmoid (`output_gate_type`).
#[test]
fn a_qwen4_exp_sigmoid_gate_bundle_matches_transformers() {
    for (provider, label) in cpu_providers() {
        let difference = compare_on(
            provider,
            label,
            "qwen4_exp",
            "sigmoid",
            Format::HuggingFace,
            "qwen4_exp_text",
        );
        eprintln!("sigmoid gate, {label}: max |logit difference| {difference:.3e}");
    }
}

/// A hashed n-gram embedding added in the first layer, its token context
/// and convolution history carried as recurrent states.
#[test]
fn a_qwen4_exp_ngram_embedding_bundle_matches_transformers() {
    for (provider, label) in cpu_providers() {
        let difference = compare_on(
            provider,
            label,
            "qwen4_exp",
            "ple",
            Format::HuggingFace,
            "qwen4_exp_text",
        );
        eprintln!("n-gram embedding, {label}: max |logit difference| {difference:.3e}");
    }
}

/// The same checkpoint with its n-gram table mapped, never staged
/// (`support-qwen38-flash-next` task 4.4, design D8): the Runtime reads only
/// the rows each step names, hinting all of a step's rows to the mapping
/// before its layers run, and the logits are the dense table's.
#[test]
fn a_qwen4_exp_ngram_table_read_by_row_matches_transformers() {
    use std::sync::atomic::Ordering;
    for (provider, label) in cpu_providers() {
        let (difference, usage, _) = compare_with_tables(
            provider,
            label,
            "qwen4_exp",
            "ple",
            "qwen4_exp_text",
            TableAccess::Mapped(".ple.table"),
            false,
        );
        let usage = usage.expect("the tables were counted");
        let mapped = usage.mapped.lock().unwrap().clone();
        assert_eq!(
            mapped.len(),
            1,
            "{label}: the one n-gram table is mapped: {mapped:?}"
        );
        assert!(
            usage.read_whole.lock().unwrap().is_empty(),
            "{label}: no table is read whole: {:?}",
            usage.read_whole.lock().unwrap()
        );
        let reads = usage.reads.load(Ordering::Relaxed);
        let prefetches = usage.prefetches.load(Ordering::Relaxed);
        assert!(reads > 0, "{label}: rows are read from the mapping");
        // One hint per step (the prefill, then a decode step for every
        // generated token but the first), and in all `heads` rows per token
        // run and per n-gram layer: no row more than the steps name.
        let reference: serde_json::Value = serde_json::from_slice(
            &std::fs::read(format!(
                "{}/fixtures/qwen4_exp/ple/reference.json",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap(),
        )
        .unwrap();
        let prompt = reference["prompt_token_ids"].as_array().unwrap().len() as u64;
        let generated = reference["generated_token_ids"].as_array().unwrap().len() as u64;
        let heads = 2 * 8; // (ngram_size - 1) * heads_per_ngram
        assert_eq!(prefetches, generated, "{label}: one hint per step");
        assert_eq!(
            reads,
            (prompt + generated - 1) * heads,
            "{label}: `heads` rows per token run, no more"
        );
        eprintln!(
            "n-gram table by row, {label}: max |logit difference| {difference:.3e}, \
             {reads} row reads ({} bytes), {prefetches} prefetches",
            usage.bytes_read.load(Ordering::Relaxed)
        );
    }
}

/// The same checkpoint through the loader's real mapping, with nothing
/// standing between the Runtime and the loader (`support-qwen38-flash-next`
/// task 4.4): the loader maps the n-gram table from the bundle's weight
/// files, stacked from its shards, the Runtime never reads it whole, and the
/// logits are `transformers`'.
#[test]
fn a_qwen4_exp_ngram_table_is_mapped_from_the_bundle_files() {
    for (provider, label) in cpu_providers() {
        let (difference, usage, _) = compare_with_tables(
            provider,
            label,
            "qwen4_exp",
            "ple",
            "qwen4_exp_text",
            TableAccess::Observed(".ple.table"),
            false,
        );
        let usage = usage.expect("the tables were observed");
        let mapped = usage.mapped.lock().unwrap().clone();
        assert_eq!(
            mapped.len(),
            1,
            "{label}: the loader maps the one n-gram table: {mapped:?}"
        );
        assert!(
            usage.read_whole.lock().unwrap().is_empty(),
            "{label}: no table is read whole: {:?}",
            usage.read_whole.lock().unwrap()
        );
        eprintln!(
            "n-gram table mapped by the loader, {label}: max |logit difference| {difference:.3e}"
        );
    }
}

fn milliseconds(duration: std::time::Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn report(label: &str, what: &str, timings: &Timings) {
    let decode = &timings.steps[1..];
    let mean = decode.iter().map(|step| milliseconds(*step)).sum::<f64>() / decode.len() as f64;
    let worst = decode
        .iter()
        .map(|step| milliseconds(*step))
        .fold(0.0, f64::max);
    eprintln!(
        "{label:32} {what:20} ingest {:7.0} ms  load {:7.1} ms  prefill {:6.1} ms  decode mean {mean:6.2} ms  worst {worst:6.2} ms",
        milliseconds(timings.ingest),
        milliseconds(timings.load),
        milliseconds(timings.steps[0]),
    );
}

/// What reading an n-gram table by row costs, against the same table staged
/// whole (`support-qwen38-flash-next` task 4.4, design D8). Needs bundles of
/// tables of millions of rows, made where they are measured:
///
/// ```text
/// make_tiny_qwen4_exp.py <dir> big 120000   # 245 MB: under the operator's element cap
/// make_tiny_qwen4_exp.py <dir> big          # 820 MB: past it
/// qwen4_exp_reference_logits.py <dir> 12 <dir>/reference.json <prompt ids>
/// ```
///
/// `MAGNETAR_QWEN4_EXP_MID_PLE` names the first (read by row, cold and warm,
/// and staged whole) and `MAGNETAR_QWEN4_EXP_BIG_PLE` the second (only a
/// table read by row can run it: the Reference semantics refuse a tensor of
/// more than 67 million elements). Every run matches `transformers`; the
/// numbers go to the output.
#[test]
#[ignore = "needs MAGNETAR_QWEN4_EXP_MID_PLE and/or MAGNETAR_QWEN4_EXP_BIG_PLE: bundles of tables of millions of rows"]
fn an_ngram_table_read_by_row_is_measured_against_one_staged_whole() {
    let mid = std::env::var("MAGNETAR_QWEN4_EXP_MID_PLE").ok();
    let big = std::env::var("MAGNETAR_QWEN4_EXP_BIG_PLE").ok();
    assert!(
        mid.is_some() || big.is_some(),
        "name a bundle with MAGNETAR_QWEN4_EXP_MID_PLE or MAGNETAR_QWEN4_EXP_BIG_PLE"
    );
    for (provider, label) in cpu_providers() {
        for (directory, staged_too) in [(mid.as_deref(), true), (big.as_deref(), false)] {
            let Some(directory) = directory else { continue };
            let run = |access: TableAccess, cold: bool| {
                compare_with_tables(
                    provider.clone(),
                    label,
                    "qwen4_exp",
                    directory,
                    "qwen4_exp_text",
                    access,
                    cold,
                )
            };
            let size = if staged_too { "245 MB" } else { "820 MB" };

            let (_, usage, timings) = run(TableAccess::Observed(".ple.table"), true);
            let usage = usage.unwrap();
            assert_eq!(usage.mapped.lock().unwrap().len(), 1, "the table is mapped");
            assert!(usage.read_whole.lock().unwrap().is_empty());
            report(label, &format!("{size} by row, cold"), &timings);

            let (_, _, warm) = run(TableAccess::Observed(".ple.table"), false);
            report(label, &format!("{size} by row, warm"), &warm);

            if staged_too {
                let (_, usage, staged) = run(TableAccess::Dense(".ple.table"), false);
                let usage = usage.unwrap();
                assert!(usage.mapped.lock().unwrap().is_empty());
                assert_eq!(
                    usage.read_whole.lock().unwrap().len(),
                    1,
                    "the baseline reads the table whole"
                );
                report(label, &format!("{size} staged whole"), &staged);
            }
        }
    }
}

/// An indexer that prunes: a query keeps at most 9 tokens (budget 8 in
/// blocks of 2), so from the tenth visible token attention is sparse in the
/// prefill and in every decode step. Each indexed layer keeps its raw index
/// keys as a KV store of its own.
#[test]
fn a_qwen4_exp_pruning_indexer_bundle_matches_transformers() {
    for (provider, label) in cpu_providers() {
        let difference = compare_on(
            provider,
            label,
            "qwen4_exp",
            "prune",
            Format::HuggingFace,
            "qwen4_exp_text",
        );
        eprintln!("pruning indexer, {label}: max |logit difference| {difference:.3e}");
    }
}

/// The `dense` checkpoint with its routed experts stacked, as `transformers`
/// holds them and other checkpoints store them (`mlp.experts.gate_up_proj`
/// and `mlp.experts.down_proj`): the same logits as with one tensor per expert.
#[test]
fn a_qwen4_exp_stacked_experts_bundle_matches_transformers() {
    for (provider, label) in cpu_providers() {
        let difference = compare_on(
            provider,
            label,
            "qwen4_exp",
            "stacked",
            Format::HuggingFace,
            "qwen4_exp_text",
        );
        eprintln!("stacked experts, {label}: max |logit difference| {difference:.3e}");
    }
}

/// The same checkpoint on `providers/cpu`'s Reference CPU Provider and its
/// optimized CPU Provider.
#[test]
fn a_qwen4_exp_dense_bundle_matches_transformers_on_the_cpu_providers() {
    for (provider, label) in cpu_providers() {
        let difference = compare_on(
            provider,
            label,
            "qwen4_exp",
            "dense",
            Format::HuggingFace,
            "qwen4_exp_text",
        );
        eprintln!("{label}: max |logit difference| {difference:.3e}");
    }
}

/// The same checkpoints with every value held "on the Device"
/// ([`magnetar_integration_resident_provider::ResidentReferenceCpuProvider`]):
/// no node asks the Provider for an intermediate value's host bytes, so the
/// Runtime runs the step as it does on a Device Provider (resident inputs
/// and outputs, the mixers' state kept as resources).
#[test]
fn the_tiny_qwen4_exp_checkpoints_match_transformers_with_resident_values() {
    let variants = [
        ("dense", Format::HuggingFace, "qwen4_exp_text"),
        ("sigmoid", Format::HuggingFace, "qwen4_exp_text"),
        ("gguf", Format::Gguf, "qwen4exp"),
    ];
    for (variant, format, family) in variants {
        let difference = compare_on(
            std::sync::Arc::new(
                magnetar_integration_resident_provider::ResidentReferenceCpuProvider::new(),
            ),
            "magnetar-reference-cpu-resident",
            "qwen4_exp",
            variant,
            format,
            family,
        );
        eprintln!("resident {variant}: max |logit difference| {difference:.3e}");
    }
}

/// A decode program (`compile-decode-programs-at-load`) repeats the step the
/// per-node path runs: the tiny checkpoints still match transformers, the
/// programs replay steps, and `MAGNETAR_DECODE_PROGRAM=0`'s control
/// (`set_decode_program(false)`) runs every step per node.
#[test]
fn a_decode_program_replays_the_tiny_qwen4_exp_steps_like_the_per_node_path() {
    let variants = [
        ("dense", Format::HuggingFace, "qwen4_exp_text"),
        ("sigmoid", Format::HuggingFace, "qwen4_exp_text"),
        ("gguf", Format::Gguf, "qwen4exp"),
    ];
    for (variant, format, family) in variants {
        let run = |enabled| {
            compare_with_decode_programs(
                std::sync::Arc::new(
                    magnetar_integration_resident_provider::ResidentReferenceCpuProvider::new(),
                ),
                "magnetar-reference-cpu-resident",
                "qwen4_exp",
                variant,
                format,
                family,
                enabled,
            )
        };
        let (off_difference, off) = run(false);
        assert_eq!(
            off,
            magnetar_runtime::DecodeProgramStats::default(),
            "{variant}: the control keeps every step per node"
        );
        let (on_difference, on) = run(true);
        eprintln!(
            "{variant}: programs {on:?}; max |logit difference| {on_difference:.3e} \
             (per node {off_difference:.3e})"
        );
        assert!(
            on.replayed > 0,
            "{variant}: no step was replayed: {on:?}"
        );
        assert_eq!(on.invalidated, 0, "{variant}: {on:?}");
    }
}

/// A request whose steps differ in more than a program patches stays per
/// node: the Reference CPU Provider hands each value back to the host, so
/// every node has host inputs that change from one step to the next. No
/// program is built, the reason is kept, and the logits are still
/// `transformers`'. The native CPU Provider keeps its values resident and
/// runs the same steps as a program.
#[test]
fn a_request_a_decode_program_cannot_repeat_runs_per_node() {
    let mut declined = 0;
    let mut replayed = 0;
    for (provider, label) in cpu_providers() {
        let (difference, programs) = compare_with_decode_programs(
            provider,
            label,
            "qwen4_exp",
            "dense",
            Format::HuggingFace,
            "qwen4_exp_text",
            true,
        );
        eprintln!("{label}: programs {programs:?}; max |logit difference| {difference:.3e}");
        if programs.built == 0 {
            assert_eq!(programs.replayed, 0, "{label}: {programs:?}");
            assert_eq!(programs.declined, 1, "{label}: {programs:?}");
            assert!(programs.last_decline.is_some(), "{label}: {programs:?}");
            declined += 1;
        } else {
            assert!(programs.replayed > 0, "{label}: {programs:?}");
            assert_eq!(programs.invalidated, 0, "{label}: {programs:?}");
            replayed += 1;
        }
    }
    assert!(declined > 0, "a Provider handing values back is declined");
    assert!(replayed > 0, "a Provider keeping values resident replays");
}

/// A program gathers the rows of a table read by row for its own step's
/// tokens, not the ones it was recorded with.
#[test]
fn a_decode_program_gathers_the_rows_of_a_table_read_by_row() {
    use std::sync::atomic::Ordering;
    let (difference, programs, usage) = compare_with_decode_programs_and_tables(
        std::sync::Arc::new(
            magnetar_integration_resident_provider::ResidentReferenceCpuProvider::new(),
        ),
        "magnetar-reference-cpu-resident",
        "qwen4_exp",
        "gguf",
        Format::Gguf,
        "qwen4exp",
        TableAccess::Mapped(".ple.table"),
    );
    let usage = usage.expect("the tables were counted");
    assert!(usage.reads.load(Ordering::Relaxed) > 0, "rows are read");
    eprintln!("programs {programs:?}; max |logit difference| {difference:.3e}");
    assert!(programs.replayed > 0, "no step was replayed: {programs:?}");
    assert_eq!(programs.invalidated, 0, "{programs:?}");
}

/// The tiny Qwen4-Exp checkpoints on CUDA (`support-qwen38-flash-next`
/// lot 4.2): the gated-delta mixer, the four-stream gated residual (on the
/// host for now), the QSA selection and the attention that reads it, the
/// n-gram embedding, and the mixture of experts with a gated shared expert,
/// whose quantized experts a GGUF file stores packed, against the same
/// `transformers` logits as the CPU Providers. Run with f32 activations
/// (`MAGNETAR_CUDA_INT8_ACTIVATIONS=0`): the int8 ones round the
/// activations by more than the comparison allows.
#[test]
#[ignore = "needs a CUDA Device and MAGNETAR_CUDA_INT8_ACTIVATIONS=0"]
fn the_tiny_qwen4_exp_checkpoints_match_transformers_on_cuda() {
    if !magnetar_provider_cuda::CudaProvider::new().is_available() {
        assert!(
            std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1"),
            "MAGNETAR_REQUIRE_CUDA=1 but no CUDA-capable Device is available"
        );
        eprintln!("skipped: no CUDA-capable Device");
        return;
    }
    assert_eq!(
        std::env::var("MAGNETAR_CUDA_INT8_ACTIVATIONS").as_deref(),
        Ok("0"),
        "run with MAGNETAR_CUDA_INT8_ACTIVATIONS=0: int8 activations round beyond the comparison"
    );
    let variants = [
        ("dense", Format::HuggingFace, "qwen4_exp_text"),
        ("sigmoid", Format::HuggingFace, "qwen4_exp_text"),
        ("ple", Format::HuggingFace, "qwen4_exp_text"),
        ("prune", Format::HuggingFace, "qwen4_exp_text"),
        ("stacked", Format::HuggingFace, "qwen4_exp_text"),
        ("gguf", Format::Gguf, "qwen4exp"),
        ("gguf_experts", Format::Gguf, "qwen4exp"),
    ];
    for (variant, format, family) in variants {
        let difference = compare_on(
            std::sync::Arc::new(magnetar_provider_cuda::CudaProvider::new()),
            "magnetar-cuda",
            "qwen4_exp",
            variant,
            format,
            family,
        );
        eprintln!("cuda {variant}: max |logit difference| {difference:.3e}");
    }
}
