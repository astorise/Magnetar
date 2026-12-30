//! What reading a GGUF export packed costs in quality, against the same export
//! dequantized (`execute-direct-quantized-weights`, B03), run by
//! `.github/workflows/turboquant-kv-gains.yml` with its `packed_weights` input.
//!
//! One checkpoint, loaded three times on one GPU: its weights dequantized to
//! `f32`, which is the reference; packed, as the CUDA Provider reads them by
//! default (`f32` activations wherever a Kernel takes them, decision J2 of
//! `docs/owner-decisions.md`); packed, multiplied with int8 activations, which
//! is an option. Each runs the texts of the pinned corpus as
//! [`crate::tests_kv_precision_quality`] does: 128 greedy tokens, then the
//! logits and the loss over the tokens that follow each text. A3 of the same
//! file judges two paths of one checkpoint, so its verdict is printed for each.
//!
//! Measured, not gated: the test fails when a path did not read the weights or
//! round the activations as it says, never on a verdict.
//!
//! The reference is the dequantized `f32` weights unless
//! `MAGNETAR_PACKED_QUALITY_REFERENCE=packed` says otherwise, and then it is
//! the packed path with `f32` activations. A checkpoint whose weights do not fit
//! the card dequantized (Mistral 7B `Q4_K_M`, Gemma 4 E2B `q4_0`, whose per-layer
//! embeddings run it out of memory) can be measured only that way, and its
//! "same tokens" is then relative to the packed `f32` path, not to the
//! dequantized one: the report says so in its title.

use crate::tests_gguf_real_checkpoint_smoke::{cuda_provider, load_ingested};
use crate::tests_kv_precision_quality::{
    Case, Quality, commit_label, corpus, corpus_prompts, parse_cases, quality_report, run,
};
use crate::tests_turboquant_kv_gains::env_or;
use magnetar_inference_qualification::campaign::{CheckpointIdentity, EvidenceClass};
use magnetar_inference_qualification::quality::{
    COMPARED_NEW_TOKENS as NEW_TOKENS, QualityComparison,
};
use magnetar_loader_gguf::GgufIngestor;
use magnetar_provider_cuda::kernels::{INT8_ACTIVATIONS_ENV, PACKED_WEIGHTS_ENV};
use magnetar_runtime::production_model_ingestion::{
    ProductionModelArtifactIngestor, ProductionModelSource,
};
use magnetar_runtime::weight_storage::WeightStorageForm;
use magnetar_runtime::{KvPrecisions, ModelArtifactSource};
use std::{path::PathBuf, sync::Arc};

/// A way of reading the weights: the variable that asks for it and its value,
/// or none for what the Provider does by default.
struct Path {
    name: &'static str,
    asked: Option<(&'static str, &'static str)>,
}

/// What the other paths are compared to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reference {
    /// The weights dequantized to `f32`: it needs them to fit the card.
    Dequantized,
    /// The packed path with `f32` activations, as the Provider reads them by
    /// default: for a checkpoint that does not fit dequantized.
    Packed,
}

/// The variable that picks the [`Reference`].
const REFERENCE_ENV: &str = "MAGNETAR_PACKED_QUALITY_REFERENCE";

impl Reference {
    /// An empty value is the default; anything unknown is refused, so that a
    /// misspelling does not measure against the wrong reference.
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "" | "dequantized" => Ok(Self::Dequantized),
            "packed" => Ok(Self::Packed),
            other => Err(format!(
                "{REFERENCE_ENV} is `dequantized` or `packed`, not `{other}`"
            )),
        }
    }

    fn from_env() -> Self {
        Self::parse(&env_or(REFERENCE_ENV, "")).unwrap_or_else(|reason| panic!("{reason}"))
    }

    /// The paths to run, the reference first.
    fn paths(self) -> &'static [Path] {
        match self {
            Self::Dequantized => &PATHS,
            Self::Packed => &PATHS[1..],
        }
    }

    /// What the report's title says the others are compared to.
    fn title(self) -> &'static str {
        match self {
            Self::Dequantized => "",
            Self::Packed => ", reference: packed with f32 activations",
        }
    }
}

/// The reference first.
static PATHS: [Path; 3] = [
    Path {
        name: "dequantized",
        asked: Some((PACKED_WEIGHTS_ENV, "0")),
    },
    Path {
        name: "packed, by default",
        asked: None,
    },
    Path {
        name: "packed, int8 activations",
        asked: Some((INT8_ACTIVATIONS_ENV, "1")),
    },
];

impl Path {
    /// Sets this path's variable alone, for the Provider created next.
    fn select(&self) {
        for variable in [PACKED_WEIGHTS_ENV, INT8_ACTIVATIONS_ENV] {
            // SAFETY: the test runs alone in its process
            // (`--test-threads=1`, one test selected) and holds no model or
            // Provider here, so no thread of ours reads the environment. The
            // CUDA driver reads its own when it starts, before the second path.
            unsafe {
                match self.asked {
                    Some((asked, value)) if asked == variable => {
                        std::env::set_var(variable, value);
                    }
                    _ => std::env::remove_var(variable),
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA Device and a real checkpoint (turboquant-kv-gains workflow, packed_weights)"]
fn packed_weights_quality_on_cuda() {
    let reference = Reference::from_env();
    reference.paths()[0].select();
    if cuda_provider().is_none() {
        return;
    }
    let dir = PathBuf::from(
        std::env::var_os("MAGNETAR_KV_GAINS_CHECKPOINT_DIR")
            .expect("MAGNETAR_KV_GAINS_CHECKPOINT_DIR names the directory holding model.gguf"),
    );
    let label = env_or("MAGNETAR_KV_GAINS_LABEL", "checkpoint");
    let cases = parse_cases(&env_or("MAGNETAR_KV_QUALITY_CASES", "512x48"));
    let source = ProductionModelSource::authorized_local_bundle(
        ModelArtifactSource::LocalPath(dir.clone()),
        dir,
    );
    let commit = commit_label(std::env::var("GITHUB_SHA").ok().as_deref());
    let mut report = String::new();
    let mut comparisons = Vec::new();
    for case in cases {
        let (table, compared) = measure(&source, &label, &commit, case, reference);
        report.push_str(&table);
        comparisons.extend(compared);
        // The cases so far: a run stopped by its time limit keeps them.
        if let Some(path) = std::env::var_os("MAGNETAR_KV_GAINS_REPORT").map(PathBuf::from) {
            std::fs::write(&path, &report).expect("the report is writable");
            let evidence = serde_json::to_vec_pretty(&comparisons).expect("the evidence is JSON");
            std::fs::write(path.with_extension("json"), evidence).expect("the evidence is written");
        }
    }
}

/// `case`'s table and the comparisons behind it, every path loaded in turn.
fn measure(
    source: &ProductionModelSource,
    label: &str,
    commit: &str,
    case: Case,
    reference_path: Reference,
) -> (String, Vec<QualityComparison>) {
    let dataset = corpus();
    let mut prompts = Vec::new();
    // The reference's logits stay in memory: 3.7 GB of them for 48 texts and
    // Qwen2.5's vocabulary. The other paths' are compared text by text.
    let mut reference = Vec::new();
    let mut rows: Vec<Quality> = Vec::new();
    for path in reference_path.paths() {
        path.select();
        let (provider, _) = cuda_provider().expect("it was available");
        let mut ingested = GgufIngestor::new()
            .ingest(source)
            .expect("the checkpoint ingests");
        let vocab_size = ingested
            .manifest
            .architecture_config
            .as_ref()
            .expect("architecture config was normalized")
            .vocab_size;
        let tokenizer = Arc::new(
            magnetar_loader_gguf::load_gguf_tokenizer(
                source,
                format!("{label}-tokenizer"),
                Some(vocab_size),
            )
            .expect("the tokenizer builds"),
        );
        if prompts.is_empty() {
            prompts = corpus_prompts(tokenizer.as_ref(), case);
        }
        let checkpoint = CheckpointIdentity {
            name: label.into(),
            revision: std::env::var("MAGNETAR_KV_GAINS_REVISION").ok(),
            weights_digest: Some(ingested.manifest.id.digest.value.clone()),
            // The ingestion hashed the file it reads.
            digest_verified: true,
        };
        let mut model = load_ingested(&mut ingested, tokenizer, provider, NEW_TOKENS as u32);

        let weights = model.weight_storage().cloned().unwrap_or_default();
        eprintln!("[packed quality] {label}, {}: {weights}", path.name);
        let packed = weights
            .iter()
            .filter(|(_, weight)| matches!(weight.form, WeightStorageForm::Packed(_)))
            .count();
        let dequantized = weights.dequantized().count();
        let read_as_named = if path.asked == Some((PACKED_WEIGHTS_ENV, "0")) {
            packed == 0 && dequantized > 0
        } else {
            packed > 0 && dequantized == 0
        };
        assert!(
            read_as_named,
            "{}: {packed} packed, {dequantized} dequantized",
            path.name
        );

        let mut row = Quality::new(
            path.name.into(),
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
        &format!("Packed weights quality: {label}{}", reference_path.title()),
        "Weights",
        commit,
        case,
        &rows,
    );
    eprintln!("{table}");
    // The weights' form says nothing of the activations. Rounding them to int8
    // moves the logits; in `f32` they stay within float rounding of the
    // reference (0.05 against 1e-5 on average, run 51680853135). A path that
    // ignored its variable would give the other one's logits.
    match reference_path {
        Reference::Dequantized => {
            let [exact, rounded] = [1, 2].map(|path: usize| rows[path].logits.mean_abs());
            assert!(
                exact * 10.0 < rounded,
                "{}: {exact:e} from the reference, {}: {rounded:e}",
                PATHS[1].name,
                PATHS[2].name
            );
        }
        // The reference is the default path, so it has no distance to itself:
        // what is left to check is that the int8 path did round, which moves
        // its logits away from the reference's. One that ignored its variable
        // would give the reference's own.
        Reference::Packed => {
            let rounded = rows[1].logits.mean_abs();
            assert!(
                rounded > 0.0,
                "{}: the logits are the reference's own",
                PATHS[2].name
            );
        }
    }
    (table, comparisons)
}

#[cfg(test)]
mod reference_tests {
    use super::*;

    #[test]
    fn the_reference_is_the_dequantized_weights_unless_packed_is_asked() {
        assert_eq!(Reference::parse(""), Ok(Reference::Dequantized));
        assert_eq!(Reference::parse("dequantized"), Ok(Reference::Dequantized));
        assert_eq!(Reference::parse("packed"), Ok(Reference::Packed));
    }

    #[test]
    fn a_misspelt_reference_is_refused_and_not_run_as_the_default() {
        let refused = Reference::parse("packd").expect_err("not a reference");
        assert!(refused.contains("packd"), "{refused}");
        assert!(Reference::parse("Packed").is_err());
    }

    #[test]
    fn a_packed_reference_runs_no_dequantized_path_and_starts_with_the_default() {
        let names = |reference: Reference| {
            reference
                .paths()
                .iter()
                .map(|path| path.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(Reference::Dequantized),
            [
                "dequantized",
                "packed, by default",
                "packed, int8 activations"
            ]
        );
        assert_eq!(
            names(Reference::Packed),
            ["packed, by default", "packed, int8 activations"]
        );
        // The one that asks for the dequantized weights is the one left out.
        assert!(
            Reference::Packed
                .paths()
                .iter()
                .all(|path| path.asked != Some((PACKED_WEIGHTS_ENV, "0")))
        );
    }

    #[test]
    fn the_title_says_what_a_packed_reference_is() {
        assert_eq!(Reference::Dequantized.title(), "");
        assert!(
            Reference::Packed
                .title()
                .contains("packed with f32 activations")
        );
    }
}
