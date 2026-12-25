//! Shared test fixtures for this crate's Reference CPU and CUDA
//! production-loading integration tests: a real, production-shaped
//! Hugging Face Qwen bundle (real `config.json`, real `tokenizer.json`/
//! `tokenizer_config.json`, real Safetensors bytes) small enough for a
//! per-PR test, plus the real checked-in Qwen Component artifact
//! registration both test files need.

use magnetar_runtime::{ProductionLoadedModel, register_qwen_component_artifact};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

/// Asserts, after `model` generated, that the graph gate refused no rewrite of
/// its graphs. Prints how many it checked (`--show-output`) and returns that
/// count, which is `0` for graphs no pass changes.
pub(crate) fn assert_no_rewrite_refused(model: &ProductionLoadedModel, label: &str) -> u64 {
    let stats = model.graph_rewrite_stats();
    println!(
        "[graph gate] {label}: {} rewrites checked, {} refused",
        stats.checked, stats.refused
    );
    assert_eq!(stats.refused, 0, "{label}: the gate refused a rewrite");
    stats.checked
}

/// Reads the checked-in, real Qwen Component artifact this repository
/// ships and registers it for production first-native generation to use
/// -- mirrors `integration-tests/cuda-first-native`'s own
/// `register_real_qwen_component`, the same real embedder-facing call
/// path `magnetar-cli` uses, not a test-only shortcut. `register_qwen_
/// component_artifact` is idempotent (a `OnceLock`), so calling it from
/// more than one test file in this crate is safe.
pub(crate) fn register_real_qwen_component() {
    let component_bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../magnetar-runtime/fixtures/components/qwen-real.component.wasm"
    ))
    .expect("checked-in real Qwen Component .wasm is readable");
    let manifest_bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../magnetar-runtime/fixtures/components/qwen-real.component.wasm.magnetar-component.yaml"
    ))
    .expect("checked-in real Qwen Component manifest is readable");
    register_qwen_component_artifact(component_bytes, manifest_bytes);
}

/// The real, checked-in Model Components this crate ships, registered the
/// way an embedder registers its own: each under the digest of its bytes,
/// trusted because the embedder (here, this test crate) trusts the bytes
/// it ships.
const REAL_COMPONENTS: [&str; 6] = [
    "qwen-real",
    "llama-real",
    "gemma-real",
    "deepseek-real",
    "mistral-real",
    "olmo-real",
];

fn component_manifest_path(artifact_path: &Path) -> PathBuf {
    let mut path = artifact_path.as_os_str().to_os_string();
    path.push(".magnetar-component.yaml");
    PathBuf::from(path)
}

/// Whether `manifest_text` declares `digest` in its `artifact.digest.value`
/// field. Matches the field itself, not the digest appearing anywhere in the
/// text: a comment that mentions the digest does not pin the Component.
/// A trailing comment after `digest:` or after the value, and single or
/// double quotes around the value, are accepted, as YAML does. Registration reads the same field (`ComponentManifest::from_yaml_bytes`
/// then compares `digest`); this reads it line by line because this helper
/// takes minimal sidecars that registration's full schema would reject.
/// `line` without a trailing YAML comment (a `#` at the start or after a
/// space), trimmed. The digest value has no `#`, so no quoting is considered.
fn without_comment(line: &str) -> &str {
    let mut end = line.len();
    for (index, _) in line.match_indices('#') {
        if index == 0 || line.as_bytes()[index - 1] == b' ' {
            end = index;
            break;
        }
    }
    line[..end].trim()
}

fn manifest_declares_digest(manifest_text: &str, digest: &str) -> bool {
    let mut lines = manifest_text.lines();
    while let Some(line) = lines.next() {
        if without_comment(line) != "digest:" {
            continue;
        }
        let key_indent = line.len() - line.trim_start().len();
        for inner in lines.by_ref() {
            let trimmed = inner.trim_start();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if inner.len() - trimmed.len() <= key_indent {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("value:") {
                let value = without_comment(rest).trim_matches(['"', '\'']);
                if value == digest {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns the manifest for the bytes under test.
///
/// A fresh Component can carry its own sidecar (`<artifact>.magnetar-component.yaml`)
/// when its contract differs from the checked-in fixture; the qualification
/// script renders that sidecar with the fresh digest. Whenever that sidecar
/// exists it wins, and it must declare the digest of `bytes` in its
/// `artifact.digest.value` field, otherwise this panics: a stale sidecar left
/// beside a reused path is refused, not used. Registration then still rejects
/// a wrong digest on its own (`register_inference_component_artifact` compares
/// the manifest's digest with the bytes it receives), so this check is a
/// second line, not the only one.
///
/// Without a sidecar, the historical behavior replaces the fixture digest in
/// the fixture manifest and therefore still requires the fresh executable to
/// have the fixture's WIT contract.
fn component_manifest_bytes(
    fixture_path: &Path,
    original: &[u8],
    override_path: Option<&Path>,
    bytes: &[u8],
) -> Vec<u8> {
    let digest = magnetar_runtime::ComponentDigest::sha256(bytes);
    if let Some(override_path) = override_path {
        let manifest_path = component_manifest_path(override_path);
        if manifest_path.exists() {
            let manifest = fs::read(&manifest_path).expect("fresh Component manifest is readable");
            let manifest_text =
                std::str::from_utf8(&manifest).expect("fresh Component manifest is UTF-8");
            assert!(
                manifest_declares_digest(manifest_text, &digest.value),
                "the fresh Component manifest pins its Component"
            );
            return manifest;
        }
    }

    let original_digest = magnetar_runtime::ComponentDigest::sha256(original);
    let manifest = fs::read_to_string(component_manifest_path(fixture_path))
        .expect("checked-in Component manifest is readable");
    assert!(
        manifest.contains(&original_digest.value),
        "the fixture manifest pins its Component"
    );
    manifest
        .replace(&original_digest.value, &digest.value)
        .into_bytes()
}

#[cfg(test)]
mod tests;

/// Registers [`REAL_COMPONENTS`] and returns the digest of the one whose
/// manifest declares `family` (`compatibility.architecture_families`) --
/// the checkpoint's architecture selects its Model Component, never its
/// name. Panics when none declares it.
pub(crate) fn real_component_for_architecture_family(
    family: &str,
) -> magnetar_runtime::ComponentDigest {
    for name in REAL_COMPONENTS {
        let path = format!(
            "{}/../../magnetar-runtime/fixtures/components/{name}.component.wasm",
            env!("CARGO_MANIFEST_DIR")
        );
        let original = fs::read(&path).expect("checked-in real Component .wasm is readable");
        let override_path = match name {
            "qwen-real" => std::env::var_os("MAGNETAR_QWEN_TEST_COMPONENT"),
            "llama-real" => std::env::var_os("MAGNETAR_LLAMA_TEST_COMPONENT"),
            "deepseek-real" => std::env::var_os("MAGNETAR_DEEPSEEK_TEST_COMPONENT"),
            "gemma-real" => std::env::var_os("MAGNETAR_GEMMA_TEST_COMPONENT"),
            "mistral-real" => std::env::var_os("MAGNETAR_MISTRAL_TEST_COMPONENT"),
            "olmo-real" => std::env::var_os("MAGNETAR_OLMO_TEST_COMPONENT"),
            _ => None,
        }
        .map(PathBuf::from);
        let bytes = match override_path.as_deref() {
            Some(path) => fs::read(path).expect("fresh Model Component is readable"),
            None => original.clone(),
        };
        let manifest = component_manifest_bytes(
            Path::new(&path),
            &original,
            override_path.as_deref(),
            &bytes,
        );
        let digest = magnetar_runtime::ComponentDigest::sha256(&bytes);
        let trust = magnetar_runtime::ComponentTrustStore::default().trust_digest(&digest.value);
        let registered =
            magnetar_runtime::register_inference_component_artifact(bytes, manifest, &trust)
                .unwrap_or_else(|error| panic!("the real {name} Component registers: {error}"));
        if registered
            .manifest
            .supported_architecture_families
            .contains(family)
        {
            return registered.digest;
        }
    }
    panic!("no real Model Component declares architecture family '{family}'")
}

/// Registers the SmolLM2 graph fixture, or the component freshly built by CI.
pub(crate) fn smollm2_component() -> magnetar_runtime::ComponentDigest {
    let root = format!(
        "{}/../../magnetar-runtime/fixtures/components/smollm2-graph.component.wasm",
        env!("CARGO_MANIFEST_DIR")
    );
    let override_path = std::env::var_os("MAGNETAR_SMOLLM2_TEST_COMPONENT").map(PathBuf::from);
    let path = override_path.as_deref().unwrap_or_else(|| Path::new(&root));
    let bytes = fs::read(path).expect("SmolLM2 graph Component is readable");
    let digest = magnetar_runtime::ComponentDigest::sha256(&bytes);
    let original = fs::read(&root).expect("checked-in SmolLM2 graph Component is readable");
    let manifest = component_manifest_bytes(
        Path::new(&root),
        &original,
        override_path.as_deref(),
        &bytes,
    );
    let trust = magnetar_runtime::ComponentTrustStore::default().trust_digest(&digest.value);
    magnetar_runtime::register_inference_component_artifact(bytes, manifest, &trust)
        .expect("SmolLM2 graph Component registers")
        .digest
}

pub(crate) const HIDDEN_SIZE: u64 = 8;
pub(crate) const LAYER_COUNT: u64 = 1;
pub(crate) const ATTENTION_HEAD_COUNT: u64 = 2;
pub(crate) const KV_HEAD_COUNT: u64 = 2;
pub(crate) const HEAD_DIMENSION: u64 = 4;
pub(crate) const INTERMEDIATE_SIZE: u64 = 8;
pub(crate) const VOCAB_SIZE: u64 = 16;

/// Deterministic pseudo-random `f32` in `[-0.5, 0.5]`, purely a function of
/// `seed` -- mirrors `magnetar-runtime`'s own `fixture_value` (private
/// there), reimplemented here since this crate cannot reach it: no RNG
/// dependency, fully reproducible.
fn tensor_value(seed: u64) -> f32 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x2545_F491_4F6C_DD1D);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    ((x % 1000) as f32 / 1000.0) - 0.5
}

pub(crate) fn tensor_values(name: &str, element_count: u64) -> Vec<f32> {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for byte in name.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    (0..element_count)
        .map(|index| tensor_value(hash.wrapping_add(index)))
        .collect()
}

/// Writes a real, production-shaped Hugging Face Qwen bundle (real
/// `config.json`, real `tokenizer.json`/`tokenizer_config.json`, real
/// single-file Safetensors bytes) to `dir`, sized for the tiny
/// architecture constants above. `tied_embeddings=false`, so `lm_head`
/// gets its own real weight tensor.
pub(crate) fn write_tiny_production_bundle(dir: &std::path::Path) {
    let config_json = format!(
        r#"{{
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "hidden_size": {HIDDEN_SIZE},
            "intermediate_size": {INTERMEDIATE_SIZE},
            "num_hidden_layers": {LAYER_COUNT},
            "num_attention_heads": {ATTENTION_HEAD_COUNT},
            "num_key_value_heads": {KV_HEAD_COUNT},
            "head_dim": {HEAD_DIMENSION},
            "vocab_size": {VOCAB_SIZE},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "torch_dtype": "float32",
            "bos_token_id": 0,
            "eos_token_id": 1
        }}"#
    );
    fs::write(dir.join("config.json"), config_json).unwrap();

    // A tiny real WordLevel tokenizer -- enough vocabulary to encode/
    // decode a short ASCII prompt, sized to exactly VOCAB_SIZE.
    let vocab_entries = [
        "<bos>", "<eos>", "hi", "h", "i", " ", "t", "e", "r", "wo", "ld", "!", "a", "b", "c", "d",
    ];
    let mut vocab_json = String::from("{");
    for (id, token) in vocab_entries.iter().take(VOCAB_SIZE as usize).enumerate() {
        if id > 0 {
            vocab_json.push(',');
        }
        vocab_json.push_str(&format!("\"{token}\":{id}"));
    }
    vocab_json.push('}');
    let tokenizer_json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {{"id": 0, "content": "<bos>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}},
                {{"id": 1, "content": "<eos>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {{"type": "WordLevel", "vocab": {vocab_json}, "unk_token": "h"}}
        }}"#
    );
    fs::write(dir.join("tokenizer.json"), tokenizer_json).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"bos_token": "<bos>", "eos_token": "<eos>"}"#,
    )
    .unwrap();

    let q_dim = ATTENTION_HEAD_COUNT * HEAD_DIMENSION;
    let kv_dim = KV_HEAD_COUNT * HEAD_DIMENSION;
    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![VOCAB_SIZE, HIDDEN_SIZE],
        ),
        ("model.norm.weight".into(), vec![HIDDEN_SIZE]),
        ("lm_head.weight".into(), vec![VOCAB_SIZE, HIDDEN_SIZE]),
    ];
    for layer in 0..LAYER_COUNT {
        tensors.push((
            format!("model.layers.{layer}.input_layernorm.weight"),
            vec![HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.self_attn.q_proj.weight"),
            vec![q_dim, HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.self_attn.k_proj.weight"),
            vec![kv_dim, HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.self_attn.v_proj.weight"),
            vec![kv_dim, HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.self_attn.o_proj.weight"),
            vec![HIDDEN_SIZE, q_dim],
        ));
        tensors.push((
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            vec![HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.mlp.up_proj.weight"),
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
        ));
        tensors.push((
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
        ));
    }

    let mut header = String::from("{");
    let mut data = Vec::new();
    for (name, shape) in &tensors {
        let element_count: u64 = shape.iter().product();
        let values = tensor_values(name, element_count);
        let start = data.len() as u64;
        for value in &values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let end = data.len() as u64;
        let shape_text = shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_text}],\"data_offsets\":[{start},{end}]}},"
        ));
    }
    header.pop(); // trailing comma
    header.push('}');

    let mut file = fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.write_all(&data).unwrap();
}
