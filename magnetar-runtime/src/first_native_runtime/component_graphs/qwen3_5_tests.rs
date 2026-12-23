//! The Qwen Component's history prefill exports on the tiny checkpoint of the
//! Qwen3.5 architecture (`integration-tests/production-loading/fixtures/
//! qwen3_5/hybrid`), against the logits `transformers` computed for it. Its
//! weights are random: this checks the computation, not a trained model.

use super::tests::{HistoryRig, register_qwen_1_20_component};
use super::*;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../integration-tests/production-loading/fixtures/qwen3_5/hybrid")
}

fn read_json(name: &str) -> Value {
    let path = fixture_directory().join(name);
    serde_json::from_slice(&std::fs::read(&path).unwrap())
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn integer(value: &Value, field: &str) -> u64 {
    value[field]
        .as_u64()
        .unwrap_or_else(|| panic!("config.json has no integer {field}"))
}

/// The checkpoint's model configuration, read the way the Hugging Face
/// loader reads a `qwen3_5_text` `config.json`.
fn model_config_of(config: &Value) -> FirstNativeModelConfig {
    assert_eq!(config["model_type"], "qwen3_5_text");
    assert_eq!(config["hidden_act"], "silu");
    assert_eq!(config["tie_word_embeddings"], true);
    assert_eq!(config["attention_bias"], false);
    let rope = &config["rope_parameters"];
    assert_eq!(rope["rope_type"], "default");
    let layers = integer(config, "num_hidden_layers");
    let head_dim = integer(config, "head_dim");
    let kv_heads = integer(config, "num_key_value_heads");
    let intermediate = integer(config, "intermediate_size");
    let rope_theta = rope["rope_theta"].as_f64().unwrap();
    let mut model_config = FirstNativeModelConfig::new(
        crate::first_native_architecture_metadata(
            integer(config, "hidden_size"),
            layers,
            integer(config, "num_attention_heads"),
            kv_heads,
            head_dim,
            intermediate,
            integer(config, "vocab_size"),
            integer(config, "max_position_embeddings"),
        ),
        crate::FirstNativeRopeConfig {
            base: rope_theta,
            ..crate::FirstNativeRopeConfig::standard(head_dim)
        },
    );
    model_config.hidden_activation = Some("silu".into());
    model_config.rmsnorm_epsilon = config["rms_norm_eps"].as_f64().unwrap() as f32;
    model_config.tied_embeddings = true;
    // A quarter of each full-attention head rotates.
    model_config.layer_layout = Some(vec![
        crate::LayerSpec {
            sliding_window: None,
            head_dim,
            num_key_value_heads: kv_heads as u32,
            rope_theta,
            partial_rotary_factor: Some(rope["partial_rotary_factor"].as_f64().unwrap()),
            value_from_key: false,
            kv_source_layer: None,
            intermediate_size: intermediate,
        };
        layers as usize
    ]);
    let layer_types: Vec<&str> = config["layer_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|kind| kind.as_str().unwrap())
        .collect();
    assert_eq!(layer_types.len() as u64, layers);
    model_config.linear_attention = Some(crate::LinearAttentionConfig {
        layers: layer_types
            .iter()
            .map(|kind| match *kind {
                "linear_attention" => true,
                "full_attention" => false,
                other => panic!("unexpected layer type {other}"),
            })
            .collect(),
        key_heads: integer(config, "linear_num_key_heads") as u32,
        value_heads: integer(config, "linear_num_value_heads") as u32,
        key_head_dim: integer(config, "linear_key_head_dim"),
        value_head_dim: integer(config, "linear_value_head_dim"),
        conv_kernel: integer(config, "linear_conv_kernel_dim") as u32,
    });
    // Qwen3.5's norms scale by `1 + weight`, and its attention is gated.
    model_config.norm_weight_offset = Some(1.0);
    model_config.attention_output_gate = true;
    model_config
}

/// The tensors of a safetensors file: an 8-byte little-endian header length,
/// a JSON header, then the data. Only 32-bit floats are read.
fn read_safetensors(path: &std::path::Path) -> BTreeMap<String, HostTensor> {
    let bytes = std::fs::read(path).unwrap();
    let header_length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_length]).unwrap();
    let data = &bytes[8 + header_length..];
    header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| *name != "__metadata__")
        .map(|(name, entry)| {
            assert_eq!(entry["dtype"], "F32", "{name}");
            let shape: Vec<u64> = entry["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|dimension| dimension.as_u64().unwrap())
                .collect();
            let [begin, end] =
                [0, 1].map(|at| entry["data_offsets"][at].as_u64().unwrap() as usize);
            let (words, rest) = data[begin..end].as_chunks::<4>();
            assert!(rest.is_empty(), "{name}: a partial 32-bit value");
            let values: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
            (name.clone(), HostTensor::new(shape, values).unwrap())
        })
        .collect()
}

/// `[rows, columns]` as `[columns, rows]`.
fn transposed(tensor: &HostTensor) -> HostTensor {
    let [rows, columns] = tensor.shape[..] else {
        panic!("not a matrix: {:?}", tensor.shape);
    };
    let (rows, columns) = (rows as usize, columns as usize);
    let data: Vec<f32> = (0..columns)
        .flat_map(|column| (0..rows).map(move |row| (row, column)))
        .map(|(row, column)| tensor.data[row * columns + column])
        .collect();
    HostTensor::new([columns as u64, rows as u64], data).unwrap()
}

/// The checkpoint's tensors under the graph-facing names and orientations
/// the Component expects: projections as `[in, out]`, the depthwise
/// convolution as `[channels, kernel]`, and the tied output head derived
/// from the embedding table.
fn graph_facing_weights(raw: BTreeMap<String, HostTensor>) -> BTreeMap<String, HostTensor> {
    let mut weights = BTreeMap::new();
    for (name, tensor) in raw {
        let name = name.strip_prefix("model.").expect(&name).to_string();
        let (name, tensor) = match name.as_str() {
            "embed_tokens.weight" => ("token_embedding".to_string(), tensor),
            "norm.weight" => ("final_norm".to_string(), tensor),
            _ => {
                let rest = name.strip_prefix("layers.").expect(&name);
                let (layer, field) = rest.split_once('.').unwrap();
                let field = match field {
                    "input_layernorm.weight" => "input_norm",
                    "post_attention_layernorm.weight" => "post_attn_norm",
                    "linear_attn.A_log" => "linear_attn.a_log",
                    "linear_attn.dt_bias" => "linear_attn.dt_bias",
                    other => other.strip_suffix(".weight").expect(other),
                };
                let field = match field {
                    "linear_attn.in_proj_qkv" => "linear_attn.in_qkv",
                    "linear_attn.in_proj_z" => "linear_attn.in_z",
                    "linear_attn.in_proj_a" => "linear_attn.in_a",
                    "linear_attn.in_proj_b" => "linear_attn.in_b",
                    "linear_attn.out_proj" => "linear_attn.out",
                    other => other,
                };
                let tensor = if field.contains("proj") {
                    transposed(&tensor)
                } else if field == "linear_attn.conv1d" {
                    let [channels, 1, kernel] = tensor.shape[..] else {
                        panic!("convolution shape {:?}", tensor.shape);
                    };
                    HostTensor::new([channels, kernel], tensor.data).unwrap()
                } else {
                    tensor
                };
                (format!("layers.{layer}.{field}"), tensor)
            }
        };
        weights.insert(name, tensor);
    }
    let lm_head = transposed(&weights["token_embedding"]);
    weights.insert("lm_head".into(), lm_head);
    weights
}

/// The largest difference between the last row's logits and the reference's
/// first step, over the 32 logits the reference stores for that step (its top
/// 32 of the 64). The other 32 are not in `reference.json`, so the whole row is
/// not compared. The step's `full_digest` is a SHA-256 of all 64 float32 values,
/// which only a bit-identical computation matches; the Runtime's differs from
/// `transformers` by about 6e-6, so the digest is not compared either. Checks
/// first that the same token wins.
fn difference_from_reference(row: &[f32], reference: &Value) -> f32 {
    let step = &reference["steps"][0];
    assert_eq!(step["vocab_size"].as_u64().unwrap() as usize, row.len());
    let winner = row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(winner as u64, step["sampled_token_id"].as_u64().unwrap());
    let top = step["top"].as_array().unwrap();
    assert_eq!(top.len(), 32);
    top.iter()
        .map(|entry| {
            let token = entry["token_id"].as_u64().unwrap() as usize;
            (row[token] - entry["logit"].as_f64().unwrap() as f32).abs()
        })
        .fold(0.0, f32::max)
}

#[test]
fn the_qwen_components_history_prefill_continues_the_tiny_qwen3_5_checkpoint() {
    let (digest, _turn) = register_qwen_1_20_component();

    let config_json = read_json("config.json");
    let reference = read_json("reference.json");
    let model_config = model_config_of(&config_json);
    let config = architecture_config_from_first_native_model_config(&model_config);
    let checkpoint = graph_facing_weights(read_safetensors(
        &fixture_directory().join("model.safetensors"),
    ));
    let ids: Vec<u32> = reference["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect();
    let width = config.vocab_size as usize;
    let tolerance = 1e-3;

    let mut rig = HistoryRig::new(&digest, model_config, config, |shapes| {
        assert_eq!(
            checkpoint.keys().collect::<Vec<_>>(),
            shapes.keys().collect::<Vec<_>>(),
            "the checkpoint's tensors are not the Component's weights"
        );
        for (name, shape) in shapes {
            assert_eq!(&checkpoint[name].shape, shape, "{name}");
        }
        checkpoint.clone()
    });

    // The whole prompt in one prefill, against `transformers`.
    let (whole, graph) = rig.whole_prompt("qwen3-5-whole", &ids);
    assert!(
        graph
            .nodes
            .values()
            .any(|node| node.operator.name() == "gated-delta-mixer"),
        "the prefill graph has no gated-delta node: the checkpoint is not run as a hybrid"
    );
    let last_row = |logits: &[f32]| logits[logits.len() - width..].to_vec();
    let whole_difference = difference_from_reference(&last_row(&whole.data), &reference);
    eprintln!("QWEN3.5 whole prompt against transformers: {whole_difference:e}");
    assert!(whole_difference <= tolerance);

    // The same prompt as history prefills of different lengths, then with
    // every later chunk split into two layer segments.
    let chunks = [5u64, 1, 7, 3, 2];
    for (label, split) in [("chunks", None), ("segments after layer 2", Some(2))] {
        let run = rig.run_chunks(
            &format!("qwen3-5-{}", label.replace(' ', "-")),
            &ids,
            &chunks,
            false,
            split,
            &whole,
        );
        let difference = difference_from_reference(&last_row(&run.logits), &reference);
        eprintln!(
            "QWEN3.5 {label}, worst relative differences from the whole prompt {:?}, \
             last row against transformers {difference:e}",
            run.diffs
        );
        assert!(
            run.diffs.iter().all(|diff| *diff < tolerance),
            "{label} diverge from the whole prompt: {:?}",
            run.diffs
        );
        assert!(difference <= tolerance);
    }

    // Without the recurrent state, or with another first token, the later
    // chunks move: the comparison is not vacuous.
    let reset = rig
        .run_chunks("qwen3-5-reset", &ids, &chunks, true, None, &whole)
        .diffs;
    eprintln!("QWEN3.5 recurrent state reset per chunk: {reset:?}");
    assert!(
        reset[1..].iter().any(|diff| *diff > tolerance),
        "resetting the recurrent state changed nothing"
    );
    let mut changed = ids.clone();
    changed[0] = (changed[0] + 3) % config_json["vocab_size"].as_u64().unwrap() as u32;
    let control = rig
        .run_chunks("qwen3-5-control", &changed, &chunks, false, None, &whole)
        .diffs;
    eprintln!("QWEN3.5 first token changed: {control:?}");
    assert!(
        control[1..].iter().all(|diff| *diff > tolerance),
        "changing the first token did not reach every later chunk"
    );
}
