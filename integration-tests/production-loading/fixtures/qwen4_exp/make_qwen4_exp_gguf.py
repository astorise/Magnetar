"""Writes a tiny Qwen4-Exp bundle (`make_tiny_qwen4_exp.py ... gguf`) as a
`qwen4exp` GGUF file in the conventions of the ISTA-DASLab export of
Qwen3.8-Flash-Next (`support-qwen38-flash-next`, design D9 and D10): the
names and keys llama.cpp's converter writes, and its three changes of value:

  * the gated-delta layers' value heads are reordered from the Hugging Face
    grouped order to the tiled one, in every per-head tensor (the V rows of
    `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias`,
    the V channels of `ssm_conv1d`) and in the *columns* of `ssm_out`;
  * `ssm_a` is `-exp(A_log)`;
  * every zero-centered RMSNorm weight is stored as its multiplier `1 + w`
    (the residual streams' mixers, the n-gram embedding's norms, the per-head
    query and key norms and the indexer's), the gated-delta layers' own norm
    excepted.

The n-gram table, a single tensor outside the blocks, is the bundle's four
shards stacked; the tiny table is `F32` (its rows are two values wide, the
real one is `IQ4_NL`). The file carries the hash arrays the export carries and
the three keys the export lacks (`ple.vocab_size_base`, `ple.vocab_size_divisor`,
`ple.seed`), because the tiny table is not the real one's size.

With `--quantize-experts` the routed experts are written block-quantized, as the
export writes them (it uses the `IQ` formats, which this writer cannot encode):
`ffn_gate_exps` as `Q8_0`, `ffn_up_exps` and `ffn_down_exps` as `Q4_0` (the only
formats this writer can encode that the loader reads), blocks of 32 along each
matrix's input. The bundle's own expert weights are
then replaced by what those blocks decode to, so that `transformers` computes
on exactly the values the file holds: make the file *before* the reference.

Usage: make_qwen4_exp_gguf.py <bundle_dir> <out_dir> [--quantize-experts]   (writes <out_dir>/model.gguf)
"""
import json
import os
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFValueType, GGUFWriter
from gguf.quants import dequantize, quantize
from safetensors.numpy import load_file, save_file

A = "qwen4exp"

# What `--quantize-experts` writes each routed projection as.
EXPERT_TYPES = {
    "gate_proj": GGMLQuantizationType.Q8_0,
    "up_proj": GGMLQuantizationType.Q4_0,
    "down_proj": GGMLQuantizationType.Q4_0,
}


def tiled_heads(heads, key_heads):
    """grouped[g] for each tiled position t: tiled position `copy * key_heads
    + key_head` holds grouped head `key_head * group + copy`."""
    group = heads // key_heads
    return [(t % key_heads) * group + t // key_heads for t in range(heads)]


def permute_blocks(x, axis, first, block, heads, key_heads):
    """`x` with the `heads` blocks of `block` entries along `axis`, from index
    `first`, taken in tiled order."""
    order = tiled_heads(heads, key_heads)
    x = np.moveaxis(x, axis, 0)
    out = x.copy()
    for t, g in enumerate(order):
        out[first + t * block:first + (t + 1) * block] = x[first + g * block:first + (g + 1) * block]
    return np.moveaxis(out, 0, axis)


def main():
    quantize_experts = "--quantize-experts" in sys.argv
    bundle, out = [a for a in sys.argv[1:] if not a.startswith("--")][:2]
    c = json.load(open(f"{bundle}/config.json"))
    t = load_file(f"{bundle}/model.safetensors")
    layers = c["num_hidden_layers"]
    key_heads, value_heads = c["linear_num_key_heads"], c["linear_num_value_heads"]
    kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
    rope = c["rope_parameters"]
    interval = next(i + 1 for i, kind in enumerate(c["layer_types"]) if kind != "linear_attention")
    ple_layers = [layer - 1 for layer in c.get("ple_layer_ids", [])]  # one-indexed upstream, zero-indexed here
    os.makedirs(out, exist_ok=True)
    w = GGUFWriter(f"{out}/model.gguf", A)
    w.add_name("tiny-qwen4exp")

    def u32(name, value):
        w.add_uint32(f"{A}.{name}", int(value))

    u32("block_count", layers)
    u32("context_length", c["max_position_embeddings"])
    u32("embedding_length", c["hidden_size"])
    u32("attention.head_count", c["num_attention_heads"])
    u32("attention.head_count_kv", c["num_key_value_heads"])
    u32("attention.key_length", c["head_dim"])
    u32("attention.value_length", c["head_dim"])
    w.add_float32(f"{A}.attention.layer_norm_rms_epsilon", c["rms_norm_eps"])
    w.add_float32(f"{A}.rope.freq_base", rope["rope_theta"])
    u32("rope.dimension_count", int(c["head_dim"] * rope["partial_rotary_factor"]))
    w.add_array(f"{A}.rope.dimension_sections", [int(s) for s in rope["mrope_section"]] + [0])
    u32("expert_count", c["num_experts"])
    u32("expert_used_count", c["num_experts_per_tok"])
    u32("expert_feed_forward_length", c["moe_intermediate_size"])
    u32("expert_shared_feed_forward_length", c["shared_expert_intermediate_size"])
    u32("ssm.conv_kernel", c["linear_conv_kernel_dim"])
    u32("ssm.state_size", kd)
    u32("ssm.group_count", key_heads)
    u32("ssm.time_step_rank", value_heads)
    u32("ssm.inner_size", value_heads * vd)
    u32("full_attention_interval", interval)
    u32("hyper_connection.count", c["hc_count"])
    u32("hyper_connection.low_rank", c["hc_lowrank"])
    u32("attention.indexer.head_count", c["indexer_n_heads"])
    u32("attention.indexer.key_length", c["indexer_head_dim"])
    u32("attention.indexer.top_k", c["indexer_budget"])
    w.add_array(f"{A}.attention.compress_ratios",
                [0 if kind == "linear_attention" else c["indexer_compress_ratio"] for kind in c["layer_types"]])
    heads_per_ngram, ngram_size = c["heads_per_ngram"], c["ngram_size"]
    heads = (ngram_size - 1) * heads_per_ngram
    if ple_layers:
        w.add_array(f"{A}.ple.layers", ple_layers)
        u32("ple.ngram_size", ngram_size)
        u32("ple.heads_per_ngram", heads_per_ngram)
        u32("ple.conv_kernel", c["ple_conv_kernel_size"])
        u32("ple.eos_token_id", c["eos_token_id"])
        u32("embedding_length_per_layer_input", c["ple_embed_dim"] // heads)
        prefix = f"model.layers.{ple_layers[0]}.ple.ple_embedding."
        # `u64` arrays, as the export writes them: the multipliers do not fit 32 bits.
        for name, source in (("layer_multipliers", "layer_multipliers"),
                             ("head_offsets", "ngram_heads_offsets"),
                             ("head_vocab_sizes", "ngram_heads_vocab_sizes")):
            w.add_key_value(f"{A}.ple.{name}", [int(v) for v in t[prefix + source]],
                            GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT64)
        # The export has no such keys (its table is the full size).
        u32("ple.vocab_size_base", c["ngram_vocab_size_base"])
        u32("ple.vocab_size_divisor", c["make_ngram_vocab_size_divisible_by"])
        u32("ple.seed", c["seed"])
    vocab = c["vocab_size"]
    w.add_uint32("tokenizer.ggml.eos_token_id", c["eos_token_id"])
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", ["a", "b", "ab"] + [f"t{i}" for i in range(3, vocab)])
    w.add_array("tokenizer.ggml.merges", ["a b"])

    def put(name, x):
        w.add_tensor(name, np.ascontiguousarray(x.astype(np.float32)))

    def norm(name, x):
        """A zero-centered norm weight, stored as its multiplier."""
        put(name, 1.0 + x)

    put("token_embd.weight", t["model.embed_tokens.weight"])
    put("output.weight", t["lm_head.weight"])
    mixer = "model.hyper_connection_mixer."
    norm("output_hc_norm.weight", t[mixer + "hc_norm.weight"])
    put("output_hc_down.weight", t[mixer + "input_mix_weight_down.weight"])
    put("output_hc_up.weight", t[mixer + "input_mix_weight_up.weight"])
    if ple_layers:
        shards = sorted(k for k in t if k.startswith(prefix + "ngram_embedding.shard_"))
        put("per_layer_token_embd.weight", np.concatenate([t[k] for k in shards]))

    for i in range(layers):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        for src, dst in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            norm(f"{b}{dst}_norm.weight", t[f"{p}{src}.hc_norm.weight"])
            put(f"{b}{dst}_down.weight", t[f"{p}{src}.input_mix_weight_down.weight"])
            put(f"{b}{dst}_up.weight", t[f"{p}{src}.input_mix_weight_up.weight"])
            put(f"{b}{dst}_inject.weight", t[f"{p}{src}.block_inject_weight.weight"])
        if c["layer_types"][i] == "linear_attention":
            la = p + "linear_attn."
            tile = lambda x, axis, first, block: permute_blocks(x, axis, first, block, value_heads, key_heads)
            v_rows = 2 * key_heads * kd
            put(b + "attn_qkv.weight", tile(t[la + "in_proj_qkv.weight"], 0, v_rows, vd))
            put(b + "attn_gate.weight", tile(t[la + "in_proj_z.weight"], 0, 0, vd))
            put(b + "ssm_alpha.weight", tile(t[la + "in_proj_a.weight"], 0, 0, 1))
            put(b + "ssm_beta.weight", tile(t[la + "in_proj_b.weight"], 0, 0, 1))
            conv = t[la + "conv1d.weight"][:, 0, :]
            put(b + "ssm_conv1d.weight", tile(conv, 0, v_rows, vd))
            put(b + "ssm_a", tile(-np.exp(t[la + "A_log"]), 0, 0, 1))
            put(b + "ssm_dt.bias", tile(t[la + "dt_bias"], 0, 0, 1))
            put(b + "ssm_norm.weight", t[la + "norm.weight"])
            put(b + "ssm_out.weight", tile(t[la + "out_proj.weight"], 1, 0, vd))
        else:
            sa = p + "self_attn."
            put(b + "attn_q.weight", t[sa + "q_proj.weight"])
            put(b + "attn_k.weight", t[sa + "k_proj.weight"])
            put(b + "attn_v.weight", t[sa + "v_proj.weight"])
            put(b + "attn_output.weight", t[sa + "o_proj.weight"])
            norm(b + "attn_q_norm.weight", t[sa + "q_norm.weight"])
            norm(b + "attn_k_norm.weight", t[sa + "k_norm.weight"])
            qk = t[sa + "indexer.index_qk_proj.weight"]
            q_rows = c["indexer_n_heads"] * c["indexer_head_dim"]
            put(b + "indexer.q_proj.weight", qk[:q_rows])
            put(b + "indexer.k_proj.weight", qk[q_rows:])
            norm(b + "indexer.q_norm.weight", t[sa + "indexer.q_layernorm.weight"])
            norm(b + "indexer.k_norm.weight", t[sa + "indexer.k_layernorm.weight"])
        mlp = p + "mlp."
        put(b + "ffn_gate_inp.weight", t[mlp + "gate.weight"])
        experts = c["num_experts"]
        for hf, dst in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
            stacked = np.stack([t[f"{mlp}experts.{e}.{hf}.weight"] for e in range(experts)])
            if not quantize_experts:
                put(f"{b}{dst}.weight", stacked)
                continue
            kind = EXPERT_TYPES[hf]
            blocks = quantize(np.ascontiguousarray(stacked.astype(np.float32)), kind)
            w.add_tensor(f"{b}{dst}.weight", blocks, raw_dtype=kind)
            decoded = dequantize(blocks, kind)
            for e in range(experts):
                t[f"{mlp}experts.{e}.{hf}.weight"] = np.ascontiguousarray(decoded[e])
        for hf, dst in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
            put(f"{b}{dst}.weight", t[f"{mlp}shared_expert.{hf}.weight"])
        put(b + "ffn_gate_inp_shexp.weight", t[mlp + "shared_expert_gate.weight"][0])
        if i in ple_layers:
            pl = p + "ple."
            put(b + "ple_key.weight", t[pl + "key_proj.weight"])
            put(b + "ple_value.weight", t[pl + "value_proj.weight"])
            put(b + "ple_conv1d.weight", t[pl + "conv1d.weight"][:, 0, :])
            norm(b + "ple_norm_key.weight", t[pl + "norm_key.weight"])
            norm(b + "ple_norm_query.weight", t[pl + "norm_query.weight"])
            norm(b + "ple_norm_conv.weight", t[pl + "norm_conv.weight"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    if quantize_experts:
        save_file(t, f"{bundle}/model.safetensors", metadata={"format": "pt"})
    print(f"{out}/model.gguf")


if __name__ == "__main__":
    main()
