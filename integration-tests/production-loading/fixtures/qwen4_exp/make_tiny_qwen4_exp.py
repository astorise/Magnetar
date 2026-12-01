"""Tiny random Qwen4ExpForCausalLM bundles with well-scaled weights.

Variants:
  sigmoid The same with the linear layers' output gate a sigmoid
          (`output_gate_type`), and other weights.
  ple     The `dense` bundle with an n-gram embedding in layer 0 (`ple_layer_ids`
          [1]: 16 hashed heads of 2 values, convolution kernel 4 and dilation 3).
  gguf    `sigmoid` with the n-gram embedding of `ple`: every form the
          ISTA-DASLab export has, to be written as a GGUF file in the
          export's conventions (`make_qwen4_exp_gguf.py`).
  gguf_experts
          `gguf` with 16 routed experts (top 2) of width 64, so that every
          expert matrix is a whole number of 32-value blocks along its input
          and its bundle's experts can be written block-quantized
          (`make_qwen4_exp_gguf.py --quantize-experts`).
  big     The `ple` bundle with a table of millions of rows of 32 values
          (`ple_embed_dim` 512; `ngram_vocab_size_base` is the optional third
          argument, 400000 by default: 6.4 million rows, 820 MB, past the
          Reference semantics' 67 million element cap, so only a table read by
          row can run it; 120000 gives 1.9 million rows, 245 MB, under it), to
          time a table read by row against one staged whole. Not checked in:
          generate it where it is measured.
  prune   The `dense` bundle with an indexer that prunes (budget 8 in blocks of
          2: a query keeps at most 9 tokens, so attention is sparse from the
          10th visible token), and other weights.
  dense   4 layers: linear, indexed, linear, indexed attention. Gated-delta
          mixers with 2 key heads and 4 value heads of 8 (kernel 4), gated
          attention with 2 query heads and 1 KV head of 16, a quarter of each
          head rotating, 4 residual streams (low rank 6), 4 experts (top 2)
          with a gated shared expert. The indexer keeps whole sequences
          (budget 32 in blocks of 4: dense up to 35 tokens).
Usage: make_tiny_qwen4_exp.py <out_dir> <variant> [ngram_vocab_size_base (big)]
"""
import json, os, sys
import torch
from transformers import Qwen4ExpForCausalLM
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

VOCAB = 64


def config(variant, ngram_base=400000):
    if variant not in ("dense", "sigmoid", "ple", "prune", "big", "gguf", "gguf_experts"):
        raise SystemExit(f"unknown variant {variant}")
    big = variant == "big"
    ple = {"ple_layer_ids": [1], "ple_embed_dim": 512 if big else 32,
           "ple_conv_kernel_size": 4,
           "ngram_size": 3, "heads_per_ngram": 8,
           "ngram_vocab_size_base": ngram_base if big else 40,
           "make_ngram_vocab_size_divisible_by": 8, "seed": 1234,
           "split_ngram_parts": 4} if variant in ("ple", "big", "gguf", "gguf_experts") else {}
    many = variant == "gguf_experts"
    return Qwen4ExpTextConfig(
        **ple,
        output_gate_type="sigmoid" if variant in ("sigmoid", "gguf", "gguf_experts") else None,
        vocab_size=VOCAB, hidden_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
        moe_intermediate_size=64 if many else 12, shared_expert_intermediate_size=12,
        num_experts=16 if many else 4, num_experts_per_tok=2,
        hc_count=4, hc_lowrank=6,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8,
        indexer_budget=8 if variant == "prune" else 32,
        indexer_compress_ratio=2 if variant == "prune" else 4,
        rope_parameters={"rope_type": "default", "rope_theta": 100.0,
                         "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0]},
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )


def scaled_init(model, seed):
    g = torch.Generator().manual_seed(seed)
    normal = lambda shape, std: torch.randn(shape, generator=g) * std
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                p.copy_(torch.log(torch.empty(p.shape).uniform_(1.0, 8.0, generator=g)))
            elif name.endswith("linear_attn.dt_bias"):
                p.copy_(normal(p.shape, 0.5))
            elif name.endswith("linear_attn.conv1d.weight"):
                p.copy_(normal(p.shape, 0.5))
            elif name.endswith("linear_attn.norm.weight"):
                # The mixer's gated norm keeps its plain weight.
                p.copy_(1.0 + normal(p.shape, 0.2))
            elif p.ndim == 1:
                # Zero-centered norms: the scale is 1 + weight.
                p.copy_(normal(p.shape, 0.2))
            elif "experts" in name:
                p.copy_(normal(p.shape, p.shape[-1] ** -0.5))
            elif name == "model.embed_tokens.weight":
                p.copy_(normal(p.shape, 0.5))
            else:
                p.copy_(normal(p.shape, p.shape[-1] ** -0.5))


def main():
    out, variant = sys.argv[1], sys.argv[2]
    ngram_base = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
    torch.manual_seed(0)
    model = Qwen4ExpForCausalLM(config(variant, ngram_base)).float().eval()
    scaled_init(model, {"dense": 1, "sigmoid": 2, "ple": 3, "prune": 4, "big": 5, "gguf": 6, "gguf_experts": 7}[variant])
    model.save_pretrained(out, safe_serialization=True)
    vocab = {f"t{i}": i for i in range(VOCAB)}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
        "decoder": None, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"},
    }
    with open(os.path.join(out, "tokenizer.json"), "w") as f:
        json.dump(tokenizer, f)
    with open(os.path.join(out, "tokenizer_config.json"), "w") as f:
        json.dump({}, f)
    print(out, variant)


if __name__ == "__main__":
    main()
