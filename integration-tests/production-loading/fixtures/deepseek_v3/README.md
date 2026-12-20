# Tiny DeepSeek-V3 routing fixture

Run `python from_kimi.py 1` and `python from_kimi.py 2` after generating the
corresponding `../kimi/tiny-top1` and `tiny-top2` fixtures with
`../kimi/make_reference.py` and its pinned upstream `DeepseekV3ForCausalLM`.
The script copies the deterministic weights, tokenizer and reference logits.
It changes `config.json`'s `model_type` from `kimi_k2` to `deepseek_v3`, so the
Hugging Face loader selects the DeepSeek Model Component. It removes two
Kimi-specific, nonpersistent BF16 rotary buffers that upstream never reads:
their values are derived from RoPE configuration. The reference logits remain
valid because these buffers were inserted into the saved tensor set, not the
upstream model used to compute them. The script updates the reference's
checkpoint name and weight digest to describe the derived file accurately.

The two-layer checkpoints include latent attention, a dense first layer,
sigmoid expert scoring, selection bias, routed scaling and mixed FP8 weights.
They cover top-one and top-two routing. Each declares one group, so neither
exercises a choice between groups. The test is in
`src/tests_deepseek_v2_logits.rs`.
