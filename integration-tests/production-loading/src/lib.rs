//! Real production Qwen loading end-to-end proof
//! (`implement-production-qwen-model-loading` task group 12).
//!
//! Neither `magnetar-runtime` nor `loaders/huggingface` can prove this on
//! its own: `magnetar-runtime` never depends on `loaders/huggingface`
//! (and must not -- `production-model-ingestion`'s externalization
//! boundary), and `loaders/huggingface`'s own tests deliberately stop at
//! its ingestion contract's output (a normalized `ModelManifest` plus a
//! payload source), never reaching Model Loading, the real Qwen
//! Component, or generation. This crate is the third party that can hold
//! both: a tiny, deterministic, but genuinely production-shaped Hugging
//! Face bundle (real `config.json`, real `tokenizer.json`, real
//! Safetensors bytes) written to a temp directory, ingested through the
//! real external `HuggingFaceIngestor`, loaded through
//! `magnetar_runtime::load_production_model_instance`, and executed
//! through the real compiled Qwen Component and Reference CPU Provider --
//! no fixture manifest, no `qwen-test` identity, anywhere in this path.
//! `tests_production_loading_cuda_e2e.rs` proves the same real ingested
//! artifact and Component on real CUDA hardware instead (task 12.3), with
//! zero CUDA-specific code in `magnetar-runtime` itself. No library code
//! of its own.

#[cfg(test)]
mod logit_comparison;
#[cfg(test)]
mod mapped_tables;
#[cfg(test)]
mod stall_watch;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests_chunked_prefill;
#[cfg(test)]
mod tests_decode_program_state;
#[cfg(test)]
mod tests_deepseek_v2_logits;
#[cfg(test)]
mod tests_deepseek_v2_real_checkpoint;
#[cfg(test)]
mod tests_early_prefill_refusal;
#[cfg(test)]
mod tests_expert_ranking;
#[cfg(test)]
mod tests_external_kernel;
#[cfg(test)]
mod tests_fp8_logits;
#[cfg(test)]
mod tests_gemma4_logits;
#[cfg(test)]
mod tests_gemma4_real_checkpoint;
#[cfg(test)]
mod tests_gguf_loading_e2e;
#[cfg(test)]
mod tests_gguf_real_checkpoint_smoke;
#[cfg(test)]
mod tests_glm_logits;
#[cfg(test)]
mod tests_gptq_real_checkpoint;
#[cfg(test)]
mod tests_kernel_package_component;
#[cfg(test)]
mod tests_kev_real_head;
#[cfg(test)]
mod tests_kimi_logits;
#[cfg(test)]
mod tests_kv_precision_quality;
#[cfg(test)]
mod tests_laya_real_checkpoint;
#[cfg(test)]
mod tests_laya_reference;
#[cfg(test)]
mod tests_mistral_logits;
#[cfg(test)]
mod tests_mixed_weight_storage;
#[cfg(test)]
mod tests_nemotron_profile;
#[cfg(test)]
mod tests_olala_attention_checkpoint;
#[cfg(test)]
mod tests_olala_block_profile;
#[cfg(test)]
mod tests_olala_embedding_materialization;
#[cfg(test)]
mod tests_olala_loader_graph;
#[cfg(test)]
mod tests_olala_loader_profile;
#[cfg(test)]
mod tests_olala_mamba3_profile;
#[cfg(test)]
mod tests_olala_windowed_attention;
#[cfg(test)]
mod tests_olmo3_logits;
#[cfg(test)]
mod tests_packed_weights_quality;
#[cfg(test)]
mod tests_production_loading_cuda_e2e;
#[cfg(test)]
mod tests_production_loading_e2e;
#[cfg(test)]
mod tests_qwen3_5_logits;
#[cfg(test)]
mod tests_qwen3_5_real_checkpoint;
#[cfg(test)]
mod tests_qwen4_exp_logits;
#[cfg(test)]
mod tests_qwen4exp_real_export;
#[cfg(test)]
mod tests_real_checkpoint_gate_tests;
#[cfg(test)]
mod tests_real_checkpoint_multi_gpu_segment;
#[cfg(test)]
mod tests_real_checkpoint_numerics;
#[cfg(test)]
mod tests_real_checkpoint_qualification;
#[cfg(test)]
mod tests_real_checkpoint_smoke;
#[cfg(test)]
mod tests_real_checkpoint_speculation;
#[cfg(test)]
mod tests_recurrent_state_transfer;
#[cfg(test)]
mod tests_recurrent_step_session;
#[cfg(test)]
mod tests_smollm2_logits;
#[cfg(test)]
mod tests_smollm3_logits;
#[cfg(test)]
mod tests_tensor_core_quality;
#[cfg(test)]
mod tests_turboquant_kv_gains;
