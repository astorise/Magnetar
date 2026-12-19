//! Multiplexed LoRA conformance on the Reference CPU fixture
//! (`multiplex-models-and-lora-adapters`, task 2.2).
//!
//! Real code under test: the bounded [`AdapterSlotPool`] and its leases, the
//! adapter-set identity, and the KV and prefix cache compatibility and
//! fingerprints that bind that identity.
//!
//! Test-local (simulated): the adapted forward. The Runtime has no LoRA apply
//! path, so the toy model below computes `base + scale * B(A h)` inside this
//! file, with `reference_cpu::matmul` for the products. The check therefore
//! proves that interleaved sessions read the weights of their own lease, and
//! that cache keys separate adapters. It does not prove a production LoRA
//! kernel. The LoRA scale is fixed at 2.0, which equals the alpha/rank of the
//! shared artifact fixture.

use crate::adapter::AdapterSetId;
use crate::adapter::tests::{artifact, base};
use crate::adapter::{
    AdapterArtifact, AdapterArtifactId, AdapterDigest, AdapterName, AdapterRevision,
};
use crate::adapter_slots::{AdapterSlotPool, AdapterSlotPoolConfig};
use crate::kv_cache::KvCacheCompatibility;
use crate::prefix_cache::{PrefixCacheCompatibility, PrefixCacheFingerprint};
use crate::reference_cpu::matmul;
use crate::{GenerationModelReference, HostTensor, InferenceSessionId, TokenizerId};
use std::collections::BTreeMap;

const VOCAB: usize = 4;
const HIDDEN: usize = 3;
const RANK: usize = 2;
const STEPS: usize = 5;
const LORA_SCALE: f32 = 2.0;

struct ToyModel {
    embedding: Vec<f32>,
    base_weight: Vec<f32>,
}

#[derive(Clone)]
struct LoraWeights {
    a: Vec<f32>,
    b: Vec<f32>,
}

fn toy_model() -> ToyModel {
    let fill = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 5 + salt) % 7) as f32 - 3.0)
            .collect()
    };
    ToyModel {
        embedding: fill(VOCAB * HIDDEN, 1),
        base_weight: fill(VOCAB * HIDDEN, 4),
    }
}

fn lora_weights(seed: usize) -> LoraWeights {
    let fill = |count: usize, salt: usize| -> Vec<f32> {
        (0..count)
            .map(|i| ((seed * 31 + salt + i * 17) % 13) as f32 - 6.0)
            .collect()
    };
    LoraWeights {
        a: fill(RANK * HIDDEN, 1),
        b: fill(VOCAB * RANK, 7),
    }
}

fn tensor(rows: usize, cols: usize, data: &[f32]) -> HostTensor {
    HostTensor::new([rows as u64, cols as u64], data.to_vec()).unwrap()
}

/// Logits for `token`: base projection, plus the adapter delta when given.
fn logits(model: &ToyModel, adapter: Option<&LoraWeights>, token: usize) -> Vec<f32> {
    let hidden = tensor(
        1,
        HIDDEN,
        &model.embedding[token * HIDDEN..(token + 1) * HIDDEN],
    );
    let weight = tensor(VOCAB, HIDDEN, &model.base_weight);
    let base_logits = matmul(&hidden, &weight, false, true).unwrap().data;
    match adapter {
        None => base_logits,
        Some(lora) => {
            let a = tensor(RANK, HIDDEN, &lora.a);
            let b = tensor(VOCAB, RANK, &lora.b);
            let mid = matmul(&hidden, &a, false, true).unwrap();
            let delta = matmul(&mid, &b, false, true).unwrap().data;
            base_logits
                .iter()
                .zip(delta)
                .map(|(base, delta)| base + LORA_SCALE * delta)
                .collect()
        }
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, &value)| {
            if value > best.1 { (index, value) } else { best }
        })
        .0
}

/// Greedy decode state of one session.
struct Decode {
    token: usize,
    output: Vec<usize>,
}

impl Decode {
    fn new() -> Self {
        Self {
            token: 0,
            output: Vec::new(),
        }
    }

    fn step(&mut self, model: &ToyModel, adapter: Option<&LoraWeights>) {
        let next = argmax(&logits(model, adapter, self.token));
        self.output.push(next);
        self.token = next;
    }
}

/// Reference: one request run alone, with no pool and no other session.
fn isolated(model: &ToyModel, adapter: Option<&LoraWeights>) -> Vec<usize> {
    let mut decode = Decode::new();
    for _ in 0..STEPS {
        decode.step(model, adapter);
    }
    decode.output
}

fn adapter_named(name: &str) -> AdapterArtifact {
    let hash = name.bytes().fold(0u64, |acc, byte| {
        acc.wrapping_mul(131).wrapping_add(u64::from(byte))
    });
    let mut adapter = artifact();
    adapter.id = AdapterArtifactId::new(
        AdapterName::new(name).unwrap(),
        AdapterRevision::new("r1").unwrap(),
        AdapterDigest::parse(format!("sha256:{hash:064x}")).unwrap(),
    );
    adapter
}

fn session(name: &str) -> InferenceSessionId {
    InferenceSessionId::new(name).unwrap()
}

fn slot_pool(max_slots: usize) -> AdapterSlotPool {
    AdapterSlotPool::new(
        GenerationModelReference::LoadedModelContext("toy-qwen".into()),
        base(),
        AdapterSlotPoolConfig {
            max_slots,
            adapter_byte_budget: None,
        },
    )
    .unwrap()
}

fn prefix_compatibility(adapter: Option<AdapterSetId>) -> PrefixCacheCompatibility {
    let mut compatibility = PrefixCacheCompatibility::new(
        GenerationModelReference::LoadedModelContext("toy-qwen".into()),
        TokenizerId::new("toy-tokenizer").unwrap(),
    );
    compatibility.model_revision = Some("v1".into());
    compatibility.tokenizer_revision = Some("t1".into());
    compatibility.template = Some("plain".into());
    compatibility.position_encoding = Some("rope".into());
    compatibility.attention_implementation = Some("reference".into());
    compatibility.adapter = adapter;
    compatibility
}

#[test]
fn two_concurrent_sessions_with_distinct_adapters_match_isolated_adapted_references() {
    let model = toy_model();
    let adapter_a = adapter_named("tenant-a");
    let adapter_b = adapter_named("tenant-b");
    let weights: BTreeMap<AdapterArtifactId, LoraWeights> = [
        (adapter_a.id.clone(), lora_weights(1)),
        (adapter_b.id.clone(), lora_weights(8)),
    ]
    .into_iter()
    .collect();

    let reference_a = isolated(&model, Some(&weights[&adapter_a.id]));
    let reference_b = isolated(&model, Some(&weights[&adapter_b.id]));
    let reference_base = isolated(&model, None);
    // The fixture only means something if the adapters change the output.
    assert_ne!(reference_a, reference_b);
    assert_ne!(reference_a, reference_base);
    assert_ne!(reference_b, reference_base);

    let mut pool = slot_pool(4);
    let lease_a = pool.attach(&adapter_a, 1_000, &session("s1")).unwrap();
    let lease_b = pool.attach(&adapter_b, 1_000, &session("s2")).unwrap();
    assert_eq!(pool.active_lease_count(), 2);
    assert_ne!(lease_a.adapter_set, lease_b.adapter_set);

    // Interleave the two sessions one token at a time, as concurrent decode
    // does. Each session reads the weights its own lease names.
    let leases = [&lease_a, &lease_b];
    let mut decodes = [Decode::new(), Decode::new()];
    for _ in 0..STEPS {
        for (decode, lease) in decodes.iter_mut().zip(leases) {
            decode.step(&model, Some(&weights[&lease.adapter]));
        }
    }
    assert_eq!(decodes[0].output, reference_a);
    assert_eq!(decodes[1].output, reference_b);

    // KV and prefix keys separate the two adapters.
    let model_ref = GenerationModelReference::LoadedModelContext("toy-qwen".into());
    let tokenizer = TokenizerId::new("toy-tokenizer").unwrap();
    let kv_a = KvCacheCompatibility::new(model_ref.clone(), tokenizer.clone())
        .with_adapter_set(lease_a.adapter_set.clone());
    let kv_b = KvCacheCompatibility::new(model_ref, tokenizer)
        .with_adapter_set(lease_b.adapter_set.clone());
    assert!(kv_a.validate_reuse(&kv_b).is_err());
    assert!(kv_a.validate_reuse(&kv_a.clone()).is_ok());

    let prefix_tokens = [0_u32, 1, 2, 3];
    let fingerprint = |adapter: Option<AdapterSetId>| {
        PrefixCacheFingerprint::from_compatibility(
            &prefix_tokens,
            &prefix_compatibility(adapter),
            "toy-scope",
        )
        .unwrap()
    };
    let fp_a = fingerprint(Some(lease_a.adapter_set.clone()));
    let fp_b = fingerprint(Some(lease_b.adapter_set.clone()));
    let fp_base = fingerprint(None);
    assert_ne!(fp_a, fp_b);
    assert_ne!(fp_a, fp_base);
    assert_ne!(fp_b, fp_base);

    // A third session on adapter A shares A's cache scope, not B's.
    let lease_a2 = pool.attach(&adapter_a, 1_000, &session("s3")).unwrap();
    assert_eq!(lease_a2.adapter_set, lease_a.adapter_set);
    assert_eq!(fingerprint(Some(lease_a2.adapter_set.clone())), fp_a);
    assert_eq!(pool.leases_on(&adapter_a.id), 2);

    for lease in [lease_a.id, lease_b.id, lease_a2.id] {
        pool.release(lease).unwrap();
    }
    assert_eq!(pool.active_lease_count(), 0);
}
