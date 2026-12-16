//! Unit tests for batch-class replay selection in the continuous batching
//! manager (E04 wiring). Kept in their own file for coverage classification.

use super::*;
use crate::batch_class_replay::{
    BatchClass, LeaseSnapshot, LeaseState, ReplayDecision, ReplayPolicy, UncapturedReason,
};

fn valid_leases() -> LeaseSnapshot {
    LeaseSnapshot {
        kv: LeaseState::Valid { generation: 1 },
        weights: LeaseState::Valid { generation: 1 },
    }
}

fn decode_step(batch: BatchId, slots: usize) -> BatchExecutionStep {
    BatchExecutionStep {
        batch,
        phase: BatchPhase::Decode,
        slots: (0..slots)
            .map(|index| BatchSlotId::new(format!("slot-{index}")).unwrap())
            .collect(),
        total_sequence_tokens: 0,
        avoided_prefill_tokens: 0,
        provider: None,
        device: None,
    }
}

#[test]
fn replay_selection_is_absent_by_default() {
    let mut manager = ContinuousBatchingManager::new();
    let batch = manager.create_batch(BatchingPolicy::default());
    let step = decode_step(batch, 2);

    assert!(manager.batch_class_replay().is_none());
    assert_eq!(
        manager.select_decode_replay(&step, &[1, 1], valid_leases()),
        None
    );
}

#[test]
fn enabled_replay_binds_fitting_class_and_falls_back_uncaptured() {
    let mut manager = ContinuousBatchingManager::new();
    manager.enable_batch_class_replay(ReplayPolicy::new(1 << 20, 500).unwrap());
    let registry = manager.batch_class_replay_mut().unwrap();
    registry
        .admit(BatchClass::new("decode-2x4", 2, 4, 4096).unwrap())
        .unwrap();
    registry.bind("decode-2x4", valid_leases()).unwrap();

    let batch = manager.create_batch(BatchingPolicy::default());
    let step = decode_step(batch.clone(), 2);
    let decision = manager
        .select_decode_replay(&step, &[3, 4], valid_leases())
        .unwrap();
    assert!(matches!(
        decision,
        ReplayDecision::Replay { ref class_id, .. } if class_id == "decode-2x4"
    ));

    // Slot count and row shapes must agree; otherwise run uncaptured.
    assert_eq!(
        manager.select_decode_replay(&step, &[3], valid_leases()),
        Some(ReplayDecision::Uncaptured {
            reason: UncapturedReason::NoFittingClass
        })
    );

    // Prefill never binds a decode class.
    let mut prefill = decode_step(batch, 2);
    prefill.phase = BatchPhase::Prefill;
    assert_eq!(
        manager.select_decode_replay(&prefill, &[3, 4], valid_leases()),
        Some(ReplayDecision::Uncaptured {
            reason: UncapturedReason::NoFittingClass
        })
    );

    // A lost lease invalidates the bound class and never reuses it.
    let lost = LeaseSnapshot {
        kv: LeaseState::Lost,
        weights: LeaseState::Valid { generation: 1 },
    };
    assert!(matches!(
        manager.select_decode_replay(&step, &[3, 4], lost),
        Some(ReplayDecision::Uncaptured { .. })
    ));
    assert!(matches!(
        manager.select_decode_replay(&step, &[3, 4], valid_leases()),
        Some(ReplayDecision::Uncaptured { .. })
    ));
}
