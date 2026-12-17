//! Process-wide id generators for Runtime-issued identifiers.

use super::*;

static NEXT_EXECUTION_CONTEXT_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);
static NEXT_AFFINITY_GROUP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static NEXT_SCHEDULED_OPERATION_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);
static NEXT_INFERENCE_SESSION_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

pub(crate) fn next_execution_context_id() -> ExecutionContextId {
    ExecutionContextId::new(
        NEXT_EXECUTION_CONTEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    )
}
pub(crate) fn next_affinity_group_id() -> AffinityGroupId {
    AffinityGroupId::new(NEXT_AFFINITY_GROUP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}
pub(crate) fn next_scheduled_operation_id() -> ScheduledOperationId {
    ScheduledOperationId::new(
        NEXT_SCHEDULED_OPERATION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    )
}
pub(crate) fn next_inference_session_id() -> InferenceSessionId {
    InferenceSessionId::new(format!(
        "session-{}",
        NEXT_INFERENCE_SESSION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
    .expect("generated session id is valid")
}
