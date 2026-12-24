//! Independent actual-allocation evidence for the Reference CPU's compact KV
//! stores (`quantize-kv-history` task 1.5, opened from the 2026-12-22 audit,
//! finding #442).
//!
//! Before task 1.5 the Reference CPU's `write_zeroed_kv_store_with_exact_head`
//! persisted a full f32 `HostTensor` mirror plus precision metadata while its
//! `kv_store_stored_bytes` report counted only the compact layout formula, so
//! the report was not the Provider's actual allocation. Every precision but
//! `f32` is now physically persisted as its compact codec bytes (the
//! `CompactStore` of `reference_cpu.rs`) and dequantized on read through the
//! reference codecs.
//!
//! These tests check, using real persisted buffer lengths rather than the
//! Runtime layout formula:
//!
//! 1. **Admitted == Provider report == measured actual** for every
//!    precision, with exact-head and multi-row cases: the Memory
//!    Manager ledger admission, the `kv_store_stored_bytes` report asked
//!    through the same `Arc<dyn ProviderExecutionApi>` a dispatch would admit
//!    with, and [`ReferenceCpuExecutor::actual_allocation_bytes`] -- a
//!    `#[cfg(test)]` accessor measuring the real persisted buffers -- all
//!    agree, at the executor level and through a real bucketed prefill.
//! 2. **Read-back and attention numerics are unchanged**: stores written
//!    through real `kv-write` kernel dispatches read back bit-identically to
//!    an independent oracle that recomputes the pre-task-1.5 f32-mirror
//!    algorithm from the public reference codecs (`TurboQuantStoreState` +
//!    `kv_write`), and attention over the stores matches attention over the
//!    oracle's f32 tensors bit for bit.
//! 3. **Copy/release behavior is preserved**, including that releasing a
//!    compact store reports it as actually removed (review F1).
//! 4. **The compact `kv-write` fast path is in-place only**: a write whose
//!    first output is a distinct resource id falls through to the mirror
//!    path, leaving the compact input bit-identical to its pre-write zeros
//!    and storing the computed full tensor under the distinct output.
//! 5. **A write at row 0 starts a new history** in a TurboQuant store: nothing
//!    of the previous one is read back.
//!
//! Honest scope of the measurement leg: `actual_allocation_bytes` reads real
//! persisted buffers, so the allocation conformance test fails against the
//! pre-task-1.5 behavior (an f32 mirror measured next to a compact report) --
//! that mutation failure is the evidence that the test detects f32-mirror or
//! residue divergence from the report, not that it validates the layout
//! formula. A compact store's byte vector is sized with the same
//! `kv_row_bytes` arithmetic the default `kv_store_stored_bytes` report
//! uses, so admitted == report == measured does NOT independently validate
//! that formula; the formula-versus-codec-bytes leg is covered separately by
//! the provider-api tests `stored_bytes_are_the_bytes_the_codec_writes` and
//! `stored_sizes_are_the_bytes_the_codec_packs`.

use super::tests::*;
use super::*;
use crate::memory::{
    MemoryAllocationClass, MemoryAllocationId, MemoryAllocationOwner, MemoryManager,
};
use crate::provider::{TensorValue, TensorValueAdmissionError};
use crate::reference_cpu::{
    REFERENCE_CPU_PROVIDER_NAME, ReferenceCpuExecutor, ReferenceCpuProvider,
    reference_cpu_kernel_advertisements,
};
use crate::scheduler::{
    ProviderCancellationOutcome, ProviderExecutionError, ProviderExecutionHandle,
    ProviderExecutionRequest, ProviderExecutionResult, ProviderExecutionStatus,
};
use crate::tests::reference_cpu_resource;
use magnetar_provider_api::TurboQuantStoreState;
use std::collections::BTreeMap;
use std::sync::Arc;

fn provider() -> ProviderBinding {
    ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME)
}

/// The store geometry every executor-level test here uses: two 64-wide heads
/// per row -- a multiple of 32 for the block precisions and a power of two of
/// at least 8 for TurboQuant, so every precision supports it.
const HEAD: u64 = 64;
const HEADS: u64 = 2;
const WIDTH: u64 = HEAD * HEADS;
const CAPACITY: u64 = 8;

/// The precisions persisted as compact codec bytes.
const COMPACT_PRECISIONS: [KvStorePrecision; 6] = [
    KvStorePrecision::Bf16,
    KvStorePrecision::Q8_0,
    KvStorePrecision::Q4_0,
    KvStorePrecision::Q2_0,
    KvStorePrecision::Tq4,
    KvStorePrecision::Tq3,
];

const TURBOQUANT_PRECISIONS: [KvStorePrecision; 2] = [KvStorePrecision::Tq4, KvStorePrecision::Tq3];

/// Every compact precision without an exact head, with one of 3 rows, and
/// with one longer than the store. (For the block codecs an exact head is a
/// no-op, so these cases prove the report, the layout and the read-back all
/// treat it consistently.)
fn compact_precisions_and_exact_heads() -> Vec<(KvStorePrecision, u64)> {
    COMPACT_PRECISIONS
        .into_iter()
        .flat_map(|precision| [0u64, 3, CAPACITY + 1].map(|exact_rows| (precision, exact_rows)))
        .collect()
}

/// [`compact_precisions_and_exact_heads`] and `f32`.
fn allocation_precisions_and_exact_heads() -> Vec<(KvStorePrecision, u64)> {
    let mut all = compact_precisions_and_exact_heads();
    all.extend([(KvStorePrecision::F32, 0u64), (KvStorePrecision::F32, 3)]);
    all
}

/// Pseudo-random values, deterministic per seed, with an outlier channel
/// every 16 values as keys have.
fn pseudo_random_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|index| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let uniform = |shift: u32| ((state >> shift) & 0xffff) as f32 / 65_535.0 - 0.5;
            let value = uniform(16) + uniform(32) + uniform(48);
            if index % 16 == 3 { value * 12.0 } else { value }
        })
        .collect()
}

/// The Memory Manager admission ledger's size for `id`, as the dispatch
/// records it.
fn admitted_bytes(memory: &MemoryManager, id: &TensorResourceId) -> u64 {
    let allocation = memory
        .tensor_residency(id)
        .and_then(|residency| residency.allocation)
        .unwrap_or_else(|| panic!("{id} is admitted"));
    memory
        .allocations()
        .find(|entry| entry.id == allocation)
        .expect("the allocation is in the ledger")
        .request
        .size_bytes
}

/// Admits `id` at `byte_size` exactly as `graph_execution.rs` admits a
/// compact KV store before creating it.
fn admit_store(memory: &mut MemoryManager, id: &TensorResourceId, byte_size: u64) {
    memory
        .admit_kernel_output_bytes(
            id.clone(),
            byte_size,
            MemoryPlacement::ProviderOwnedOpaque(provider()),
            MemoryAllocationOwner::Session("kv-store-allocation-tests".into()),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .expect("the store admission succeeds");
}

/// The `kv-write` advertisement and its Operator spec.
fn kv_write_advertisement() -> (KernelAdvertisement, OperatorSpec) {
    let advertisement = reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.name == "kv-write")
        .expect("Reference CPU advertises kv-write");
    let operator = initial_operator_catalog()
        .get(&advertisement.implemented_operator)
        .expect("kv-write is in the catalog")
        .clone();
    (advertisement, operator)
}

/// Dispatches one real `kv-write` kernel invocation writing `rows` into the
/// store at `row_offset`, through the same submission path a Runtime dispatch
/// uses, and returns the completion result. The store must already exist and
/// be pre-admitted. `rows`' shape is taken as given, so width-mismatched
/// writes can be expressed. The invocation's first output is the input store
/// itself (an in-place write).
fn dispatch_kv_write(
    executor: &ReferenceCpuExecutor,
    memory: &mut MemoryManager,
    store_id: &TensorResourceId,
    rows_id: &str,
    rows: &HostTensor,
    row_offset: u64,
) -> KernelResult {
    dispatch_kv_write_to(
        executor,
        memory,
        store_id,
        store_id.as_str(),
        rows_id,
        rows,
        row_offset,
    )
}

/// `dispatch_kv_write` whose first output is `output_id` rather than the
/// input store, expressing a non-in-place `kv-write`: the computed full
/// tensor must be stored under the distinct output and the input store left
/// unchanged.
fn dispatch_kv_write_to(
    executor: &ReferenceCpuExecutor,
    memory: &mut MemoryManager,
    store_id: &TensorResourceId,
    output_id: &str,
    rows_id: &str,
    rows: &HostTensor,
    row_offset: u64,
) -> KernelResult {
    let (advertisement, operator) = kv_write_advertisement();
    let (_, store_resource) = reference_cpu_resource(store_id.as_str(), [CAPACITY, WIDTH]);
    let (rows_resource_id, rows_resource) = reference_cpu_resource(rows_id, rows.shape.clone());
    let (_, output_resource) = reference_cpu_resource(output_id, [CAPACITY, WIDTH]);
    executor.write_tensor(rows_resource_id, rows.clone());
    let invocation = KernelInvocation::new(
        KernelInvocationId::new(format!("kv-write-{rows_id}-{output_id}-{row_offset}")),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        provider(),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(store_resource.clone())
    .with_input(rows_resource)
    .with_output(output_resource)
    .with_attributes(BTreeMap::from([(
        "row_offset".to_string(),
        OperatorAttributeValue::Integer(row_offset as i64),
    )]));
    let handle = executor.submit_kernel_invocation(&advertisement, &operator, &invocation, memory);
    executor
        .complete_kernel_invocation(&handle)
        .expect("a submitted invocation completes")
}

/// Dispatches a `kv-write` of whole `WIDTH`-wide rows and asserts it
/// succeeded.
fn dispatch_kv_write_ok(
    executor: &ReferenceCpuExecutor,
    memory: &mut MemoryManager,
    store_id: &TensorResourceId,
    rows_id: &str,
    rows: &[f32],
    row_offset: u64,
) {
    let count = rows.len() as u64 / WIDTH;
    let rows = HostTensor::new([count, WIDTH], rows.to_vec()).unwrap();
    let result = dispatch_kv_write(executor, memory, store_id, rows_id, &rows, row_offset);
    assert_eq!(
        result.status,
        KernelResultStatus::Succeeded,
        "kv-write at {row_offset} succeeds: {:?}",
        result.error
    );
}

/// The pre-task-1.5 f32-mirror algorithm, recomputed here from the public
/// reference codecs as an independent oracle: a zeroed f32 mirror plus a
/// `TurboQuantStoreState`, each write round-tripped through `state.write` and
/// spliced in with `kv_write`'s own splice. Bit-identical read-back against
/// this oracle is the numerics-preservation evidence.
struct MirrorOracle {
    mirror: Vec<f32>,
    state: TurboQuantStoreState,
}

impl MirrorOracle {
    fn new(precision: KvStorePrecision, exact_rows: u64) -> Self {
        Self {
            mirror: vec![0.0; (CAPACITY * WIDTH) as usize],
            state: TurboQuantStoreState::new(precision, HEAD, WIDTH).with_exact_rows(exact_rows),
        }
    }

    fn write(&mut self, rows: &[f32], row_offset: u64) {
        let stored = self
            .state
            .write(rows, row_offset)
            .expect("whole rows into the oracle");
        let start = (row_offset * WIDTH) as usize;
        self.mirror[start..start + stored.len()].copy_from_slice(&stored);
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Creates a store of `precision` through the trait object a dispatch uses,
/// pre-admitted at the Provider's own report, and returns the executor, the
/// trait object, the store id and the Memory Manager.
fn create_admitted_store(
    precision: KvStorePrecision,
    exact_rows: u64,
    name: &str,
) -> (
    Arc<ReferenceCpuExecutor>,
    Arc<dyn ProviderExecutionApi>,
    TensorResourceId,
    MemoryManager,
) {
    let executor = Arc::new(ReferenceCpuExecutor::new());
    let api: Arc<dyn ProviderExecutionApi> = executor.clone();
    let id = TensorResourceId::new(name);
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let reported = api
        .kv_store_stored_bytes(precision, CAPACITY, WIDTH, HEAD, exact_rows)
        .unwrap_or_else(|| panic!("{precision:?} stores {HEAD}-wide heads"));
    admit_store(&mut memory, &id, reported);
    let created = api
        .write_zeroed_kv_store_with_exact_head(&id, &[CAPACITY, WIDTH], precision, HEAD, exact_rows)
        .expect("the store creation answers");
    assert!(created, "{precision:?} store created");
    (executor, api, id, memory)
}

/// Task 1.5's core conformance test, at the executor + Memory
/// Manager level the dispatch uses: for every precision, with and without an
/// exact head, the Memory Manager admission, the
/// Provider's `kv_store_stored_bytes` report (asked through the same trait
/// object a dispatch admits with) and the measured actual allocation -- real
/// persisted buffer lengths, not the layout formula -- all agree, before and
/// after real multi-row `kv-write` dispatches.
///
/// Against the pre-task-1.5 behavior this fails for every compact precision: the measured allocation was the f32 mirror while the report
/// counted the compact formula (mutation-checked; see the task-1.5 evidence
/// in `openspec/changes/quantize-kv-history/tasks.md`).
#[test]
fn admitted_report_and_measured_actual_agree_for_every_precision() {
    for (precision, exact_rows) in allocation_precisions_and_exact_heads() {
        let name = format!("alloc-{}-{exact_rows}", precision.as_str());
        let (executor, api, id, mut memory) = create_admitted_store(precision, exact_rows, &name);
        let reported = api
            .kv_store_stored_bytes(precision, CAPACITY, WIDTH, HEAD, exact_rows)
            .expect("the report exists");
        let admitted = admitted_bytes(&memory, &id);
        let measured = executor
            .actual_allocation_bytes(&id)
            .expect("the executor holds the store");
        assert_eq!(
            admitted, reported,
            "{precision:?} exact_rows={exact_rows}: admitted == the Provider report"
        );
        assert_eq!(
            measured, reported,
            "{precision:?} exact_rows={exact_rows}: the measured actual allocation == the Provider report (task 1.5)"
        );
        // The savings are real: a compact store occupies strictly less than
        // its logical f32 descriptor, unless an exact head keeps every row,
        // and f32 exactly its descriptor.
        let f32_size = CAPACITY * WIDTH * 4;
        if precision == KvStorePrecision::F32 {
            assert_eq!(measured, f32_size, "f32 occupies its descriptor");
        } else if !precision.is_turboquant() || exact_rows < CAPACITY {
            assert!(
                measured < f32_size,
                "{precision:?}: {measured} compact bytes below the {f32_size} f32 descriptor"
            );
        }
        // Real multi-row kv-write dispatches change no byte count: the layout
        // is fixed at creation, and the admission still matches.
        let rows = pseudo_random_values(3 * WIDTH as usize, 7);
        dispatch_kv_write_ok(
            &executor,
            &mut memory,
            &id,
            &format!("{name}-rows-a"),
            &rows,
            0,
        );
        let rows = pseudo_random_values(2 * WIDTH as usize, 11);
        dispatch_kv_write_ok(
            &executor,
            &mut memory,
            &id,
            &format!("{name}-rows-b"),
            &rows,
            3,
        );
        assert_eq!(
            executor.actual_allocation_bytes(&id),
            Some(reported),
            "{precision:?} exact_rows={exact_rows}: writes do not grow the allocation"
        );
        assert_eq!(
            admitted_bytes(&memory, &id),
            reported,
            "{precision:?} exact_rows={exact_rows}: the admission still matches after writes"
        );
    }
}

/// Read-back numerics are unchanged: a store written through real `kv-write`
/// dispatches reads back bit-identically to the independent f32-mirror
/// oracle, for every compact precision, with and without an exact head,
/// including rows never written (which read back as the zeroed store created
/// them, `+0.0` bit for bit) and multi-row writes that straddle the exact
/// head's end.
#[test]
fn store_read_back_matches_the_round_trip_oracle_bit_for_bit() {
    for (precision, exact_rows) in compact_precisions_and_exact_heads() {
        let name = format!("readback-{}-{exact_rows}", precision.as_str());
        let (executor, _api, id, mut memory) = create_admitted_store(precision, exact_rows, &name);
        let mut oracle = MirrorOracle::new(precision, exact_rows);
        // Three writes: a first write at row 0 (which starts the history and,
        // for TurboQuant, sets the offsets), a second write, and a write that
        // straddles the exact head's end when there is one. Row 7 is never
        // written.
        let writes: [(u64, u64); 3] = [(0, 5), (5, 2), (3, 1)];
        for (index, (row_offset, count)) in writes.iter().enumerate() {
            let rows = pseudo_random_values(*count as usize * WIDTH as usize, 100 + index as u64);
            oracle.write(&rows, *row_offset);
            dispatch_kv_write_ok(
                &executor,
                &mut memory,
                &id,
                &format!("{name}-rows-{index}"),
                &rows,
                *row_offset,
            );
        }
        let read_back = executor
            .read_tensor(&id)
            .unwrap_or_else(|| panic!("{precision:?} store reads back"));
        assert_eq!(read_back.shape, vec![CAPACITY, WIDTH]);
        assert_eq!(
            bits(&read_back.data),
            bits(&oracle.mirror),
            "{precision:?} exact_rows={exact_rows}: read-back is bit-identical to the f32-mirror oracle"
        );
    }
}

/// Invalid writes are rejected without mutating the store (review F2:
/// validate before any mutation): a width-mismatched write and an
/// out-of-bounds write both fail, and the store reads back exactly as before.
#[test]
fn compact_store_rejects_invalid_writes_without_mutating() {
    for precision in COMPACT_PRECISIONS {
        let name = format!("invalid-{}", precision.as_str());
        let (executor, _api, id, mut memory) = create_admitted_store(precision, 0, &name);
        let rows = pseudo_random_values(2 * WIDTH as usize, 131);
        dispatch_kv_write_ok(&executor, &mut memory, &id, &format!("{name}-ok"), &rows, 0);
        let before = executor.read_tensor(&id).expect("reads back");

        // Width-mismatched rows whose data length is still a whole number of
        // store rows: the whole-rows check passes, the width check fails.
        let bad_width = HostTensor::new(
            [2, WIDTH / 2],
            pseudo_random_values(2 * (WIDTH / 2) as usize, 137),
        )
        .unwrap();
        let result = dispatch_kv_write(
            &executor,
            &mut memory,
            &id,
            &format!("{name}-bad-width"),
            &bad_width,
            2,
        );
        assert_eq!(
            result.status,
            KernelResultStatus::Failed,
            "{precision:?}: a width-mismatched write fails"
        );

        // Out-of-bounds write.
        let rows = HostTensor::new([1, WIDTH], pseudo_random_values(WIDTH as usize, 139)).unwrap();
        let result = dispatch_kv_write(
            &executor,
            &mut memory,
            &id,
            &format!("{name}-oob"),
            &rows,
            CAPACITY,
        );
        assert_eq!(
            result.status,
            KernelResultStatus::Failed,
            "{precision:?}: an out-of-bounds write fails"
        );

        let after = executor.read_tensor(&id).expect("reads back");
        assert_eq!(
            bits(&after.data),
            bits(&before.data),
            "{precision:?}: failed writes leave the store untouched"
        );
    }
}

/// A `kv-write` whose first output is a DISTINCT resource id must not take
/// the compact fast path (the fast path is in-place only): the write falls
/// through to the mirror path, which leaves the compact input bit-identical
/// to its pre-write zeros and stores the computed full tensor under the
/// distinct output, matching the independent f32-mirror oracle. Against the
/// unguarded early-return behavior this fails non-vacuously: the early return
/// never stores the output (it reads back absent) and mutates the compact
/// input in place.
///
/// Limit of the oracle (review finding #479.5): `MirrorOracle` is built on
/// `TurboQuantStoreState::write`, which shares the codec under test. A codec
/// bug is therefore caught only by the codec tests (the round-trip and
/// `stored_bytes_are_the_bytes_the_codec_writes` tests), not by this test:
/// this test pins the routing and the stored values, not the codec itself.
#[test]
fn kv_write_with_a_distinct_output_id_leaves_the_compact_input_unchanged() {
    for precision in COMPACT_PRECISIONS {
        let name = format!("distinct-output-{}", precision.as_str());
        let (executor, _api, id, mut memory) = create_admitted_store(precision, 0, &name);
        let output_id = TensorResourceId::new(format!("{name}-out"));
        let rows = pseudo_random_values(3 * WIDTH as usize, 211);
        let mut oracle = MirrorOracle::new(precision, 0);
        oracle.write(&rows, 2);
        let rows_tensor = HostTensor::new([3, WIDTH], rows).unwrap();
        let result = dispatch_kv_write_to(
            &executor,
            &mut memory,
            &id,
            output_id.as_str(),
            &format!("{name}-rows"),
            &rows_tensor,
            2,
        );
        assert_eq!(
            result.status,
            KernelResultStatus::Succeeded,
            "{precision:?}: a distinct-output kv-write succeeds: {:?}",
            result.error
        );
        // The distinct output holds the computed full tensor, bit-identical
        // to the independent oracle.
        let output = executor
            .read_tensor(&output_id)
            .unwrap_or_else(|| panic!("{precision:?}: the distinct output is stored"));
        assert_eq!(output.shape, vec![CAPACITY, WIDTH]);
        assert_eq!(
            bits(&output.data),
            bits(&oracle.mirror),
            "{precision:?}: the distinct output matches the f32-mirror oracle"
        );
        // The compact input is untouched: still its pre-write zeros, bit for
        // bit, and still compact (not replaced by an f32 mirror).
        let input = executor
            .read_tensor(&id)
            .unwrap_or_else(|| panic!("{precision:?}: the compact input reads back"));
        assert_eq!(
            bits(&input.data),
            bits(&vec![0.0f32; (CAPACITY * WIDTH) as usize]),
            "{precision:?}: the compact input remains bit-identical to its pre-write zeros"
        );
        assert_eq!(
            executor.kv_store_precision(&id),
            Some((precision, HEAD)),
            "{precision:?}: the compact input keeps its compact status"
        );

        // A head-aligned but not store-width-aligned malformed write keeps
        // the old mirror path's KernelAttributeUnsupported error, not the
        // later kv_write ShapeUnsupported error, and mutates nothing.
        let bad_output_id = TensorResourceId::new(format!("{name}-bad-out"));
        let malformed =
            HostTensor::new([1, HEAD], pseudo_random_values(HEAD as usize, 223)).unwrap();
        let result = dispatch_kv_write_to(
            &executor,
            &mut memory,
            &id,
            bad_output_id.as_str(),
            &format!("{name}-malformed"),
            &malformed,
            0,
        );
        assert_eq!(result.status, KernelResultStatus::Failed);
        assert!(
            matches!(
                result.error,
                Some(KernelError::KernelAttributeUnsupported { .. })
            ),
            "{precision:?}: malformed distinct-output write keeps the old error: {:?}",
            result.error
        );
        assert!(result.output_readiness.is_empty());
        assert!(result.updated_resources.is_empty());
        assert!(executor.read_tensor(&bad_output_id).is_none());
        let input = executor.read_tensor(&id).expect("compact input reads back");
        assert_eq!(
            bits(&input.data),
            bits(&vec![0.0f32; (CAPACITY * WIDTH) as usize]),
            "{precision:?}: malformed distinct-output write leaves the input unchanged"
        );
    }
}

/// Attention over the stores is bit-identical to attention over the oracle's
/// f32 tensors: external attention numerics are unchanged.
#[test]
fn attention_over_stores_matches_the_f32_oracle_bit_for_bit() {
    for precision in COMPACT_PRECISIONS {
        let name = format!("attention-{}", precision.as_str());
        let executor = Arc::new(ReferenceCpuExecutor::new());
        let api: Arc<dyn ProviderExecutionApi> = executor.clone();
        let mut memory = MemoryManager::new(MemoryManagerConfig::default());
        let mut oracles = Vec::new();
        let mut store_ids = Vec::new();
        for (role, seed) in [("k", 31u64), ("v", 41u64)] {
            let id = TensorResourceId::new(format!("{name}-{role}"));
            let reported = api
                .kv_store_stored_bytes(precision, CAPACITY, WIDTH, HEAD, 0)
                .expect("the report exists");
            admit_store(&mut memory, &id, reported);
            let created = api
                .write_zeroed_kv_store_with_exact_head(&id, &[CAPACITY, WIDTH], precision, HEAD, 0)
                .expect("the store creation answers");
            assert!(created, "{precision:?} {role} store created");
            let mut oracle = MirrorOracle::new(precision, 0);
            for (index, (row_offset, count)) in [(0u64, 5u64), (5, 2)].iter().enumerate() {
                let rows =
                    pseudo_random_values(*count as usize * WIDTH as usize, seed + index as u64);
                oracle.write(&rows, *row_offset);
                dispatch_kv_write_ok(
                    &executor,
                    &mut memory,
                    &id,
                    &format!("{name}-{role}-rows-{index}"),
                    &rows,
                    *row_offset,
                );
            }
            oracles.push(oracle);
            store_ids.push(id);
        }
        // The query: two rows, two heads of HEAD values.
        let q_values = pseudo_random_values(2 * WIDTH as usize, 53);
        let (q_resource_id, q_resource) = reference_cpu_resource(&format!("{name}-q"), [2, WIDTH]);
        executor.write_tensor(
            q_resource_id,
            HostTensor::new([2, WIDTH], q_values.clone()).unwrap(),
        );
        let (_, k_resource) = reference_cpu_resource(store_ids[0].as_str(), [CAPACITY, WIDTH]);
        let (_, v_resource) = reference_cpu_resource(store_ids[1].as_str(), [CAPACITY, WIDTH]);
        let (out_id, out_resource) = reference_cpu_resource(&format!("{name}-out"), [2, WIDTH]);
        let advertisement = reference_cpu_kernel_advertisements()
            .into_iter()
            .find(|advertisement| advertisement.id.name == "attention")
            .expect("Reference CPU advertises attention");
        let operator = initial_operator_catalog()
            .get(&advertisement.implemented_operator)
            .expect("attention is in the catalog")
            .clone();
        let key_count = 7u64;
        // Attention advertises a required Host workspace: request it through
        // the Memory Manager and attach it, as the Runtime does.
        let workspace = executor
            .allocate_workspace(&mut memory, 4096)
            .expect("the workspace allocates");
        let invocation = KernelInvocation::new(
            KernelInvocationId::new(format!("{name}-attention")),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            provider(),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .with_input(q_resource)
        .with_input(k_resource)
        .with_input(v_resource)
        .with_output(out_resource)
        .with_workspace(workspace)
        .with_attributes(BTreeMap::from([
            (
                "head_count".to_string(),
                OperatorAttributeValue::Integer(HEADS as i64),
            ),
            (
                "head_dimension".to_string(),
                OperatorAttributeValue::Integer(HEAD as i64),
            ),
            ("causal".to_string(), OperatorAttributeValue::Boolean(true)),
            (
                "key_count".to_string(),
                OperatorAttributeValue::Integer(key_count as i64),
            ),
        ]));
        let handle =
            executor.submit_kernel_invocation(&advertisement, &operator, &invocation, &mut memory);
        let result = executor
            .complete_kernel_invocation(&handle)
            .expect("the attention invocation completes");
        assert_eq!(
            result.status,
            KernelResultStatus::Succeeded,
            "{precision:?} attention succeeds: {:?}",
            result.error
        );
        let actual = executor.read_tensor(&out_id).expect("attention output");
        // The oracle: the same attention over the oracle's f32 K and V,
        // restricted to the same key_count rows.
        let q = HostTensor::new([2, WIDTH], q_values).unwrap();
        let k = HostTensor::new([CAPACITY, WIDTH], oracles[0].mirror.clone()).unwrap();
        let v = HostTensor::new([CAPACITY, WIDTH], oracles[1].mirror.clone()).unwrap();
        let expected = crate::reference_cpu::attention(
            &q,
            &crate::reference_cpu::leading_rows(&k, key_count).unwrap(),
            &crate::reference_cpu::leading_rows(&v, key_count).unwrap(),
            HEADS,
            HEAD,
            Some(HEADS),
            None,
            true,
        )
        .expect("oracle attention");
        assert_eq!(
            bits(&actual.data),
            bits(&expected.data),
            "{precision:?}: attention over the stores is bit-identical to attention over the f32 oracle"
        );
    }
}

/// Copy and release behavior is preserved: a copy keeps the compact bytes
/// (same measured size, admitted at that real compact size, bit-identical
/// read-back, precision metadata kept) and a release reports the store as
/// actually removed (review F1).
#[test]
fn store_copy_and_release_preserve_behavior() {
    for (precision, exact_rows) in compact_precisions_and_exact_heads() {
        let name = format!("copy-{}-{exact_rows}", precision.as_str());
        let (executor, _api, id, mut memory) = create_admitted_store(precision, exact_rows, &name);
        let mut oracle = MirrorOracle::new(precision, exact_rows);
        let rows = pseudo_random_values(4 * WIDTH as usize, 23);
        oracle.write(&rows, 0);
        dispatch_kv_write_ok(
            &executor,
            &mut memory,
            &id,
            &format!("{name}-rows"),
            &rows,
            0,
        );
        let rows = pseudo_random_values(2 * WIDTH as usize, 29);
        oracle.write(&rows, 4);
        dispatch_kv_write_ok(
            &executor,
            &mut memory,
            &id,
            &format!("{name}-rows-2"),
            &rows,
            4,
        );

        let measured = executor.actual_allocation_bytes(&id).expect("measured");
        assert_eq!(
            executor.kv_store_precision(&id),
            Some((precision, HEAD)),
            "{precision:?}: precision metadata"
        );

        let copy_id = TensorResourceId::new(format!("{name}-copy"));
        let allocation = executor
            .copy_tensor_admitted(
                &mut memory,
                &id,
                copy_id.clone(),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("kv-store-allocation-tests".into()),
            )
            .expect("the copy is admitted");
        assert_eq!(
            executor.kv_store_precision(&copy_id),
            Some((precision, HEAD)),
            "{precision:?}: the copy keeps its precision metadata"
        );
        let original = executor.read_tensor(&id).expect("original reads back");
        let copied = executor.read_tensor(&copy_id).expect("copy reads back");
        assert_eq!(
            bits(&copied.data),
            bits(&original.data),
            "{precision:?} exact_rows={exact_rows}: the copy reads back bit-identically"
        );
        assert_eq!(
            bits(&copied.data),
            bits(&oracle.mirror),
            "{precision:?} exact_rows={exact_rows}: the copy matches the oracle"
        );
        assert_eq!(
            executor.actual_allocation_bytes(&copy_id),
            Some(measured),
            "{precision:?} exact_rows={exact_rows}: the copy occupies the same compact bytes"
        );
        assert_eq!(
            memory
                .allocations()
                .find(|entry| entry.id == allocation)
                .expect("the copy's allocation is in the ledger")
                .request
                .size_bytes,
            measured,
            "{precision:?} exact_rows={exact_rows}: the copy is admitted at its real compact size"
        );

        // A release frees the store completely and reports it removed (F1).
        assert!(
            executor.release_tensor(&copy_id),
            "{precision:?}: releasing a held store returns true"
        );
        assert_eq!(executor.actual_allocation_bytes(&copy_id), None);
        assert_eq!(executor.kv_store_precision(&copy_id), None);
        assert!(executor.read_tensor(&copy_id).is_none());
        assert!(
            !executor.release_tensor(&copy_id),
            "{precision:?}: releasing an absent store returns false"
        );
    }
}

/// The report counts everything a TurboQuant store holds, spelled out here
/// rather than taken from the layout formula: for each head of each row its
/// packed indices and its norm, one offset a column, and the exact rows.
#[test]
fn a_turboquant_store_is_reported_with_its_offsets_and_its_exact_rows() {
    let api = ReferenceCpuExecutor::new();
    let report = |precision, exact_rows| {
        ProviderExecutionApi::kv_store_stored_bytes(
            &api, precision, CAPACITY, WIDTH, HEAD, exact_rows,
        )
    };
    // 8 rows of two 64-wide heads: 32 or 24 bytes of indices, 4 of norm.
    let offsets = 128 * 4;
    assert_eq!(
        report(KvStorePrecision::Tq4, 0),
        Some(16 * (32 + 4) + offsets)
    );
    assert_eq!(
        report(KvStorePrecision::Tq3, 0),
        Some(16 * (24 + 4) + offsets)
    );
    assert_eq!(
        report(KvStorePrecision::Tq4, 3),
        Some(16 * (32 + 4) + offsets + 3 * 128 * 4)
    );
    // Heads TurboQuant cannot hold have no size.
    assert_eq!(
        ProviderExecutionApi::kv_store_stored_bytes(&api, KvStorePrecision::Tq4, 8, 96, 48, 0),
        None
    );
}

/// A write at row 0 starts a new history in a TurboQuant store: it reads back
/// as a store that never held another one, and the rows past the write as
/// zeros. Their codes were made with offsets that are gone, so reading them
/// with the new ones would give values nobody wrote. A write past row 0
/// keeps the history it continues.
#[test]
fn a_write_at_row_0_leaves_nothing_of_the_previous_history() {
    for precision in TURBOQUANT_PRECISIONS {
        for exact_rows in [0u64, 3] {
            let name = format!("restart-{}-{exact_rows}", precision.as_str());
            let (executor, _api, id, mut memory) =
                create_admitted_store(precision, exact_rows, &name);
            let mut write = |executor: &Arc<ReferenceCpuExecutor>, label: &str, rows, seed, at| {
                let rows = pseudo_random_values(rows * WIDTH as usize, seed);
                dispatch_kv_write_ok(
                    executor,
                    &mut memory,
                    &id,
                    &format!("{name}-{label}"),
                    &rows,
                    at,
                );
                rows
            };
            write(&executor, "first", CAPACITY as usize, 601, 0);
            let read = |executor: &ReferenceCpuExecutor| {
                bits(&executor.read_tensor(&id).expect("reads back").data)
            };

            let mut fresh = MirrorOracle::new(precision, exact_rows);
            let second = write(&executor, "second", 2, 607, 0);
            fresh.write(&second, 0);
            assert_eq!(
                read(&executor),
                bits(&fresh.mirror),
                "{precision:?} exact_rows={exact_rows}: a second history reads as a first one"
            );

            let next = write(&executor, "next", 3, 613, 2);
            fresh.write(&next, 2);
            assert_eq!(
                read(&executor),
                bits(&fresh.mirror),
                "{precision:?} exact_rows={exact_rows}: a later write continues it"
            );
        }
    }
}

/// The runtime-level chain, through `graph_execution`'s own admission: a
/// bucketed prefill admits every pooled store at the Provider's report, and
/// the measured actual allocation equals both, for `f32` and `bf16`; the bytes
/// the pool counts against its budget are the sum of them. The
/// canonical fixture's heads are 2 wide, so `bf16` (any width) is the compact
/// precision it supports; the block and TurboQuant precisions are covered at
/// the executor level above (and the block codecs also by the wasmtime-gated
/// production tests in CI).
#[test]
fn a_prefill_admits_each_store_at_its_report_and_measured_actual() {
    let fixture = e2e_fixture().expect("fixture builds");
    let reference_provider = Arc::new(ReferenceCpuProvider::new());
    let mut config = crate::RuntimeConfig::default();
    config.memory.max_runtime_bytes = None;
    let mut runtime = Runtime::builder()
        .config(config)
        .register_provider(reference_provider.clone())
        .trust_store(
            ModelTrustStore::default().trust_digest(fixture.manifest.id.digest.value.clone()),
        )
        .build()
        .expect("the runtime builds");
    register_reference_cpu_prepared_kernels(&mut runtime);
    let (instance, _memory) = load_fixture_instance(&fixture, &mut runtime).expect("loads");
    let mut engine = new_kv_lifecycle_engine(&fixture);
    let cache = ComponentGraphCache::default();
    cache.set_prefill_buckets(vec![8, 16]);
    engine.graph_cache = Some(cache);

    let execution_api =
        super::graph_execution::resolve_kernel_execution_provider(&runtime, &provider())
            .expect("the execution provider resolves");
    let model_config = &fixture.config;
    let key_widths = model_config.kv_row_widths();
    let value_widths = model_config.kv_value_row_widths();
    let head_dimensions = model_config.kv_head_dimensions();

    let mut pooled_bytes = 0;
    for (request_id, precisions) in [
        ("alloc-f32", None),
        (
            "alloc-bf16",
            Some(KvPrecisions::uniform(KvStorePrecision::Bf16)),
        ),
    ] {
        let tokenized = tokenize_prompt_input(
            &fixture.tokenizer,
            TokenizationRequest::new(PromptInput::TokenIds(vec![3, 9, 4])),
            None,
        )
        .unwrap();
        let mut parameters = GenerationParameters::greedy();
        if let Some(precisions) = precisions {
            parameters = parameters.with_kv_precisions(precisions);
        }
        let request = prepare_generation(
            &runtime,
            build_generation_request(
                GenerationRequestId::new(request_id).unwrap(),
                None,
                GenerationModelReference::ModelInstance(instance.clone()),
                generation_tokenizer_reference(&fixture),
                tokenized,
                3,
                parameters,
                StopConditions::default(),
                StreamingMode::Disabled,
            ),
        )
        .unwrap();
        let graph_cache = engine.graph_cache.clone().unwrap();
        let length = graph_cache.prefill_graph_length(request.input_token_ids.len() as u64);
        let graphs = match graph_cache.get(length) {
            Some(graphs) => graphs,
            None => {
                let graphs = first_native_component_graphs_for_prompt(&fixture, length).unwrap();
                let graphs = Arc::new(graph_cache.prepare(&runtime, graphs, length));
                graph_cache.insert(length, Arc::clone(&graphs));
                graphs
            }
        };
        let mut plans = graphs
            .prepared_plans(&runtime, &instance, length, &provider())
            .unwrap();
        let step = engine
            .execute_generation_step(&mut runtime, &request, &[], Some(&mut plans.prefill))
            .expect("the prefill runs");
        engine
            .commit_generation_step(&mut runtime, &request, &[], 1, &step)
            .unwrap();
        let spec = engine
            .kv_pool
            .current(request_id)
            .expect("the pool holds the request's set");
        let set = spec.pool_set.expect("a bucketed prefill pools its stores");
        // Non-vacuity: count the stores actually checked below, so a fixture
        // whose widths or head dimensions are all missing (every layer
        // skipped by the `let ... else continue`) cannot make this test
        // pass without checking a single store.
        let mut checked_stores = 0u32;
        for layer in 0..key_widths.len() {
            for (role, width, head) in [
                (
                    "k",
                    key_widths[layer],
                    head_dimensions[layer].map(|heads| heads.0),
                ),
                (
                    "v",
                    value_widths[layer],
                    head_dimensions[layer].map(|heads| heads.1),
                ),
            ] {
                let (Some(width), Some(head)) = (width, head) else {
                    continue;
                };
                let store = super::kv_pool::pooled_kv_store_id(set, layer, role);
                let precision = match role {
                    "k" => spec.precisions.k,
                    _ => spec.precisions.v,
                };
                let admitted = admitted_bytes(runtime.memory(), &store);
                let reported = execution_api
                    .kv_store_stored_bytes(
                        precision,
                        spec.capacity,
                        width,
                        head,
                        spec.precisions.exact_rows,
                    )
                    .expect("the report exists");
                let measured = reference_provider
                    .executor()
                    .actual_allocation_bytes(&store)
                    .unwrap_or_else(|| {
                        panic!("layer {layer} {role}: the executor holds the store")
                    });
                assert_eq!(
                    admitted, reported,
                    "{request_id} layer {layer} {role}: admitted == the Provider report"
                );
                assert_eq!(
                    measured, reported,
                    "{request_id} layer {layer} {role}: the measured actual allocation == the Provider report (task 1.5)"
                );
                checked_stores += 1;
                pooled_bytes += admitted;
            }
        }
        assert_eq!(
            engine.kv_pool.held_bytes(),
            pooled_bytes,
            "{request_id}: the pool counts the bytes its stores are admitted at"
        );
        assert!(
            checked_stores > 0,
            "{request_id}: the prefill checked at least one pooled store (a fixture with no usable width/head must not pass vacuously)"
        );
    }
}

/// The pool's budget for a set of stores is what the Reference CPU allocates
/// for them, for every compact precision, TurboQuant and its exact rows
/// included. The canonical fixture's heads are 2 wide, so no prefill of it
/// holds a TurboQuant store: this creates the stores of a wide-headed
/// configuration, and measures their buffers.
#[test]
fn the_pool_budget_of_a_set_is_what_its_stores_allocate() {
    // Two layers of 128-wide K and V rows with 64-wide heads.
    let config = FirstNativeModelConfig::new(
        first_native_architecture_metadata(64, 2, 2, 2, 64, 128, 32, 512),
        FirstNativeRopeConfig::standard(64),
    );
    let capacity = 40;
    for (k, v) in [
        (KvStorePrecision::Bf16, KvStorePrecision::Q8_0),
        (KvStorePrecision::Q4_0, KvStorePrecision::Q2_0),
        (KvStorePrecision::Tq4, KvStorePrecision::Tq3),
        (KvStorePrecision::Bf16, KvStorePrecision::Tq4),
    ] {
        for exact_rows in [0, 3, capacity + 1] {
            let precisions = KvPrecisions { k, v, exact_rows };
            let executor = ReferenceCpuExecutor::new();
            let budget = super::kv_pool::try_kv_set_bytes_with_provider_report(
                &config,
                capacity,
                precisions,
                Some(&executor),
            )
            .expect("every store of the set has a size");
            let mut allocated = 0;
            for layer in 0..2 {
                for (role, precision) in [("k", k), ("v", v)] {
                    let id = TensorResourceId::new(format!("{layer}-{role}"));
                    let created = executor.write_zeroed_kv_store_with_exact_head(
                        &id,
                        &[capacity, 128],
                        precision,
                        64,
                        exact_rows,
                    );
                    assert!(created, "{precision:?}");
                    allocated += executor
                        .actual_allocation_bytes(&id)
                        .expect("the executor holds the store");
                }
            }
            assert_eq!(budget, allocated, "{k:?}/{v:?}, {exact_rows} exact rows");
        }
    }
}

/// Review finding #479.1: an id held in BOTH `compact_stores` and `storage`
/// is measured as the SUM of its compact codec bytes and its f32 mirror,
/// never as the compact entry alone. No production path builds that state
/// (the invariant is documented on `compact_stores`), so the test builds it
/// through the `#[cfg(test)]` accessor `persist_mirror_beside_compact_for_test`.
/// Reverting `actual_allocation_bytes` to an early return on a compact hit
/// makes the final assertion fail, because the measurement then drops the
/// mirror's bytes.
#[test]
fn actual_allocation_bytes_sums_a_compact_store_and_a_mirror_under_one_id() {
    let executor = ReferenceCpuExecutor::new();
    let id = TensorResourceId::new("duplicate-owner");
    let created = executor.write_zeroed_kv_store_with_exact_head(
        &id,
        &[CAPACITY, WIDTH],
        KvStorePrecision::Q8_0,
        HEAD,
        0,
    );
    assert!(created, "the compact store is created");
    let compact_bytes = executor
        .actual_allocation_bytes(&id)
        .expect("the compact store is measured");
    assert!(compact_bytes > 0, "the compact store persists codec bytes");
    let mirror = HostTensor::new(
        [CAPACITY, WIDTH],
        pseudo_random_values((CAPACITY * WIDTH) as usize, 401),
    )
    .unwrap();
    let mirror_bytes = mirror.data.len() as u64 * std::mem::size_of::<f32>() as u64;
    executor.persist_mirror_beside_compact_for_test(id.clone(), mirror);
    assert_eq!(
        executor.actual_allocation_bytes(&id),
        Some(compact_bytes + mirror_bytes),
        "an id owned by both maps is measured as the sum of both, not the compact entry alone"
    );
}

/// Review finding #479.2: a plain whole-tensor `write_tensor` on a compact id
/// replaces the compact store with an f32 mirror. Afterwards no compact entry
/// remains, only the mirror's bytes are measured, and the id reads back the
/// written f32 values exactly rather than their codec round trip. Reverting
/// the compact removal in `write_tensor` makes this fail: the read then goes
/// through the compact codec and the measurement includes its bytes.
#[test]
fn a_plain_write_tensor_on_a_compact_id_leaves_no_compact_entry_and_reads_back_the_mirror() {
    let (executor, _api, id, _memory) =
        create_admitted_store(KvStorePrecision::Q4_0, 0, "plain-write");
    let values = pseudo_random_values((CAPACITY * WIDTH) as usize, 419);
    let tensor = HostTensor::new([CAPACITY, WIDTH], values).unwrap();
    // Non-vacuity: the codec round trip of these values differs from them,
    // so a read through the compact store could not pass the bit comparison.
    let mut round_trip = MirrorOracle::new(KvStorePrecision::Q4_0, 0);
    round_trip.write(&tensor.data, 0);
    assert_ne!(
        bits(&round_trip.mirror),
        bits(&tensor.data),
        "the Q4_0 round trip differs from the written values (non-vacuous)"
    );

    executor.write_tensor(id.clone(), tensor.clone());

    assert!(
        executor.kv_store_precision(&id).is_none(),
        "a plain write leaves no compact entry"
    );
    assert_eq!(
        executor.actual_allocation_bytes(&id),
        Some(CAPACITY * WIDTH * std::mem::size_of::<f32>() as u64),
        "only the f32 mirror is measured"
    );
    let read = executor
        .read_tensor(&id)
        .expect("the id reads back after the plain write");
    assert_eq!(
        bits(&read.data),
        bits(&tensor.data),
        "the id reads back the written f32 mirror, not the codec round trip"
    );
}

/// Review finding #479.6: `copy_tensor_admitted` keeps the invariant that an
/// id is in `compact_stores` or `storage`, never both, when the destination
/// already holds the other kind of entry. A compact source copied onto a
/// mirror destination drops the mirror (the measured bytes are the codec
/// bytes alone); a mirror source copied onto a compact destination drops the
/// compact store (the copy reads back as the mirror, with no precision
/// metadata). Removing either `remove` in `copy_tensor_admitted` makes the
/// measured bytes or the precision check fail.
#[test]
fn a_copy_onto_an_id_holding_the_other_kind_replaces_it() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::new(MemoryManagerConfig::default());
    let owner = || MemoryAllocationOwner::Session("kv-store-allocation-tests".into());

    // Compact source onto a destination holding an f32 mirror.
    let compact_src = TensorResourceId::new("copy-compact-src");
    assert!(executor.write_zeroed_kv_store_with_exact_head(
        &compact_src,
        &[CAPACITY, WIDTH],
        KvStorePrecision::Q8_0,
        HEAD,
        0,
    ));
    let compact_bytes = executor
        .actual_allocation_bytes(&compact_src)
        .expect("the compact source is measured");
    let mirror_dst = TensorResourceId::new("copy-mirror-dst");
    executor.write_tensor(
        mirror_dst.clone(),
        HostTensor::new(
            [CAPACITY, WIDTH],
            pseudo_random_values((CAPACITY * WIDTH) as usize, 503),
        )
        .unwrap(),
    );
    executor
        .copy_tensor_admitted(
            &mut memory,
            &compact_src,
            mirror_dst.clone(),
            MemoryAllocationClass::Tensor,
            owner(),
        )
        .expect("the compact copy is admitted over a mirror");
    assert_eq!(
        executor.kv_store_precision(&mirror_dst),
        Some((KvStorePrecision::Q8_0, HEAD)),
        "the destination is now the compact store"
    );
    assert_eq!(
        executor.actual_allocation_bytes(&mirror_dst),
        Some(compact_bytes),
        "the replaced mirror's bytes are not still held under the id"
    );

    // Mirror source onto a destination holding a compact store.
    let mirror_src = TensorResourceId::new("copy-mirror-src");
    let source = HostTensor::new(
        [CAPACITY, WIDTH],
        pseudo_random_values((CAPACITY * WIDTH) as usize, 509),
    )
    .unwrap();
    executor.write_tensor(mirror_src.clone(), source.clone());
    let compact_dst = TensorResourceId::new("copy-compact-dst");
    assert!(executor.write_zeroed_kv_store_with_exact_head(
        &compact_dst,
        &[CAPACITY, WIDTH],
        KvStorePrecision::Q8_0,
        HEAD,
        0,
    ));
    executor
        .copy_tensor_admitted(
            &mut memory,
            &mirror_src,
            compact_dst.clone(),
            MemoryAllocationClass::Tensor,
            owner(),
        )
        .expect("the mirror copy is admitted over a compact store");
    assert_eq!(
        executor.kv_store_precision(&compact_dst),
        None,
        "the replaced compact store leaves no precision metadata behind"
    );
    assert_eq!(
        executor.actual_allocation_bytes(&compact_dst),
        executor.actual_allocation_bytes(&mirror_src),
        "the destination holds the mirror alone, not the old codec bytes too"
    );
    assert_eq!(
        bits(
            &executor
                .read_tensor(&compact_dst)
                .expect("copy reads back")
                .data
        ),
        bits(&source.data),
        "the copy reads back the mirror it copied"
    );
}

/// A Provider that answers `resident_shape` for its held stores and whose
/// `read_tensor_value` must never be consulted for them: it counts every
/// call and declines to materialize (`None`), which a read-first presence
/// check would take as "absent". Every other method delegates to the Reference
/// CPU.
struct ResidentShapeProvider {
    inner: ReferenceCpuExecutor,
    read_calls: std::sync::atomic::AtomicU64,
}

impl ProviderExecutionApi for ResidentShapeProvider {
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        self.inner.submit(request)
    }
    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        self.inner.status(handle)
    }
    fn cancel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        self.inner.cancel(handle)
    }
    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.inner.complete(handle)
    }
    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.inner.release(handle)
    }
    fn read_tensor_value(&self, _id: &TensorResourceId) -> Option<TensorValue> {
        self.read_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        None
    }
    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.inner.resident_shape(id)
    }
    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        self.inner
            .copy_tensor_admitted(memory, from, to, class, owner)
    }
}

/// Review finding #479.4: the KV commit's presence check asks
/// `resident_shape` first and consults `read_tensor_value` only when it
/// answers `None`. A Provider whose `resident_shape` answers for a held
/// pending store, while its `read_tensor_value` declines, must promote the
/// store with zero read calls. A read-first check (the order the comment
/// rules out, since a compact read dequantizes the whole store) calls it
/// once and fails this test.
#[test]
fn the_kv_commit_presence_check_answers_from_resident_shape_before_reading() {
    let shaped = Arc::new(ResidentShapeProvider {
        inner: ReferenceCpuExecutor::new(),
        read_calls: std::sync::atomic::AtomicU64::new(0),
    });
    let api: Arc<dyn ProviderExecutionApi> = shaped.clone();
    let mut runtime = Runtime::builder()
        .config(crate::RuntimeConfig::default())
        .build()
        .expect("a bare runtime builds");
    let cache = crate::kv_cache::KvCacheId::new("resident-shape-first").unwrap();
    let pending = TensorResourceId::new("resident-shape-pending");
    let reported = shaped
        .inner
        .kv_store_stored_bytes(KvStorePrecision::Q8_0, CAPACITY, WIDTH, HEAD, 0)
        .expect("q8_0 stores 64-wide heads");
    admit_store(runtime.memory_mut(), &pending, reported);
    assert!(
        shaped.inner.write_zeroed_kv_store_with_exact_head(
            &pending,
            &[CAPACITY, WIDTH],
            KvStorePrecision::Q8_0,
            HEAD,
            0,
        ),
        "the pending compact store is created"
    );
    assert!(
        api.resident_shape(&pending).is_some(),
        "the held store answers resident_shape"
    );
    let promoted = crate::first_native_runtime::kv_state::promote_pending_kv_layer_role(
        &mut runtime,
        &api,
        &provider(),
        &cache,
        0,
        "k",
        &pending,
    );
    assert!(promoted.is_ok(), "the held store promotes: {promoted:?}");
    assert_eq!(
        shaped.read_calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the presence check answered from resident_shape without read_tensor_value"
    );
}

/// Review finding #479.4 (optional, pinned): the KV commit's presence check
/// in `promote_pending_kv_layer_role` answers `KvCacheUnavailable` for a
/// pending resource the Provider does not hold, before any copy is
/// attempted, and promotes a present compact store, keeping its compact
/// status. Without the check, a missing pending resource would surface as a
/// Memory admission error from `copy_tensor_admitted` instead, so the first
/// assertion fails on reverting the check. The check's `resident_shape`
/// preference over `read_tensor_value` is not isolated here: that needs a
/// Provider that answers only the older read path.
#[test]
fn the_kv_commit_presence_check_pins_missing_and_present_pending_stores() {
    let executor = Arc::new(ReferenceCpuExecutor::new());
    let api: Arc<dyn ProviderExecutionApi> = executor.clone();
    let mut runtime = Runtime::builder()
        .config(crate::RuntimeConfig::default())
        .build()
        .expect("a bare runtime builds");
    let cache = crate::kv_cache::KvCacheId::new("presence-check").unwrap();
    let missing = TensorResourceId::new("presence-missing");
    let absent = crate::first_native_runtime::kv_state::promote_pending_kv_layer_role(
        &mut runtime,
        &api,
        &provider(),
        &cache,
        0,
        "k",
        &missing,
    );
    assert!(
        matches!(absent, Err(InferenceApiError::KvCacheUnavailable { .. })),
        "a missing pending store is KvCacheUnavailable, not a copy failure: {absent:?}"
    );

    let pending = TensorResourceId::new("presence-pending");
    let reported = api
        .kv_store_stored_bytes(KvStorePrecision::Q8_0, CAPACITY, WIDTH, HEAD, 0)
        .expect("q8_0 stores 64-wide heads");
    admit_store(runtime.memory_mut(), &pending, reported);
    assert!(
        executor.write_zeroed_kv_store_with_exact_head(
            &pending,
            &[CAPACITY, WIDTH],
            KvStorePrecision::Q8_0,
            HEAD,
            0,
        ),
        "the pending compact store is created"
    );
    let (committed, _allocation) =
        crate::first_native_runtime::kv_state::promote_pending_kv_layer_role(
            &mut runtime,
            &api,
            &provider(),
            &cache,
            0,
            "k",
            &pending,
        )
        .expect("a present compact pending store promotes");
    assert_eq!(
        executor.kv_store_precision(&committed),
        Some((KvStorePrecision::Q8_0, HEAD)),
        "the promoted store keeps its compact status"
    );
}
