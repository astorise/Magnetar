//! Tests for the D04 streaming planner and executor in `weight_streaming`.

use crate::weight_residency::{
    ArtifactRangeSource, BufferState, ProviderMovement, RangeAuthorization, StreamError,
};
use crate::weight_streaming::*;
use sha2::{Digest, Sha256};

const SOURCE: &str = "artifact-a";

/// In-memory artifact. Fails one read at `fail_offset`, or flips one byte at
/// `corrupt_at`, so the digest check is the one that refuses the bytes.
struct MemSource {
    bytes: Vec<u8>,
    fail_offset: Option<u64>,
    corrupt_at: Option<usize>,
    bytes_read: u64,
}

impl MemSource {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            fail_offset: None,
            corrupt_at: None,
            bytes_read: 0,
        }
    }
}

impl ArtifactRangeSource for MemSource {
    fn source_id(&self) -> &str {
        SOURCE
    }

    fn len_bytes(&self) -> u64 {
        u64::try_from(self.bytes.len()).expect("test artifact fits in u64")
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        if self.fail_offset == Some(offset) {
            return Err("injected read failure".to_string());
        }
        let start = usize::try_from(offset).map_err(|_| "offset out of range".to_string())?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| "range overflow".to_string())?;
        let source = self
            .bytes
            .get(start..end)
            .ok_or_else(|| "read past end".to_string())?;
        buf.copy_from_slice(source);
        if let Some(index) = self.corrupt_at
            && (start..end).contains(&index)
        {
            buf[index - start] ^= 0xff;
        }
        self.bytes_read += u64::try_from(buf.len()).expect("chunk fits in u64");
        Ok(())
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| u8::try_from(index % 251).expect("value below 251 fits in u8"))
        .collect()
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(bytes));
    out
}

/// Consecutive layers of the given sizes, each with its true manifest digest.
fn layers_for(bytes: &[u8], sizes: &[u64]) -> Vec<LayerRange> {
    let mut offset = 0u64;
    let mut layers = Vec::with_capacity(sizes.len());
    for len in sizes {
        let start = usize::try_from(offset).expect("offset fits");
        let end = usize::try_from(offset.checked_add(*len).expect("sum fits")).expect("fits");
        layers.push(LayerRange {
            offset,
            len: *len,
            sha256: Some(digest(&bytes[start..end])),
        });
        offset += *len;
    }
    layers
}

fn profile() -> StreamProfile {
    StreamProfile {
        name: "test-streaming",
        streaming: true,
        movement: ProviderMovement {
            host_to_device: true,
        },
    }
}

fn auth() -> RangeAuthorization {
    RangeAuthorization {
        source_id: SOURCE.to_string(),
        max_range_bytes: 1 << 20,
        chunk_bytes: 16,
    }
}

fn manifest(len: u64) -> ArtifactManifest {
    ArtifactManifest {
        source_id: SOURCE.to_string(),
        len_bytes: len,
    }
}

fn budget(device: u64, host: u64, depth: u32) -> StreamBudget {
    StreamBudget {
        device_bytes: device,
        host_staging_bytes: host,
        prefetch_depth: depth,
    }
}

fn plan(
    budget: StreamBudget,
    artifact_len: u64,
    layers: &[LayerRange],
) -> Result<StreamSchedule, WeightStreamError> {
    plan_stream(profile(), &manifest(artifact_len), &auth(), budget, layers)
}

fn no_consumer(_layer: usize, _bytes: &[u8]) -> Result<(), String> {
    Ok(())
}

fn assert_all_empty(run: &StreamRun) {
    assert!(
        run.buffer_states()
            .iter()
            .all(|state| *state == BufferState::Empty),
        "every slot must be EMPTY after an abort: {:?}",
        run.buffer_states()
    );
    assert_eq!(run.device_in_use().expect("accounting"), 0);
    assert_eq!(run.committed_layers(), None);
    assert_eq!(run.state(), RunState::Aborted);
}

// ---- planner refusals: each is named and happens before any read ----------

#[test]
fn refuses_profile_without_declared_streaming_by_name() {
    let bytes = pattern(100);
    let layers = layers_for(&bytes, &[50, 50]);
    let no_streaming = StreamProfile {
        streaming: false,
        ..profile()
    };
    let result = plan_stream(
        no_streaming,
        &manifest(100),
        &auth(),
        budget(1000, 1000, 1),
        &layers,
    );
    assert_eq!(
        result,
        Err(WeightStreamError::ProfileWithoutStreaming {
            profile: "test-streaming"
        })
    );
}

#[test]
fn refuses_provider_without_host_to_device_movement() {
    let bytes = pattern(100);
    let layers = layers_for(&bytes, &[50, 50]);
    let no_movement = StreamProfile {
        movement: ProviderMovement {
            host_to_device: false,
        },
        ..profile()
    };
    let result = plan_stream(
        no_movement,
        &manifest(100),
        &auth(),
        budget(1000, 1000, 1),
        &layers,
    );
    assert_eq!(
        result,
        Err(WeightStreamError::Unsupported {
            profile: "test-streaming",
            operation: "host_to_device",
        })
    );
}

#[test]
fn refuses_zero_budgets_and_out_of_range_prefetch_depth() {
    let bytes = pattern(100);
    let layers = layers_for(&bytes, &[50, 50]);
    assert_eq!(
        plan(budget(0, 10, 1), 100, &layers),
        Err(WeightStreamError::ZeroBudget)
    );
    assert_eq!(
        plan(budget(10, 0, 1), 100, &layers),
        Err(WeightStreamError::ZeroBudget)
    );
    assert_eq!(
        plan(budget(1000, 1000, 0), 100, &layers),
        Err(WeightStreamError::InvalidPrefetchDepth { depth: 0 })
    );
    assert_eq!(
        plan(budget(1000, 1000, MAX_PREFETCH_DEPTH + 1), 100, &layers),
        Err(WeightStreamError::InvalidPrefetchDepth {
            depth: MAX_PREFETCH_DEPTH + 1
        })
    );
}

#[test]
fn refuses_an_empty_layer_list() {
    assert_eq!(
        plan(budget(1000, 1000, 1), 100, &[]),
        Err(WeightStreamError::NoLayers)
    );
}

#[test]
fn refuses_a_range_from_an_unauthorized_source() {
    let bytes = pattern(100);
    let layers = layers_for(&bytes, &[50, 50]);
    let other = ArtifactManifest {
        source_id: "other-artifact".to_string(),
        len_bytes: 100,
    };
    let result = plan_stream(profile(), &other, &auth(), budget(1000, 1000, 1), &layers);
    assert_eq!(
        result,
        Err(WeightStreamError::Range {
            layer: 0,
            error: StreamError::Unauthorized,
        })
    );
}

#[test]
fn refuses_a_range_outside_the_artifact_and_an_empty_range() {
    let bytes = pattern(100);
    let mut layers = layers_for(&bytes, &[50, 50]);
    layers[1].len = 60;
    layers[1].sha256 = Some(digest(&[0u8; 60]));
    assert_eq!(
        plan(budget(1000, 1000, 1), 100, &layers),
        Err(WeightStreamError::Range {
            layer: 1,
            error: StreamError::OutOfBounds,
        })
    );

    let mut empty = layers_for(&bytes, &[50, 50]);
    empty[0].len = 0;
    assert_eq!(
        plan(budget(1000, 1000, 1), 100, &empty),
        Err(WeightStreamError::Range {
            layer: 0,
            error: StreamError::Empty,
        })
    );
}

#[test]
fn refuses_a_layer_without_a_validated_digest() {
    let bytes = pattern(100);
    let mut layers = layers_for(&bytes, &[50, 50]);
    layers[1].sha256 = None;
    assert_eq!(
        plan(budget(1000, 1000, 1), 100, &layers),
        Err(WeightStreamError::UnvalidatedDigest { layer: 1 })
    );
}

#[test]
fn refuses_out_of_order_and_overlapping_ranges() {
    let digest_stub = Some([7u8; 32]);
    let out_of_order = [
        LayerRange {
            offset: 50,
            len: 10,
            sha256: digest_stub,
        },
        LayerRange {
            offset: 0,
            len: 10,
            sha256: digest_stub,
        },
    ];
    assert_eq!(
        plan(budget(1000, 1000, 1), 100, &out_of_order),
        Err(WeightStreamError::OutOfOrder { layer: 1 })
    );

    let overlapping = [
        LayerRange {
            offset: 0,
            len: 10,
            sha256: digest_stub,
        },
        LayerRange {
            offset: 5,
            len: 10,
            sha256: digest_stub,
        },
    ];
    assert_eq!(
        plan(budget(1000, 1000, 1), 100, &overlapping),
        Err(WeightStreamError::Overlap { layer: 1 })
    );
}

#[test]
fn refuses_a_layer_larger_than_the_device_or_host_budget() {
    let bytes = pattern(300);
    let layers = layers_for(&bytes, &[150, 150]);
    assert_eq!(
        plan(budget(100, 1000, 1), 300, &layers),
        Err(WeightStreamError::OverBudget {
            layer: 0,
            class: StreamClass::Device,
            needed: 150,
            budget: 100,
        })
    );
    assert_eq!(
        plan(budget(1000, 100, 1), 300, &layers),
        Err(WeightStreamError::OverBudget {
            layer: 0,
            class: StreamClass::HostStaging,
            needed: 166,
            budget: 100,
        })
    );
}

#[test]
fn host_staging_admission_counts_the_read_chunk_buffer() {
    // `read_verified_range` holds the staged copy of the range and a separate
    // chunk buffer (16 bytes here) at the same time, so a layer as large as
    // the whole host budget does not fit.
    let bytes = pattern(150);
    let layers = layers_for(&bytes, &[150]);
    assert_eq!(
        plan(budget(1000, 150, 1), 150, &layers),
        Err(WeightStreamError::OverBudget {
            layer: 0,
            class: StreamClass::HostStaging,
            needed: 166,
            budget: 150,
        })
    );
    let schedule = plan(budget(1000, 166, 1), 150, &layers).expect("exactly fits");
    assert_eq!(schedule.peak_host_bytes(), 166);
    // The chunk buffer never exceeds the range itself.
    let tiny = pattern(10);
    let tiny_layers = layers_for(&tiny, &[10]);
    let schedule = plan(budget(1000, 20, 1), 10, &tiny_layers).expect("10 + 10 fits");
    assert_eq!(schedule.peak_host_bytes(), 20);
}

// ---- positive: a model larger than the device budget streams -------------

#[test]
fn model_larger_than_device_budget_streams_within_budget() {
    let bytes = pattern(1000);
    let layers = layers_for(&bytes, &[200, 150, 300, 120, 230]);
    let schedule = plan(budget(300, 320, 1), 1000, &layers).expect("plan admits every layer");

    assert_eq!(schedule.layer_count(), 5);
    assert!(
        schedule.peak_device_bytes() <= 300,
        "planned peak {} exceeds the device budget",
        schedule.peak_device_bytes()
    );
    assert_eq!(
        schedule.peak_host_bytes(),
        316,
        "largest layer plus its chunk buffer"
    );
    assert_eq!(schedule.io_bytes(), 1000, "every byte is read once");
    assert_eq!(schedule.stalled_loads(), 5, "no layer pair fits together");

    let mut source = MemSource::new(bytes.clone());
    let mut run = StreamRun::new(schedule.clone()).expect("run");
    let mut seen: Vec<(usize, Vec<u8>)> = Vec::new();
    run.run(&mut source, &mut |layer, data| {
        seen.push((layer, data.to_vec()));
        Ok(())
    })
    .expect("the stream completes");

    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1, 2, 3, 4][..]));
    assert_eq!(run.device_peak(), schedule.peak_device_bytes());
    assert!(run.device_peak() <= 300);
    assert_eq!(run.io_read(), 1000);
    assert_eq!(source.bytes_read, 1000, "I/O matches the planned bytes");
    assert_eq!(run.device_in_use().expect("accounting"), 0);

    let offsets = [0usize, 200, 350, 650, 770];
    let sizes = [200usize, 150, 300, 120, 230];
    for (index, (layer, data)) in seen.iter().enumerate() {
        assert_eq!(*layer, index, "consumed in order");
        assert_eq!(
            data.as_slice(),
            &bytes[offsets[index]..offsets[index] + sizes[index]],
            "consumer saw verified bytes of layer {index}"
        );
    }
}

#[test]
fn prefetch_loads_ahead_while_the_device_budget_allows() {
    let bytes = pattern(400);
    let layers = layers_for(&bytes, &[100, 100, 100, 100]);
    let schedule = plan(budget(300, 300, 2), 400, &layers).expect("plan");

    assert_eq!(schedule.buffer_count(), 3);
    assert_eq!(schedule.peak_device_bytes(), 300);
    assert_eq!(schedule.overlapped_loads(), 3, "layers 1..=3 load ahead");
    assert_eq!(schedule.stalled_loads(), 1, "layer 0 has nothing ahead");
    assert_eq!(schedule.actions().len(), 12);
    assert_eq!(
        schedule.actions()[1],
        StreamAction::Load {
            layer: 1,
            buffer: 1,
            generation: 2,
        },
        "layer 1 loads into a free slot before layer 0 is consumed"
    );

    let mut source = MemSource::new(bytes);
    let mut run = StreamRun::new(schedule).expect("run");
    run.run(&mut source, &mut no_consumer).expect("completes");
    assert_eq!(run.device_peak(), 300);
    assert_eq!(run.committed_layers(), Some(&[0, 1, 2, 3][..]));
}

#[test]
fn prefetch_is_held_back_when_the_device_budget_is_full() {
    let bytes = pattern(300);
    let layers = layers_for(&bytes, &[100, 100, 100]);
    let schedule = plan(budget(150, 150, 2), 300, &layers).expect("plan");

    assert!(schedule.peak_device_bytes() <= 150);
    assert_eq!(
        schedule.overlapped_loads(),
        0,
        "a second 100-byte slot would exceed 150"
    );
    assert_eq!(schedule.stalled_loads(), 3);

    let mut source = MemSource::new(bytes);
    let mut run = StreamRun::new(schedule).expect("run");
    run.run(&mut source, &mut no_consumer).expect("completes");
    assert!(run.device_peak() <= 150);
}

#[test]
fn release_follows_consume_and_slots_return_to_empty() {
    let bytes = pattern(100);
    let layers = layers_for(&bytes, &[50, 50]);
    let schedule = plan(budget(100, 100, 1), 100, &layers).expect("plan");
    let mut source = MemSource::new(bytes);
    let mut run = StreamRun::new(schedule).expect("run");

    let mut consume = no_consumer;
    assert!(matches!(
        run.step(&mut source, &mut consume).expect("load 0"),
        Some(StreamAction::Load { layer: 0, .. })
    ));
    assert!(matches!(
        run.step(&mut source, &mut consume).expect("load 1"),
        Some(StreamAction::Load { layer: 1, .. })
    ));
    assert!(matches!(
        run.step(&mut source, &mut consume).expect("consume 0"),
        Some(StreamAction::Consume {
            layer: 0,
            buffer: 0
        })
    ));
    assert_eq!(run.buffer_states()[0], BufferState::Leased);
    assert!(matches!(
        run.step(&mut source, &mut consume).expect("release 0"),
        Some(StreamAction::Release {
            layer: 0,
            buffer: 0
        })
    ));
    assert_eq!(run.buffer_states()[0], BufferState::Empty);
    assert_eq!(
        run.committed_layers(),
        None,
        "nothing commits before the run ends"
    );

    run.step(&mut source, &mut consume).expect("consume 1");
    run.step(&mut source, &mut consume).expect("release 1");
    assert_eq!(run.step(&mut source, &mut consume).expect("end"), None);
    assert_eq!(run.committed_layers(), Some(&[0, 1][..]));
}

// ---- failure and cancellation: nothing is published ----------------------

#[test]
fn digest_mismatch_aborts_and_publishes_nothing() {
    let bytes = pattern(120);
    let layers = layers_for(&bytes, &[40, 40, 40]);
    let mut source = MemSource::new(bytes);
    source.corrupt_at = Some(50);
    let mut consumed = 0usize;
    let mut run =
        StreamRun::new(plan(budget(1000, 1000, 1), 120, &layers).expect("plan")).expect("run");

    let result = run.run(&mut source, &mut |_, _| {
        consumed += 1;
        Ok(())
    });
    assert_eq!(
        result,
        Err(WeightStreamError::Read {
            layer: 1,
            error: StreamError::DigestMismatch,
        })
    );
    assert_all_empty(&run);
    assert_eq!(
        run.step(&mut source, &mut no_consumer),
        Err(WeightStreamError::RunEnded)
    );
    assert!(
        consumed <= 1,
        "a layer that failed verification is never consumed"
    );
}

#[test]
fn read_failure_aborts_and_releases_every_slot() {
    let bytes = pattern(120);
    let layers = layers_for(&bytes, &[40, 40, 40]);
    let mut source = MemSource::new(bytes);
    source.fail_offset = Some(40);
    let mut run =
        StreamRun::new(plan(budget(1000, 1000, 2), 120, &layers).expect("plan")).expect("run");

    let result = run.run(&mut source, &mut no_consumer);
    assert!(
        matches!(
            result,
            Err(WeightStreamError::Read {
                layer: 1,
                error: StreamError::ReadFailed(_),
            })
        ),
        "got {result:?}"
    );
    assert_all_empty(&run);
}

#[test]
fn consumer_failure_releases_the_leased_slot_and_publishes_nothing() {
    let bytes = pattern(120);
    let layers = layers_for(&bytes, &[40, 40, 40]);
    let mut source = MemSource::new(bytes);
    let mut run =
        StreamRun::new(plan(budget(1000, 1000, 1), 120, &layers).expect("plan")).expect("run");

    let result = run.run(&mut source, &mut |layer, _| {
        if layer == 1 {
            Err("sink is full".to_string())
        } else {
            Ok(())
        }
    });
    assert_eq!(
        result,
        Err(WeightStreamError::ConsumerFailed {
            layer: 1,
            reason: "sink is full".to_string(),
        })
    );
    assert_all_empty(&run);
}

#[test]
fn cancel_midstream_releases_a_leased_slot_and_a_ready_slot() {
    let bytes = pattern(120);
    let layers = layers_for(&bytes, &[40, 40, 40]);
    let mut source = MemSource::new(bytes);
    let mut run =
        StreamRun::new(plan(budget(1000, 1000, 1), 120, &layers).expect("plan")).expect("run");

    let mut consume = no_consumer;
    run.step(&mut source, &mut consume).expect("load 0");
    run.step(&mut source, &mut consume).expect("load 1");
    run.step(&mut source, &mut consume).expect("consume 0");
    assert_eq!(run.buffer_states()[0], BufferState::Leased);
    assert_eq!(run.buffer_states()[1], BufferState::Ready);

    run.cancel();
    assert_all_empty(&run);
    assert_eq!(
        run.step(&mut source, &mut consume),
        Err(WeightStreamError::RunEnded)
    );
}

#[test]
fn cancel_after_finish_is_a_no_op() {
    let bytes = pattern(80);
    let layers = layers_for(&bytes, &[40, 40]);
    let mut source = MemSource::new(bytes);
    let mut run =
        StreamRun::new(plan(budget(1000, 1000, 1), 80, &layers).expect("plan")).expect("run");
    run.run(&mut source, &mut no_consumer).expect("completes");
    run.cancel();
    assert_eq!(run.state(), RunState::Finished);
    assert_eq!(run.committed_layers(), Some(&[0, 1][..]));
}

#[test]
fn schedule_io_bytes_match_the_source_reads_on_success() {
    let bytes = pattern(90);
    let layers = layers_for(&bytes, &[30, 30, 30]);
    let schedule = plan(budget(60, 60, 1), 90, &layers).expect("plan");
    assert_eq!(schedule.io_bytes(), 90);
    let mut source = MemSource::new(bytes);
    let mut run = StreamRun::new(schedule).expect("run");
    run.run(&mut source, &mut no_consumer).expect("completes");
    assert_eq!(run.io_read(), source.bytes_read);
}
