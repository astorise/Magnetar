//! Payload sources that decide how the n-gram tables of a checkpoint reach
//! the Runtime (`support-qwen38-flash-next`, task 4.4, design D8), and count
//! what the Runtime asks of them:
//! - `mapping`: the source maps the tables itself, from memory, serving the
//!   bytes the loader's source reads, so the Runtime holds no copy of a table
//!   and reads only the rows a step names;
//! - `observing`: the loader's own source answers (its real file mapping),
//!   and this one only records what was mapped and what was read whole, and
//!   counts the reads and bytes the mapping serves;
//! - `refusing`: the tables cannot be mapped, so the Runtime reads and stages
//!   them whole, as it does for every other weight: the dense baseline.

use magnetar_runtime::production_model_ingestion::{
    MappedPayload, ProductionArtifactPayloadSource, ProductionIngestionError,
    ProductionPayloadRange,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

/// What the Runtime asked of the tables, shared with the test.
#[derive(Debug, Default)]
pub(crate) struct TableUse {
    /// The tensors the Runtime asked to map.
    pub(crate) mapped: Mutex<Vec<String>>,
    /// The tensors the Runtime read whole (a staged table would be one).
    pub(crate) read_whole: Mutex<Vec<String>>,
    /// Row reads served by the mappings.
    pub(crate) reads: AtomicU64,
    /// Bytes those reads copied.
    pub(crate) bytes_read: AtomicU64,
    /// Nanoseconds spent inside those reads (summed over every thread that
    /// read: the copy out of the mapping, which waits for a page not yet in
    /// the cache).
    pub(crate) read_nanos: AtomicU64,
    /// Prefetch hints, and the spans they carried.
    pub(crate) prefetches: AtomicU64,
    pub(crate) prefetched_spans: AtomicU64,
    /// The reads by how long each took (see [`READ_BUCKETS`]): their count, the bytes they
    /// copied and the nanoseconds they took. A read served by the page cache takes tens of
    /// microseconds; one that waits for the drive takes hundreds.
    pub(crate) read_buckets: [ReadBucket; READ_BUCKETS.len()],
}

/// The upper bounds, in microseconds, of the read durations the histogram separates (the
/// last bucket holds the reads that took longer than the last bound).
pub(crate) const READ_BUCKETS: [u64; 6] = [50, 100, 200, 500, 1_000, 5_000];

/// The reads of one duration class.
#[derive(Debug, Default)]
pub(crate) struct ReadBucket {
    pub(crate) reads: AtomicU64,
    pub(crate) bytes: AtomicU64,
    pub(crate) nanos: AtomicU64,
}

impl TableUse {
    /// The histogram's counts now: per bucket, `(reads, bytes, nanoseconds)`, the shortest
    /// reads first.
    pub(crate) fn read_histogram(&self) -> Vec<(u64, u64, u64)> {
        self.read_buckets
            .iter()
            .map(|bucket| {
                (
                    bucket.reads.load(Ordering::Relaxed),
                    bucket.bytes.load(Ordering::Relaxed),
                    bucket.nanos.load(Ordering::Relaxed),
                )
            })
            .collect()
    }

    fn count_read(&self, bytes: usize, elapsed: std::time::Duration) {
        let micros = elapsed.as_micros() as u64;
        let index = READ_BUCKETS
            .iter()
            .position(|&bound| micros < bound)
            .unwrap_or(READ_BUCKETS.len() - 1);
        let bucket = &self.read_buckets[index];
        bucket.reads.fetch_add(1, Ordering::Relaxed);
        bucket.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        bucket
            .nanos
            .fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Mapping,
    Observing,
    Refusing,
}

/// `inner`, with every tensor whose name contains `suffix` treated as `mode`
/// says.
pub(crate) struct MappedTables {
    inner: Arc<dyn ProductionArtifactPayloadSource>,
    suffix: &'static str,
    mode: Mode,
    usage: Arc<TableUse>,
}

impl MappedTables {
    fn with_mode(
        inner: Arc<dyn ProductionArtifactPayloadSource>,
        suffix: &'static str,
        mode: Mode,
    ) -> (Self, Arc<TableUse>) {
        let usage = Arc::new(TableUse::default());
        (
            Self {
                inner,
                suffix,
                mode,
                usage: Arc::clone(&usage),
            },
            usage,
        )
    }

    /// The source maps the tables itself, from memory.
    pub(crate) fn mapping(
        inner: Arc<dyn ProductionArtifactPayloadSource>,
        suffix: &'static str,
    ) -> (Self, Arc<TableUse>) {
        Self::with_mode(inner, suffix, Mode::Mapping)
    }

    /// `inner` answers, and the tables' mappings and whole reads are counted.
    pub(crate) fn observing(
        inner: Arc<dyn ProductionArtifactPayloadSource>,
        suffix: &'static str,
    ) -> (Self, Arc<TableUse>) {
        Self::with_mode(inner, suffix, Mode::Observing)
    }

    /// The tables cannot be mapped: they are read whole.
    pub(crate) fn refusing(
        inner: Arc<dyn ProductionArtifactPayloadSource>,
        suffix: &'static str,
    ) -> (Self, Arc<TableUse>) {
        Self::with_mode(inner, suffix, Mode::Refusing)
    }
}

#[derive(Debug)]
struct MemoryMapping {
    bytes: Vec<u8>,
    usage: Arc<TableUse>,
}

/// The loader's own mapping, counted.
#[derive(Debug)]
struct CountedMapping {
    inner: Arc<dyn MappedPayload>,
    usage: Arc<TableUse>,
}

impl MappedPayload for CountedMapping {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        let started = std::time::Instant::now();
        self.inner.read_at(offset, out)?;
        let elapsed = started.elapsed();
        self.usage
            .read_nanos
            .fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        self.usage.count_read(out.len(), elapsed);
        self.usage.reads.fetch_add(1, Ordering::Relaxed);
        self.usage
            .bytes_read
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        self.usage.prefetches.fetch_add(1, Ordering::Relaxed);
        self.usage
            .prefetched_spans
            .fetch_add(spans.len() as u64, Ordering::Relaxed);
        self.inner.prefetch(spans);
    }
}

impl MappedPayload for MemoryMapping {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        let start = offset as usize;
        let from = self.bytes.get(start..start + out.len()).ok_or_else(|| {
            ProductionIngestionError::PayloadOutOfBounds {
                identity: "mapped table".into(),
            }
        })?;
        out.copy_from_slice(from);
        self.usage.reads.fetch_add(1, Ordering::Relaxed);
        self.usage
            .bytes_read
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        self.usage.prefetches.fetch_add(1, Ordering::Relaxed);
        self.usage
            .prefetched_spans
            .fetch_add(spans.len() as u64, Ordering::Relaxed);
    }
}

impl ProductionArtifactPayloadSource for MappedTables {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        if range.identity.contains(self.suffix) {
            self.usage
                .read_whole
                .lock()
                .unwrap()
                .push(range.identity.clone());
        }
        self.inner.read_payload(range)
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        if !range.identity.contains(self.suffix) {
            return self.inner.map_payload(range);
        }
        match self.mode {
            Mode::Refusing => Ok(None),
            Mode::Observing => {
                let mapping = self.inner.map_payload(range)?;
                Ok(mapping.map(|inner| {
                    self.usage
                        .mapped
                        .lock()
                        .unwrap()
                        .push(range.identity.clone());
                    Arc::new(CountedMapping {
                        inner,
                        usage: Arc::clone(&self.usage),
                    }) as Arc<dyn MappedPayload>
                }))
            }
            Mode::Mapping => {
                self.usage
                    .mapped
                    .lock()
                    .unwrap()
                    .push(range.identity.clone());
                // The mapping's bytes come from the loader's own source,
                // which verifies the range's digest.
                let bytes = self.inner.read_payload(range)?;
                Ok(Some(Arc::new(MemoryMapping {
                    bytes,
                    usage: Arc::clone(&self.usage),
                })))
            }
        }
    }
}

/// Drops the page cache so that a table's pages are read from the disk
/// (best effort: it needs the right to write `/proc/sys/vm/drop_caches`).
/// Whether it worked.
pub(crate) fn drop_page_cache() -> bool {
    let _ = std::process::Command::new("sync").status();
    std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_read_is_counted_in_the_bucket_of_its_duration() {
        let usage = TableUse::default();
        usage.count_read(480, Duration::from_micros(10));
        usage.count_read(480, Duration::from_micros(49));
        usage.count_read(480, Duration::from_micros(50));
        usage.count_read(1_000, Duration::from_micros(300));
        usage.count_read(2_000, Duration::from_millis(40));
        let histogram = usage.read_histogram();
        assert_eq!(histogram.len(), READ_BUCKETS.len());
        // Under 50 us: the first two; 50 to 100 us: the third; 200 to 500 us: the fourth;
        // the last bucket holds every read past the last bound.
        assert_eq!(histogram[0].0, 2);
        assert_eq!(histogram[0].1, 960);
        assert_eq!(histogram[1].0, 1);
        assert_eq!(histogram[3], (1, 1_000, 300_000));
        assert_eq!(histogram[READ_BUCKETS.len() - 1].0, 1);
        assert_eq!(histogram.iter().map(|bucket| bucket.0).sum::<u64>(), 5);
    }
}
