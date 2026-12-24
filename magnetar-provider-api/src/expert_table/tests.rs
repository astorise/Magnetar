use super::*;
use std::sync::Mutex;

#[derive(Debug)]
struct Memory {
    bytes: Vec<u8>,
    hints: Mutex<Vec<(u64, u64)>>,
}

impl ExpertBytes for Memory {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let start = offset as usize;
        out.copy_from_slice(
            self.bytes
                .get(start..start + out.len())
                .ok_or("past the end")?,
        );
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        self.hints.lock().unwrap().extend_from_slice(spans);
    }
}

/// Four experts of 3 rows of 64 values in `Q4_0` (two blocks a row, 36 bytes),
/// each byte naming the expert it belongs to.
fn table() -> (ExpertTable, Arc<Memory>) {
    let row = 2 * 18;
    let mut bytes = Vec::new();
    for expert in 0..4u8 {
        bytes.extend(std::iter::repeat_n(expert + 1, 3 * row));
    }
    let memory = Arc::new(Memory {
        bytes,
        hints: Mutex::new(Vec::new()),
    });
    let table = ExpertTable::new(memory.clone(), PackedWeightFormat::Q4_0, 4, 3, 64).unwrap();
    (table, memory)
}

#[test]
fn an_expert_is_its_own_contiguous_range() {
    let (table, _) = table();
    assert_eq!(table.expert_bytes(), 3 * 36);
    for expert in [3u64, 0, 2] {
        let weight = table.expert(expert).unwrap();
        assert!(weight.bytes().iter().all(|&b| u64::from(b) == expert + 1));
        assert_eq!(weight.format(), PackedWeightFormat::Q4_0);
        // The stored rows are the expert's output rows; logically `[in, out]`.
        assert_eq!(weight.logical_shape(), [64, 3]);
        assert!(weight.transposed());
    }
    assert!(table.expert(4).is_err(), "past the table");
}

#[test]
fn the_whole_table_is_the_experts_stacked_in_order() {
    let (table, memory) = table();
    let whole = table.whole().unwrap();
    assert_eq!(whole.bytes(), memory.bytes.as_slice());
    assert_eq!(whole.format(), PackedWeightFormat::Q4_0);
    // The stored rows are every expert's output rows; logically `[in, out]`.
    assert_eq!(whole.logical_shape(), [64, 4 * 3]);
    assert!(whole.transposed());
}

#[test]
fn a_mapping_that_is_not_whole_experts_is_refused() {
    let (_, memory) = table();
    assert!(ExpertTable::new(memory.clone(), PackedWeightFormat::Q4_0, 5, 3, 64).is_err());
    assert!(ExpertTable::new(memory.clone(), PackedWeightFormat::Q4_0, 4, 3, 63).is_err());
    assert!(ExpertTable::new(memory.clone(), PackedWeightFormat::Q4_0, 0, 3, 64).is_err());
    assert!(ExpertTable::new(memory, PackedWeightFormat::Q2_0, 4, 3, 64).is_err());
}

#[test]
fn prefetch_names_each_selected_experts_span_and_ignores_the_rest() {
    let (table, memory) = table();
    table.prefetch(&[2, 9, 0]);
    assert_eq!(*memory.hints.lock().unwrap(), [(216, 108), (0, 108)]);
}

/// The `Memory` of [`table`] with the first block's scale of `expert` (its block `block`, counted
/// over the expert's stored blocks) set to `bits`.
fn table_with_scale(expert: usize, block: usize, bits: u16) -> (ExpertTable, Arc<Memory>) {
    let (table, memory) = table();
    let mut bytes = memory.bytes.clone();
    let start = expert * 3 * 36 + block * 18;
    bytes[start..start + 2].copy_from_slice(&bits.to_le_bytes());
    let memory = Arc::new(Memory {
        bytes,
        hints: Mutex::new(Vec::new()),
    });
    let table = ExpertTable::new(memory.clone(), table.format(), 4, 3, 64).unwrap();
    (table, memory)
}

/// An expert whose block holds a NaN or infinite scale is refused by `read_expert_into` on every
/// call, naming the expert and the block, and the destination keeps its fill: the check runs on
/// the source before any byte is copied, and a refused expert is never marked verified.
#[test]
fn read_expert_into_refuses_a_non_finite_scale_and_leaves_the_destination_untouched() {
    for (block, bits) in [(0, 0x7e00_u16), (4, 0x7c00), (5, 0xfc00)] {
        let (table, _) = table_with_scale(2, block, bits);
        for _ in 0..2 {
            let mut destination = vec![0xaa_u8; 108];
            let error = table
                .read_expert_into(2, &mut destination)
                .expect_err("a non-finite scale");
            assert!(error.contains("expert 2"), "{error}");
            assert!(
                error.contains(&format!("block {block} of a q4_0 weight")),
                "{error}"
            );
            assert_eq!(destination, vec![0xaa_u8; 108], "destination after refusal");
            assert!(!table.is_verified(2));
        }
    }
}

/// A byte source that records the length of every read.
#[derive(Debug)]
struct Counting {
    inner: Memory,
    reads: Mutex<Vec<usize>>,
}

impl ExpertBytes for Counting {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        self.reads.lock().unwrap().push(out.len());
        self.inner.read_at(offset, out)
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        self.inner.prefetch(spans);
    }
}

/// A good expert's first read verifies it and reads its bytes once into the staging buffer; its
/// second read goes straight to `out`, one read of the same length, and both copies equal the
/// file's bytes. The check is not repeated.
#[test]
fn a_verified_expert_is_read_once_per_call_without_checking_again() {
    let (_, memory) = table();
    let counting = Arc::new(Counting {
        inner: Memory {
            bytes: memory.bytes.clone(),
            hints: Mutex::new(Vec::new()),
        },
        reads: Mutex::new(Vec::new()),
    });
    let table = ExpertTable::new(counting.clone(), PackedWeightFormat::Q4_0, 4, 3, 64).unwrap();
    let expert = 1u64;
    let file_bytes = &memory.bytes[108..216];
    assert!(!table.is_verified(expert));

    let mut first = vec![0xaa_u8; 108];
    table.read_expert_into(expert, &mut first).unwrap();
    assert!(table.is_verified(expert), "the first read verifies");
    assert_eq!(first, file_bytes);
    assert_eq!(*counting.reads.lock().unwrap(), [108]);

    let mut second = vec![0xbb_u8; 108];
    table.read_expert_into(expert, &mut second).unwrap();
    assert_eq!(second, file_bytes);
    assert_eq!(*counting.reads.lock().unwrap(), [108, 108]);
    // The other experts are not verified by this read.
    assert!(!table.is_verified(0));
}

/// A finite expert read into a destination is copied byte for byte, and so is the expert
/// `expert()` reads.
#[test]
fn read_expert_into_copies_a_finite_expert_byte_for_byte() {
    let (table, memory) = table();
    for expert in [3u64, 0, 2] {
        let mut destination = vec![0xaa_u8; 108];
        table.read_expert_into(expert, &mut destination).unwrap();
        let start = expert as usize * 108;
        assert_eq!(destination, memory.bytes[start..start + 108]);
        assert_eq!(destination, table.expert(expert).unwrap().bytes());
    }
}
