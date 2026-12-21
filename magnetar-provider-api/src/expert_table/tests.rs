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
