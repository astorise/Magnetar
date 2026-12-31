//! What a captured pass over several sessions fills, and what a replay over
//! other stores must hold (`replay-passes-over-any-stores`), for every
//! Provider.

use std::collections::{BTreeMap, BTreeSet};

use magnetar_core::TensorResourceId;
use magnetar_kernel::KernelInvocation;

use super::row_positions;
use crate::{operator::ATTENTION_BY_ROW_LEADING_INPUTS, tensor::HostTensor};

/// The stores that the `attention-by-row` invocations of a captured pass read
/// and write, gathered as they are captured.
#[derive(Clone, Debug, Default)]
pub struct CapturedRowStores {
    /// The resources that hold the rows' positions.
    positions: BTreeSet<TensorResourceId>,
    rows: u64,
    /// Each store, with its row and its shape.
    stores: BTreeMap<TensorResourceId, (usize, Vec<u64>)>,
    /// What the other operators read and wrote.
    others: BTreeSet<TensorResourceId>,
}

/// Where a replay puts the rows of a captured pass: checked, and good for as
/// long as the Provider holds the same tensors.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedRowStores {
    /// Each captured store, with the one in its place and its shape.
    pub stores: BTreeMap<TensorResourceId, (TensorResourceId, Vec<u64>)>,
    /// How many rows the smallest store of each row holds.
    rooms: Vec<u64>,
}

impl CapturedRowStores {
    /// Adds an invocation that the Provider ran, so whose shapes are right.
    pub fn capture(&mut self, invocation: &KernelInvocation) {
        let resource = |index: usize| invocation.inputs.get(index).map(|it| &it.resource);
        let (positions, stores) = match invocation.operator.name() {
            "attention-by-row" => (
                ATTENTION_BY_ROW_LEADING_INPUTS - 1,
                ATTENTION_BY_ROW_LEADING_INPUTS,
            ),
            "rope-by-row" => (1, usize::MAX),
            _ => (usize::MAX, usize::MAX),
        };
        if let Some(positions) = resource(positions) {
            self.positions.insert(positions.id.clone());
            let rows = positions.descriptor.shape.dimensions.first();
            self.rows = rows.copied().unwrap_or_default();
        }
        for (index, input) in invocation.inputs.iter().enumerate() {
            let id = input.resource.id.clone();
            if index >= stores {
                let shape = input.resource.descriptor.shape.dimensions.clone();
                self.stores.insert(id, ((index - stores) / 2, shape));
            } else {
                self.others.insert(id);
            }
        }
        (self.others).extend(invocation.outputs.iter().map(|it| it.resource.id.clone()));
    }

    /// Checks a replay that gives the pass `inputs` and puts each second store
    /// of `stores` in the place of the first, which was captured. `held` gives
    /// the shape of a tensor the Provider holds. Says why it cannot run.
    pub fn replay_on(
        &self,
        inputs: &[(TensorResourceId, HostTensor)],
        stores: &[(TensorResourceId, TensorResourceId)],
        held: impl Fn(&TensorResourceId) -> Option<Vec<u64>>,
    ) -> Result<PlacedRowStores, String> {
        let placed = self.place(stores, held)?;
        self.positions(&placed, inputs)?;
        Ok(placed)
    }

    /// The part of [`Self::replay_on`] that only a change of the stores can
    /// undo: a Provider may keep its answer, and check the positions alone.
    pub fn place(
        &self,
        stores: &[(TensorResourceId, TensorResourceId)],
        held: impl Fn(&TensorResourceId) -> Option<Vec<u64>>,
    ) -> Result<PlacedRowStores, String> {
        if self.stores.is_empty() || self.positions.len() != 1 {
            return Err("the captured step is no pass over one row of each session".into());
        }
        let mut on: BTreeMap<_, _> = (self.stores.keys()).map(|id| (id, id)).collect();
        for (captured, store) in stores {
            let Some(in_place) = on.get_mut(captured) else {
                return Err(format!("'{captured}' is no store of the captured pass"));
            };
            *in_place = store;
        }
        let mut filled = BTreeSet::new();
        let mut placed = PlacedRowStores {
            stores: BTreeMap::new(),
            rooms: vec![u64::MAX; self.rows as usize],
        };
        for (captured, store) in on {
            let (row, shape) = &self.stores[captured];
            if self.others.contains(captured) || self.others.contains(store) {
                return Err(format!("'{store}' or '{captured}' is no store alone"));
            }
            if !filled.insert(store) {
                return Err(format!("'{store}' serves two rows"));
            }
            let Some(now) = held(store) else {
                return Err(format!("no store '{store}'"));
            };
            if now.len() != shape.len() || now[1..] != shape[1..] || now[0] > shape[0] {
                return Err(format!(
                    "'{store}' holds {now:?}, which does not fit the captured {shape:?}"
                ));
            }
            placed.rooms[*row] = placed.rooms[*row].min(now[0]);
            (placed.stores).insert(captured.clone(), (store.clone(), now));
        }
        Ok(placed)
    }

    /// Each row's position, given once in `inputs`: every store in `placed`
    /// has room for its row there.
    pub fn positions(
        &self,
        placed: &PlacedRowStores,
        inputs: &[(TensorResourceId, HostTensor)],
    ) -> Result<Vec<u64>, String> {
        let mut given = inputs.iter().filter(|(id, _)| self.positions.contains(id));
        let (Some((_, positions)), None) = (given.next(), given.next()) else {
            return Err("a replay gives the rows' positions once".into());
        };
        let positions = row_positions(positions, self.rows).map_err(|error| error.to_string())?;
        for (row, (&position, &room)) in positions.iter().zip(&placed.rooms).enumerate() {
            if position >= room {
                return Err(format!(
                    "the stores of row {row} have no room for a row at {position}"
                ));
            }
        }
        Ok(positions)
    }

    /// The row whose stores `store` is one of, if it was captured.
    pub fn row_of(&self, store: &TensorResourceId) -> Option<usize> {
        self.stores.get(store).map(|(row, _)| *row)
    }
}

#[cfg(test)]
mod tests;
