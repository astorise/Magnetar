//! LoRA adapters of a loaded model (`multiplex-models-and-lora-adapters`
//! F06).
//!
//! An adapter is registered once, in host memory. A session that names it
//! holds a lease on it for its whole life; the first lease puts the adapter's
//! weights beside the base model's, in one of a bounded number of slots, and
//! an idle adapter gives its slot up when another needs it. The base weights
//! are read as they are, never copied or changed, so sessions of the base
//! model and of several adapters run side by side.
//!
//! Every adapter has its own graphs ([`ComponentGraphCache::under`]), hence
//! its own plans and recordings. Its weights get new names each time they are
//! placed, so nothing prepared for an evicted copy can read a later one.

use super::engine::{AdapterGraphs, adapter_not_ready};
use super::weights::WeightMaterializationTransaction;
use super::*;
use crate::adapter::{
    AdapterArchitectureCompatibility, AdapterArtifact, AdapterBaseModelCompatibility, AdapterError,
    AdapterMethod, AdapterSetId, validate_adapter_compatibility,
};
use crate::adapter_slots::{AdapterLeaseId, AdapterSlotPoolConfig};
use crate::low_rank::LowRankWeights;
use crate::weight_storage::{WeightStorage, WeightStorageForm};

/// A LoRA adapter as its artifact publishes it.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    /// Its identity, base model, rank and scale (`alpha / rank`; no `alpha`
    /// is a scale of 1). The digest of the identity is the caller's to check:
    /// the KV and prefix keys trust it.
    pub artifact: AdapterArtifact,
    /// By the base weight's tensor name, as the model's manifest names it.
    pub weights: BTreeMap<String, LoraWeights>,
}

/// The two matrices of one adapted projection: it computes
/// `W x + scale * B (A x)`.
#[derive(Clone, Debug)]
pub struct LoraWeights {
    /// `[rank, inputs]`.
    pub a: HostTensor,
    /// `[outputs, rank]`.
    pub b: HostTensor,
}

/// The adapters registered on one loaded model.
#[derive(Default)]
pub(super) struct AdapterRegistry {
    known: BTreeMap<AdapterSetId, KnownAdapter>,
    leases: BTreeMap<InferenceSessionId, AdapterLeaseId>,
    /// How many times an adapter was placed; names each placement.
    placements: u64,
}

struct KnownAdapter {
    artifact: AdapterArtifact,
    /// By base weight: `A` and `B` as the graph reads them, `[inputs, rank]`
    /// and `[rank, outputs]`, `B` scaled.
    weights: BTreeMap<String, [HostTensor; 2]>,
    bytes: u64,
    /// The names its weights have on the Device, while they are there.
    placed: Option<BTreeSet<String>>,
}

fn refused(reason: impl std::fmt::Display) -> InferenceApiError {
    InferenceApiError::AdapterActivationFailed {
        reason: reason.to_string(),
    }
}

/// `matrix` transposed, each value times `scale`.
fn transposed(matrix: &HostTensor, scale: f32) -> Result<HostTensor, InferenceApiError> {
    let [rows, columns] = [matrix.shape[0] as usize, matrix.shape[1] as usize];
    let mut data = Vec::with_capacity(matrix.data.len());
    for column in 0..columns {
        data.extend((0..rows).map(|row| matrix.data[row * columns + column] * scale));
    }
    HostTensor::new([columns as u64, rows as u64], data).map_err(refused)
}

impl ProductionLoadedModel {
    /// Gives the model a bounded number of adapter slots. Sessions may name an
    /// adapter registered with [`Self::register_adapter`] from then on.
    /// Refused on a model split across Devices, whose plans place every weight
    /// at load.
    pub fn enable_adapters(
        &mut self,
        config: AdapterSlotPoolConfig,
    ) -> Result<(), InferenceApiError> {
        if self.graph_cache.tensor_parallel() || self.graph_cache.layer_placement().is_some() {
            return Err(InferenceApiError::Unsupported {
                reason: "adapters are not served on a model split across Devices".into(),
            });
        }
        if !provider_advertises_operator(&self.runtime, &self.provider_binding, "residual-add") {
            return Err(InferenceApiError::Unsupported {
                reason: format!(
                    "provider '{}' does not run the sum an adapter needs",
                    self.provider_binding.as_str()
                ),
            });
        }
        let base = self.adapter_base()?;
        let instance = self.instance.clone();
        self.runtime
            .model_instances_mut()
            .enable_adapter_slots(&instance, base, config)
            .map_err(refused)
    }

    /// What an adapter's base model must be to run on this one: its identity,
    /// its sizes, and as target modules the last part of the name of every
    /// weight a projection reads.
    pub fn adapter_base(&mut self) -> Result<AdapterBaseModelCompatibility, InferenceApiError> {
        let modules = self
            .adaptable_weights()?
            .keys()
            .filter_map(|name| name.rsplit('.').next().map(str::to_owned))
            .collect();
        let manifest = &self.fixture.manifest;
        let architecture = &self.fixture.config.architecture;
        Ok(AdapterBaseModelCompatibility {
            model_name: manifest.id.name.clone(),
            model_revision: manifest.id.revision.clone(),
            model_artifact: None,
            tokenizer: None,
            architecture: AdapterArchitectureCompatibility {
                family: manifest.architecture.family.clone(),
                implementation: manifest.architecture.identifier.clone(),
                hidden_size: Some(architecture.hidden_size),
                layer_count: u32::try_from(architecture.layer_count).ok(),
                position_encoding: None,
                target_modules: modules,
                supported_storage_dtypes: BTreeSet::from([
                    ModelDType::F32,
                    ModelDType::F16,
                    ModelDType::Bf16,
                ]),
                supported_compute_dtypes: BTreeSet::from([ComputeDType::Float32]),
                supported_quantization_formats: BTreeSet::new(),
            },
        })
    }

    /// The weights a plain projection of the model reads, with their
    /// `[inputs, outputs]`.
    fn adaptable_weights(&mut self) -> Result<BTreeMap<String, [u64; 2]>, InferenceApiError> {
        let graph = self.component_prefill_graphs(1)?.prefill;
        Ok(graph
            .nodes
            .values()
            .filter(|node| node.operator.name() == "matmul")
            .filter_map(|node| {
                let edge = node.inputs.get(1)?;
                let name = weight_tensor_name_from_edge(edge.as_str())?;
                match graph.edges.get(edge)?.descriptor.shape.dimensions[..] {
                    [inputs, outputs] => Some((name, [inputs, outputs])),
                    _ => None,
                }
            })
            .collect())
    }

    /// Registers `adapter` for the sessions of this model and returns the
    /// adapter set a request names it by
    /// ([`GenerationParameters::with_adapter_set`]). Checks everything a
    /// session would need of it: its base model, its targets, the shape of
    /// every matrix and that the model's graphs take it whole. Nothing goes to
    /// the Device yet.
    pub fn register_adapter(
        &mut self,
        adapter: LoraAdapter,
    ) -> Result<AdapterSetId, InferenceApiError> {
        let LoraAdapter { artifact, weights } = adapter;
        if self
            .runtime
            .model_instances()
            .adapter_slots(&self.instance)
            .is_none()
        {
            return Err(refused("the model has no adapter slots"));
        }
        let set = artifact.compatibility_key();
        if self.adapters.known.contains_key(&set) {
            return Err(refused(format!(
                "'{}' is registered",
                artifact.id.name.as_str()
            )));
        }
        if !matches!(artifact.method, AdapterMethod::Lora | AdapterMethod::Qlora) {
            return Err(AdapterError::AdapterMethodUnsupported {
                method: format!("{:?}", artifact.method),
            }
            .into());
        }
        validate_adapter_compatibility(&artifact, &self.adapter_base()?, None)?;
        let rank = u64::from(artifact.rank.unwrap_or_default());
        let scale = artifact
            .alpha
            .map_or(1.0, |alpha| alpha as f32 / rank as f32);
        if weights.is_empty() {
            return Err(refused("the adapter has no weights"));
        }
        let adaptable = self.adaptable_weights()?;
        let targeted = |name: &str| {
            let module = name.rsplit('.').next().unwrap_or(name);
            artifact.targets.iter().any(|target| target.name == module)
        };
        let mut placed_as = BTreeMap::new();
        let mut bytes = 0;
        for (name, LoraWeights { a, b }) in &weights {
            let Some([inputs, outputs]) = adaptable.get(name).copied().filter(|_| targeted(name))
            else {
                return Err(AdapterError::TargetModuleMissing {
                    target: name.clone(),
                }
                .into());
            };
            if a.shape != [rank, inputs] || b.shape != [outputs, rank] {
                return Err(AdapterError::AdapterShapeMismatch {
                    tensor: name.clone(),
                }
                .into());
            }
            bytes += std::mem::size_of_val(&a.data[..]) + std::mem::size_of_val(&b.data[..]);
            placed_as.insert(name.clone(), [transposed(a, 1.0)?, transposed(b, scale)?]);
        }
        let known = KnownAdapter {
            artifact,
            weights: placed_as,
            bytes: bytes as u64,
            placed: None,
        };
        // The graphs must take it whole, before any request depends on it.
        self.graph_cache.add_adapter(known.graphs(&set, 0));
        let trial = self
            .component_prefill_graphs(1)
            .and_then(|graphs| self.graph_cache.under(Some(&set))?.adapt_pair(graphs));
        self.graph_cache.remove_adapter(&set);
        trial?;
        self.adapters.known.insert(set.clone(), known);
        Ok(set)
    }

    /// Forgets an adapter, its weights and the prefixes registered under it.
    /// Refused while a session holds it.
    pub fn unregister_adapter(&mut self, set: &AdapterSetId) -> Result<(), InferenceApiError> {
        let known = self
            .adapters
            .known
            .get(set)
            .ok_or_else(|| adapter_not_ready(set))?;
        let id = known.artifact.id.clone();
        let slots = self.runtime.model_instances().adapter_slots(&self.instance);
        if slots.is_some_and(|slots| slots.is_resident(&id)) {
            self.runtime
                .model_instances_mut()
                .retire_adapter(&self.instance, &id)
                .map_err(refused)?;
        }
        self.remove_evicted_adapters()?;
        self.adapters.known.remove(set);
        self.clear_registered_prefixes_under(set)
    }

    /// The adapters registered on this model.
    pub fn registered_adapters(&self) -> impl Iterator<Item = &AdapterSetId> {
        self.adapters.known.keys()
    }

    /// Holds `set` for `session`, its weights on the Device. The base model
    /// needs no lease.
    pub(super) fn lease_adapter(
        &mut self,
        session: &InferenceSessionId,
        set: Option<&AdapterSetId>,
    ) -> Result<(), InferenceApiError> {
        let Some(set) = AdapterSetId::effective(set) else {
            return Ok(());
        };
        let known = self
            .adapters
            .known
            .get(set)
            .ok_or_else(|| adapter_not_ready(set))?;
        let artifact = known.artifact.id.clone();
        let lease = self
            .runtime
            .model_instances_mut()
            .attach_adapter(&self.instance, &known.artifact, known.bytes, session)
            .map_err(refused)?;
        // The slot may have been another adapter's: its weights leave first.
        let placed = self
            .remove_evicted_adapters()
            .and_then(|()| self.place_adapter(set));
        if let Err(error) = placed {
            let instances = self.runtime.model_instances_mut();
            let _ = instances.release_adapter_lease(&self.instance, lease.id);
            let _ = instances.retire_adapter(&self.instance, &artifact);
            return Err(error);
        }
        self.adapters.leases.insert(session.clone(), lease.id);
        Ok(())
    }

    /// Gives back what `session` held, once no step of it can run. Its adapter
    /// keeps its slot until another needs it.
    pub(super) fn release_adapter(&mut self, session: &InferenceSessionId) {
        if let Some(lease) = self.adapters.leases.remove(session) {
            let _ = self
                .runtime
                .model_instances_mut()
                .release_adapter_lease(&self.instance, lease);
        }
    }

    /// Puts the weights of `set` beside the base model's, unless they are
    /// there, and builds its graphs over them from now on.
    fn place_adapter(&mut self, set: &AdapterSetId) -> Result<(), InferenceApiError> {
        let Some(known) = self.adapters.known.get_mut(set) else {
            return Err(adapter_not_ready(set));
        };
        if known.placed.is_some() {
            return Ok(());
        }
        self.adapters.placements += 1;
        let placement = self.adapters.placements;
        let owner = known.artifact.id.name.as_str().to_owned();
        let mut transaction =
            WeightMaterializationTransaction::begin(&self.runtime, &self.instance)?;
        let mut names = BTreeSet::new();
        for (base, tensors) in &known.weights {
            for (name, tensor) in placed_names(placement, base).into_iter().zip(tensors) {
                let storage = WeightStorage {
                    form: WeightStorageForm::FullPrecision,
                    bytes: std::mem::size_of_val(&tensor.data[..]) as u64,
                };
                let staged = transaction.admit_and_write(
                    &mut self.runtime,
                    &self.instance,
                    &owner,
                    &name,
                    storage,
                    |executor, id| {
                        executor
                            .write_weight_tensor(id, tensor.clone())
                            .map(|()| true)
                    },
                );
                if let Err(error) = staged {
                    transaction.abort(&mut self.runtime);
                    return Err(error);
                }
                names.insert(name);
            }
        }
        transaction.publish_beside(&mut self.runtime, &self.instance)?;
        self.graph_cache.add_adapter(known.graphs(set, placement));
        known.placed = Some(names);
        Ok(())
    }

    /// Takes off the Device the weights of every adapter that lost its slot.
    fn remove_evicted_adapters(&mut self) -> Result<(), InferenceApiError> {
        let slots = self.runtime.model_instances().adapter_slots(&self.instance);
        let mut evicted = Vec::new();
        for (set, known) in &mut self.adapters.known {
            if !slots.is_some_and(|slots| slots.is_resident(&known.artifact.id))
                && let Some(names) = known.placed.take()
            {
                evicted.push((set.clone(), names));
            }
        }
        for (set, names) in evicted {
            self.graph_cache.remove_adapter(&set);
            super::weights::release_weights(&mut self.runtime, &self.instance, &names)?;
        }
        Ok(())
    }
}

/// The names of `A` and `B` beside the weight `base` in one placement.
fn placed_names(placement: u64, base: &str) -> [String; 2] {
    ["a", "b"].map(|matrix| format!("adapter.{placement}.{base}.{matrix}"))
}

impl KnownAdapter {
    /// What it adds to the model's graphs once placed.
    fn graphs(&self, set: &AdapterSetId, placement: u64) -> AdapterGraphs {
        let edge = |name: &str| TensorEdgeId::new(format!("weight.{name}"));
        AdapterGraphs {
            set: set.clone(),
            targets: self
                .weights
                .iter()
                .map(|(base, [a, _])| {
                    let [down, up] = placed_names(placement, base).map(|name| edge(&name));
                    let rank = a.shape[1];
                    (edge(base), LowRankWeights { down, up, rank })
                })
                .collect(),
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
