//! Host of `magnetar:kernel-source@0.1.0` `kernel-package` Components. Such a
//! Component returns bytes and nothing else: it is linked with no import, and
//! every call runs under the configured memory, fuel and deadline limits.
//! What it returns is untrusted.

use super::*;
use crate::component::{next_component_instance_id, validate_component_artifact};
use crate::{ComponentDescriptor, ComponentDigest, ComponentInstanceId, ComponentTrustStore};
use wasmtime::component::{ComponentNamedList, ComponentType, Lift, Lower};

const SOURCE_EXPORT: &str = "magnetar:kernel-source/source@0.1.0";

#[derive(Clone, Copy, Debug, Eq, PartialEq, ComponentType, Lift)]
#[component(enum)]
#[repr(u8)]
pub enum KernelPackageAvailability {
    #[component(name = "embedded")]
    Embedded,
    #[component(name = "resolvable")]
    Resolvable,
}

#[derive(Clone, Debug, Eq, PartialEq, ComponentType, Lift)]
#[component(record)]
pub struct KernelPackageBundle {
    pub label: String,
    #[component(name = "manifest-digest")]
    pub manifest_digest: String,
    pub size: u64,
    pub availability: KernelPackageAvailability,
}

#[derive(Clone, Debug, Eq, PartialEq, ComponentType, Lift)]
#[component(variant)]
pub enum KernelPackageReadError {
    #[component(name = "unknown-bundle")]
    UnknownBundle,
    #[component(name = "out-of-range")]
    OutOfRange,
    #[component(name = "unavailable")]
    Unavailable(String),
}

/// A trusted `kernel-package` Component.
///
/// One Component instance serves every call: its store and linear memory are
/// reused across calls, so memory a call writes persists to the next call.
/// Each call is granted its own fuel and deadline, but nothing else is reset.
/// A call that fails discards the instance, and the next call instantiates
/// the Component afresh, so no memory survives a failed call.
pub struct KernelPackage {
    engine: Engine,
    component: WasmtimeComponent,
    definition: ComponentDefinitionId,
    digest: ComponentDigest,
    limits: ComponentResourceLimits,
    /// Absent after a failed call: a trapped instance cannot be entered again.
    live: Option<LiveKernelPackage>,
    // Without it the epoch deadlines never expire.
    _epoch_ticker: Arc<EpochTicker>,
}

struct LiveKernelPackage {
    id: ComponentInstanceId,
    store: Store<WasmtimeStoreState>,
    instance: WasmtimeInstance,
}

impl WasmtimeComponentEngine {
    /// Verifies the Component as `prepare_component` does, then instantiates
    /// it with an empty linker. `limits` must bound memory, fuel and time.
    pub fn load_kernel_package(
        &mut self,
        descriptor: ComponentDescriptor,
        trust_store: &ComponentTrustStore,
        limits: &ComponentResourceLimits,
    ) -> Result<KernelPackage, ComponentError> {
        let name = descriptor.metadata.name.clone();
        for (declared, limit) in [
            (limits.max_memory_bytes, "memory"),
            (limits.engine_execution_budget, "execution budget"),
            (limits.execution_deadline_millis, "execution deadline"),
        ] {
            if declared.is_none() {
                return Err(ComponentError::ResourceLimitUnsupported {
                    component: name,
                    limit,
                });
            }
        }
        let mut definition = ComponentDefinition::registered(descriptor);
        let verified = validate_component_artifact(self, &mut definition, trust_store)?;
        // The bytes compiled are the bytes whose digest was trusted.
        let component =
            WasmtimeComponent::new(&self.engine, &verified.bytes).map_err(|source| {
                ComponentError::PreparationFailed {
                    component: name,
                    message: redact_engine_message(source),
                }
            })?;
        let mut package = KernelPackage {
            engine: self.engine.clone(),
            component,
            definition: definition.id,
            digest: verified.digest,
            limits: limits.clone(),
            live: None,
            _epoch_ticker: Arc::clone(&self.epoch_ticker),
        };
        // A Component that does not link fails here rather than at first use.
        package.live = Some(package.instantiate()?);
        Ok(package)
    }
}

impl KernelPackage {
    /// The digest of the verified artifact, not anything the Component says.
    pub fn digest(&self) -> &ComponentDigest {
        &self.digest
    }

    pub fn list_bundles(&mut self) -> Result<Vec<KernelPackageBundle>, ComponentError> {
        let (bundles,) = self.call::<(), (Vec<KernelPackageBundle>,)>("list-bundles", ())?;
        Ok(bundles)
    }

    pub fn read_chunk(
        &mut self,
        manifest_digest: &str,
        offset: u64,
        max_bytes: u32,
    ) -> Result<Result<Vec<u8>, KernelPackageReadError>, ComponentError> {
        let (chunk,) = self
            .call::<(String, u64, u32), (Result<Vec<u8>, KernelPackageReadError>,)>(
                "read-chunk",
                (manifest_digest.to_owned(), offset, max_bytes),
            )?;
        Ok(chunk)
    }

    /// Grants the fuel and the deadline of one call.
    fn arm(&self, store: &mut Store<WasmtimeStoreState>) -> Result<(), ComponentError> {
        store.set_epoch_deadline(epoch_deadline_ticks(self.limits.execution_deadline_millis));
        store
            .set_fuel(self.limits.engine_execution_budget.unwrap_or_default())
            .map_err(map_engine_error)
    }

    fn instantiate(&self) -> Result<LiveKernelPackage, ComponentError> {
        // Wasmtime bounds the size of each memory and table, not their sum, so
        // there is one of each. A table may take as many bytes as the memory.
        let memory =
            usize::try_from(self.limits.max_memory_bytes.unwrap_or_default()).unwrap_or(usize::MAX);
        let limits = StoreLimitsBuilder::new()
            .instances(1)
            .memories(1)
            .memory_size(memory)
            .tables(1)
            .table_elements(memory / size_of::<usize>());
        let mut store = Store::new(
            &self.engine,
            WasmtimeStoreState {
                limits: limits.build(),
                host_calls: 0,
                pending_interruption: None,
            },
        );
        store.limiter(|state| &mut state.limits);
        store.epoch_deadline_trap();
        // What one call may have the host copy. A listing can name the same
        // bytes many times, so its size in the Component's memory is no bound.
        store.set_hostcall_fuel(memory);
        self.arm(&mut store)?;
        let instance = WasmtimeLinker::new(&self.engine)
            .instantiate(&mut store, &self.component)
            .map_err(|source| ComponentError::InstantiationFailed {
                definition: self.definition,
                message: redact_engine_message(source),
            })?;
        Ok(LiveKernelPackage {
            id: next_component_instance_id(),
            store,
            instance,
        })
    }

    fn call<Params, Results>(
        &mut self,
        name: &str,
        params: Params,
    ) -> Result<Results, ComponentError>
    where
        Params: ComponentNamedList + Lower,
        Results: ComponentNamedList + Lift,
    {
        let mut live = match self.live.take() {
            Some(live) => live,
            None => self.instantiate()?,
        };
        self.arm(&mut live.store)?;
        let unexported = || ComponentError::InvocationFailed {
            instance: live.id,
            message: format!("the Component does not export {SOURCE_EXPORT} {name}"),
        };
        let source = live
            .instance
            .get_export_index(&mut live.store, None, SOURCE_EXPORT)
            .ok_or_else(unexported)?;
        let function = live
            .instance
            .get_export_index(&mut live.store, Some(&source), name)
            .ok_or_else(unexported)?;
        let function = live
            .instance
            .get_typed_func::<Params, Results>(&mut live.store, function)
            .map_err(|source| ComponentError::InvocationFailed {
                instance: live.id,
                message: redact_engine_message(source),
            })?;
        let results = function
            .call(&mut live.store, params)
            .map_err(|source| map_call_error(source, live.id, false))?;
        self.live = Some(live);
        Ok(results)
    }
}

#[cfg(test)]
mod tests;
