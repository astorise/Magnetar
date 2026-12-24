//! Graph construction from registered inference Components.

use super::*;

/// Holds the real Qwen Component's compiled artifact and its registered
/// [`GraphBuilderCapability`], built exactly once per process
/// (`qwen_real_component_runtime`) and reused across every call to
/// [`build_first_native_graphs_from_real_qwen_component`] -- compiling a
/// real (non-trivial) wasm Component is expensive (real, measured cost:
/// low seconds), while instantiating an already-compiled one and running
/// it is cheap. Without this cache, every dispatch call in
/// `execute_generation_step` -- once per generation *step*, not once per
/// generation -- would recompile the Component from scratch, which was
/// measured to take a single E2E test from milliseconds to ~28 seconds.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct QwenRealComponentRuntime {
    pub(super) manager: Mutex<ComponentManager>,
    pub(super) capability: Arc<GraphBuilderCapability>,
    pub(super) model_config_capability: Arc<ModelConfigCapability>,
    pub(super) definition: ComponentDefinitionId,
    /// Found in the prepared executable contract, not inferred from imports.
    pub(super) extend_graph_export: bool,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn qwen_real_component_runtime()
-> Result<&'static QwenRealComponentRuntime, E2eConformanceError> {
    static RUNTIME: std::sync::OnceLock<QwenRealComponentRuntime> = std::sync::OnceLock::new();
    if let Some(runtime) = RUNTIME.get() {
        return Ok(runtime);
    }
    let capability = Arc::new(GraphBuilderCapability::new());
    let model_config_capability = Arc::new(ModelConfigCapability::new());
    let mut manager = ComponentManager::with_engine(Box::new(
        crate::component_wasmtime::WasmtimeComponentEngine::new().map_err(|error| {
            E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            }
        })?,
    ));
    manager.set_resource_limits(inference_component_runtime_limits());
    manager
        .set_trust_store(ComponentTrustStore::default().trust_digest(QWEN_REAL_COMPONENT_DIGEST));
    // `1.3.0`: the checked-in real Qwen Component now also exports
    // `build-prefill-graph-segment`/`build-decode-graph-segment`
    // (`add-real-multi-device-model-instance-placement`), a purely
    // additive evolution over `1.2.0`'s `attention-bias` field (task
    // 10.5's sibling QKV bias support), itself additive over `1.1.0`'s
    // `model-config` shape, itself additive over `1.0.0`'s
    // `graph-builder`-only world. `1.5.0` (`execute-and-cache-moe-experts`)
    // adds `model-config.mixture-of-experts`, and the Component also checks
    // `rope-scaling` (`1.4.0`). The current Component also verifies the
    // checkpoint activation exposed by `1.8.0`. `1.13.0`
    // (`support-qwen38-flash-next`): Qwen3.5's hybrid decoder, through
    // `linear-attention`, `decoder-variants` and recurrent resources;
    // `1.14.0`: Qwen4-Exp's residual streams, token selection and linear
    // gate.
    // `1.20.0` (`serve-expert-popularity-from-components`) added the
    // types-only `expert-popularity` import. `1.21.0`
    // (`verify-speculative-and-mtp-generation`) added the optional
    // `build-extend-graph` export: the checked-in Component is built against
    // 1.21.0, so it imports `graph-builder`, `model-config` and
    // `expert-popularity` at that version. The Runtime authorizes those
    // imports and detects `build-extend-graph` in the prepared executable
    // contract before enabling speculative verification.
    for version in ["1.14.0", "1.20.0", "1.21.0"] {
        manager.provide_capability(
            WitInterface::new("magnetar:model-component-graph/graph-builder", version),
            capability.clone() as Arc<dyn HostCapability>,
        );
        manager.provide_capability(
            WitInterface::new("magnetar:model-component-graph/model-config", version),
            model_config_capability.clone() as Arc<dyn HostCapability>,
        );
    }
    for version in ["1.20.0", "1.21.0"] {
        manager.provide_interface(WitInterface::new(
            "magnetar:model-component-graph/expert-popularity",
            version,
        ));
    }
    let definition = manager
        .prepare_pushed_package(qwen_real_component_package()?)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    let extend_graph_export =
        prepared_component_exports_root_function(&manager, definition, "build-extend-graph")?;
    // `OnceLock::set` losing a race is not an error here: the losing
    // thread's freshly-built `manager`/`capability` are simply dropped,
    // and every caller (winner and losers alike) reads back through
    // `RUNTIME.get()` afterwards, so they all observe the same instance.
    let _ = RUNTIME.set(QwenRealComponentRuntime {
        manager: Mutex::new(manager),
        capability,
        model_config_capability,
        definition,
        extend_graph_export,
    });
    Ok(RUNTIME.get().expect("just set or set by a racing caller"))
}

/// Test-oracle only (`reach-architecture-freeze-1` task 12.4): the checked-in
/// real Qwen Component binary, embedded for test fixtures. Production never
/// reads this -- see the `not(test)` branch of [`qwen_real_component_package`]
/// below.
#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine",
    test
))]
pub(super) const QWEN_REAL_COMPONENT_BYTES: &[u8] =
    include_bytes!("../../fixtures/components/qwen-real.component.wasm");

#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine",
    test
))]
pub(super) const QWEN_REAL_COMPONENT_MANIFEST_BYTES: &[u8] =
    include_bytes!("../../fixtures/components/qwen-real.component.wasm.magnetar-component.yaml");

/// The previous real Qwen build, retained so contract-1.20 history-prefill
/// tests keep exercising 1.20 rather than silently moving to the 1.21 fixture.
#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine",
    test
))]
pub(super) const QWEN_1_20_COMPONENT_BYTES: &[u8] =
    include_bytes!("../../fixtures/components/qwen-1.20.0.component.wasm");

#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine",
    test
))]
pub(super) const QWEN_1_20_COMPONENT_MANIFEST_BYTES: &[u8] =
    include_bytes!("../../fixtures/components/qwen-1.20.0.component.wasm.magnetar-component.yaml");

#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine",
    test
))]
pub(super) fn qwen_real_component_package() -> Result<ComponentArtifactPackage, E2eConformanceError>
{
    Ok(ComponentArtifactPackage::new(
        QWEN_REAL_COMPONENT_BYTES.to_vec(),
        QWEN_REAL_COMPONENT_MANIFEST_BYTES.to_vec(),
        ComponentDigest::parse("sha256", QWEN_REAL_COMPONENT_DIGEST),
        ComponentDistributionSource::new(
            ComponentDistributionSourceKind::DevelopmentFixture,
            QWEN_REAL_COMPONENT_NAME,
        ),
    ))
}

// ---------------------------------------------------------------------------
// Generic, multi-Component runtime registry
// (`wire-generic-inference-component-runtime`)
// ---------------------------------------------------------------------------
//
// `qwen_real_component_runtime` above is a single, process-wide, hardcoded-
// digest slot: exactly one Component can ever be cached, and only a
// Component whose bytes hash to the one baked-in `QWEN_REAL_COMPONENT_DIGEST`
// constant is ever accepted, regardless of what a caller (e.g. an embedder
// like `magnetar-inference-component` acting on Tachyon's behalf) actually
// registers via `register_qwen_component_artifact`. That is deliberately
// left untouched here -- it is the CLI's own `"qwen-test"` self-test/demo
// alias, and a large existing test suite depends on its exact singleton
// timing and caching behavior.
//
// This section is the generic replacement an external embedder should use
// instead: an arbitrary number of distinct Components can be registered
// concurrently, each keyed by its own REAL digest (computed from its actual
// bytes via `ComponentDigest::sha256`, never a caller-supplied claim taken
// on faith), and trust is evaluated against a caller-supplied
// `ComponentTrustStore` -- never a hardcoded constant. Graph production
// itself (`build_first_native_graphs_with_runtime`) is unchanged and shared
// with the Qwen singleton path: nothing about building a graph from a
// Component was ever Qwen-specific, only *which* compiled Component and
// *whose* trust decision gated using it.

/// One caller-registered Component's compiled artifact and its registered
/// [`GraphBuilderCapability`]/[`ModelConfigCapability`], analogous to
/// [`QwenRealComponentRuntime`] but keyed by real digest in
/// [`register_inference_component_artifact`]'s registry rather than being a
/// single global slot.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) struct RegisteredComponentRuntime {
    pub(super) manager: Mutex<ComponentManager>,
    pub(super) capability: Arc<GraphBuilderCapability>,
    pub(super) model_config_capability: Arc<ModelConfigCapability>,
    pub(super) definition: ComponentDefinitionId,
    /// Whether the prepared executable contract exports the root function
    /// `build-extend-graph`; import versions and manifest exports are not used.
    pub(super) extend_graph_export: bool,
    /// Captured from the manifest whose imports were validated against the
    /// prepared artifact, not from a later registration of the same bytes.
    pub(super) history_prefill_contract: bool,
    /// Whether the validated imports name the types-only `expert-popularity`
    /// interface at `1.20.0` or later: a Component compiled against that
    /// contract exports `expert-priors`, one compiled against an earlier
    /// contract does not and is never asked.
    pub(super) expert_priors_contract: bool,
    /// The invocations of `expert-priors` since registration
    /// ([`registered_component_expert_priors_invocations`]).
    pub(super) expert_priors_invocations: std::sync::atomic::AtomicU64,
    /// This Component's own declared [`ComponentManifest::
    /// supported_architecture_families`] (astorise/Magnetar#83 steps 6-7),
    /// captured at registration time so a later caller holding only this
    /// Component's `ComponentDigest` (e.g. [`ProductionLoadedModel::
    /// load_with_component`]) can look up what it declares without
    /// threading the manifest itself through every intermediate call.
    pub(super) supported_architecture_families: BTreeSet<String>,
    /// This Component's own declared [`ComponentManifest::
    /// supported_artifact_formats`] (astorise/Magnetar#75), captured at
    /// registration time for the same reason
    /// `supported_architecture_families` is: [`ProductionLoadedModel::
    /// load_with_component`] needs it to reject an incompatible Artifact
    /// bundle format without re-parsing this Component's manifest.
    pub(super) supported_artifact_formats: BTreeSet<String>,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) static REGISTERED_COMPONENT_RUNTIMES: std::sync::OnceLock<
    Mutex<BTreeMap<String, Arc<RegisteredComponentRuntime>>>,
> = std::sync::OnceLock::new();

/// [`register_inference_component_artifact`]'s return value: the registered
/// Component's real digest, plus the already-validated [`ComponentManifest`]
/// parsed from `manifest_bytes` (astorise/Magnetar#83 steps 6-7). Carrying
/// the manifest out here means a caller that needs to know what this
/// specific Component declares -- most importantly
/// [`ComponentManifest::supported_architecture_families`] -- never needs a
/// second, independent YAML parse of bytes this function already parsed and
/// validated once.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[derive(Debug)]
pub struct RegisteredInferenceComponent {
    pub digest: ComponentDigest,
    pub manifest: ComponentManifest,
}

/// Whether `version` (`major.minor.patch`) is at least `minimum`. A version
/// that does not parse is never at least anything.
fn version_is_at_least(version: &str, minimum: [u64; 3]) -> bool {
    let mut parts = version.split('.').map(|part| part.parse::<u64>());
    match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor)), Some(Ok(patch)), None) => {
            [major, minor, patch] >= minimum
        }
        _ => false,
    }
}

/// Whether an executable contract exports `operation` as a root function.
/// Root exports have no interface version; an interface with the same name or
/// a manifest/import declaration is not evidence that the function exists.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn contract_exports_root_function(contract: &ComponentContract, operation: &str) -> bool {
    contract.exports.iter().any(|export| {
        export.interface.name == operation
            && export.interface.version.is_empty()
            && export.shape == ComponentInterfaceShape::Function
    })
}

/// Reads the contract the Engine inspected while preparing the Component.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn prepared_component_exports_root_function(
    manager: &ComponentManager,
    definition: ComponentDefinitionId,
    operation: &str,
) -> Result<bool, E2eConformanceError> {
    let contract = manager.prepared_contract(definition).ok_or_else(|| {
        E2eConformanceError::ModelComponentFailed {
            reason: format!("prepared Component {definition:?} has no executable contract"),
        }
    })?;
    Ok(contract_exports_root_function(contract, operation))
}

/// Registers an arbitrary Component artifact for generic first-native graph
/// production, trusted against `trust` (the caller's own
/// [`ComponentTrustStore`], never a hardcoded digest) rather than the single
/// `QWEN_REAL_COMPONENT_DIGEST` constant [`register_qwen_component_artifact`]
/// always uses. The returned [`RegisteredInferenceComponent::digest`] is
/// computed from `component_bytes` themselves (`ComponentDigest::sha256`) --
/// never a caller-supplied claim -- and doubles as the handle
/// [`build_first_native_graphs_from_named_component`] looks the registered
/// runtime back up by, so a caller never needs to invent or track its own
/// separate identifier for "the Component I just registered."
///
/// Idempotent per digest for *compilation*, like
/// [`register_qwen_component_artifact`]: a second registration of bytes that
/// hash to a digest already present in the registry never recompiles the
/// Component, so a caller can register unconditionally on every load rather
/// than tracking its own "have I already registered this one" state.
/// Distinct Components (distinct digests) coexist in the registry
/// simultaneously -- unlike the Qwen singleton, this is not a "last one
/// wins" slot.
///
/// Never idempotent for *authorization*, though (#71): reusing an already-
/// compiled runtime is a cache concern, not a trust one, so `trust` -- this
/// specific call's own [`ComponentTrustStore`] -- is evaluated against
/// `manifest_bytes` on every call, cache hit included. A digest some earlier
/// caller's trust store authorized is not thereby authorized for a later
/// caller whose own trust store does not.
///
/// Fails closed, exactly like every other Component loading path in this
/// crate: untrusted bytes (`trust` does not trust this digest) or a
/// manifest whose own embedded digest does not match the real bytes are
/// rejected before anything is returned, whether this call ends up
/// compiling the Component fresh (via
/// [`ComponentManager::prepare_pushed_package`]) or reusing an
/// already-registered one.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn register_inference_component_artifact(
    component_bytes: Vec<u8>,
    manifest_bytes: Vec<u8>,
    trust: &ComponentTrustStore,
) -> Result<RegisteredInferenceComponent, E2eConformanceError> {
    let digest = ComponentDigest::sha256(&component_bytes);
    // astorise/Magnetar#83 steps 6-7: parsed once here, shared by both
    // branches below, instead of only the cache-hit branch re-parsing it --
    // this is the one and only place `manifest_bytes` is interpreted, so a
    // caller (e.g. `inference-components`) never needs its own independent
    // YAML parse of the same bytes to learn what this Component declares
    // (`ComponentManifest::supported_architecture_families` included).
    let manifest = ComponentManifest::from_yaml_bytes(
        &manifest_bytes,
        std::path::Path::new("<registered-component-manifest>"),
    )
    .map_err(|error| E2eConformanceError::ModelComponentFailed {
        reason: error.to_string(),
    })?;
    if manifest.digest != digest {
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "manifest-declared digest does not match received bytes".into(),
        });
    }
    let registry = REGISTERED_COMPONENT_RUNTIMES.get_or_init(|| Mutex::new(BTreeMap::new()));
    let already_registered = {
        let existing = registry.lock().unwrap();
        existing.contains_key(&digest.value)
    };
    if already_registered {
        // #71: the compiled runtime is reused (that is the whole point of
        // the cache), but *this* caller's own `trust` must still authorize
        // `digest` on every call -- a digest another, earlier caller
        // authorized is not thereby authorized for everyone. Re-runs the
        // same trust decision `validate_component_artifact` applies on a
        // fresh registration, so a cache hit can never skip the
        // authorization a cache miss would have enforced.
        let trust_decision = trust.evaluate(&manifest, &digest);
        if trust_decision.status != ComponentTrustStatus::Trusted {
            return Err(E2eConformanceError::ModelComponentFailed {
                reason: trust_decision.reason,
            });
        }
        return Ok(RegisteredInferenceComponent { digest, manifest });
    }
    let capability = Arc::new(GraphBuilderCapability::new());
    let model_config_capability = Arc::new(ModelConfigCapability::new());
    let mut manager = ComponentManager::with_engine(Box::new(
        crate::component_wasmtime::WasmtimeComponentEngine::new().map_err(|error| {
            E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            }
        })?,
    ));
    manager.set_resource_limits(inference_component_runtime_limits());
    manager.set_trust_store(trust.clone());
    // This generic registry serves distinct, independently-compiled
    // Components concurrently (Llama and the synthetic-minimal test fixture
    // remain compiled against `1.2.0`, since the `1.3.0` bump
    // (`add-real-multi-device-model-instance-placement`) only added new
    // world exports neither of them needs -- see `model-component-graph.wit`
    // 1.3.0's doc comment). A compiled Component's real executable imports
    // are checked against its manifest's declared version, so the host must
    // keep authorizing `1.2.0` alongside `1.3.0` here, not merely replace
    // one with the other, or every still-`1.2.0`-compiled Component fails
    // `UnauthorizedImport`/`CapabilityVersionMismatch`.
    // `1.6.0` (`add-layer-layout-model-config`) adds `model-config`'s
    // `layer-layout` and `options`; Components compiled against an earlier
    // version keep linking.
    // `1.7.0` (`express-latent-attention-forms`) adds latent attention,
    // mixed expert layers, expert routing and the YaRN RoPE case.
    // `1.13.0` (`support-qwen38-flash-next`) adds `linear-attention` and
    // `decoder-variants`; `1.14.0` adds `hyper-connections`,
    // `ngram-embeddings`, `token-selection` and `linear-attention-gate`;
    // `1.15.0` adds an explicit ordered Mamba-2 hybrid configuration;
    // `1.16.0` adds Runtime-bound copy-based KV history tensors.
    // `1.17.0` adds finite-window copy-based histories.
    // `1.18.0` adds explicit geodesic hybrid configuration.
    // `1.19.0` adds history-aware prefill exports.
    // `1.20.0` adds the optional `expert-priors` export and the types-only
    // `expert-popularity` interface it returns.
    // `1.21.0` (`verify-speculative-and-mtp-generation`) adds the optional
    // `build-extend-graph` world export. The Runtime authorizes the version
    // and detects that root export in the prepared executable contract.
    for version in [
        "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0", "1.8.0", "1.9.0", "1.10.0", "1.11.0",
        "1.12.0", "1.13.0", "1.14.0", "1.15.0", "1.16.0", "1.17.0", "1.18.0", "1.19.0", "1.20.0",
        "1.21.0",
    ] {
        manager.provide_capability(
            WitInterface::new("magnetar:model-component-graph/graph-builder", version),
            capability.clone() as Arc<dyn HostCapability>,
        );
        manager.provide_capability(
            WitInterface::new("magnetar:model-component-graph/model-config", version),
            model_config_capability.clone() as Arc<dyn HostCapability>,
        );
    }
    // A types-only interface has no function to serve, so it is declared
    // provided (and so authorized) without a capability behind it, at every
    // version a Component may import it at (`1.20.0` introduced it;
    // `1.21.0` keeps it unchanged).
    for version in ["1.20.0", "1.21.0"] {
        manager.provide_interface(WitInterface::new(
            "magnetar:model-component-graph/expert-popularity",
            version,
        ));
    }
    let package = ComponentArtifactPackage::new(
        component_bytes,
        manifest_bytes,
        digest.clone(),
        ComponentDistributionSource::new(
            ComponentDistributionSourceKind::ClientProvided,
            format!("component:{}", digest.value),
        ),
    );
    let definition = manager.prepare_pushed_package(package).map_err(|error| {
        E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        }
    })?;
    let extend_graph_export =
        prepared_component_exports_root_function(&manager, definition, "build-extend-graph")?;
    let history_prefill_contract = ["graph-builder", "model-config"].iter().all(|interface| {
        let name = format!("magnetar:model-component-graph/{interface}");
        manifest
            .imports
            .iter()
            .any(|import| import.name == name && version_is_at_least(&import.version, [1, 19, 0]))
    });
    let expert_priors_contract = manifest.imports.iter().any(|import| {
        import.name == "magnetar:model-component-graph/expert-popularity"
            && version_is_at_least(&import.version, [1, 20, 0])
    });
    let mut registry = registry.lock().unwrap();
    // A racing caller may have finished registering the same digest first
    // while this thread was compiling -- keep whichever won, exactly like
    // `qwen_real_component_runtime`'s own `OnceLock::set` race handling.
    registry.entry(digest.value.clone()).or_insert_with(|| {
        Arc::new(RegisteredComponentRuntime {
            manager: Mutex::new(manager),
            capability,
            model_config_capability,
            definition,
            extend_graph_export,
            history_prefill_contract,
            expert_priors_contract,
            expert_priors_invocations: std::sync::atomic::AtomicU64::new(0),
            supported_architecture_families: manifest.supported_architecture_families.clone(),
            supported_artifact_formats: manifest.supported_artifact_formats.clone(),
        })
    });
    Ok(RegisteredInferenceComponent { digest, manifest })
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn named_component_runtime(
    digest: &ComponentDigest,
) -> Result<Arc<RegisteredComponentRuntime>, E2eConformanceError> {
    REGISTERED_COMPONENT_RUNTIMES
        .get()
        .and_then(|registry| registry.lock().unwrap().get(&digest.value).cloned())
        .ok_or_else(|| E2eConformanceError::ModelComponentFailed {
            reason: format!(
                "no Component is registered for digest '{}'; call \
                 register_inference_component_artifact first",
                digest.value
            ),
        })
}

/// Whether a registered Component's validated imports target the 1.19
/// history-prefill contract. This is a capability selection hint, not proof
/// that its exports or generated graphs are correct: an invocation failure
/// must still be reported, not silently treated as an older Component.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn registered_component_targets_history_prefill_contract(
    digest: &ComponentDigest,
) -> Result<bool, E2eConformanceError> {
    Ok(named_component_runtime(digest)?.history_prefill_contract)
}

/// Whether the registered Component's prepared executable contract exports
/// `build-extend-graph`. This is an export-presence check only; invoking the
/// export and executing its graph remain separate, fail-closed steps.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn registered_component_exports_extend_graph(
    digest: &ComponentDigest,
) -> Result<bool, E2eConformanceError> {
    Ok(named_component_runtime(digest)?.extend_graph_export)
}

/// The same executable-export check for the digest-locked Qwen singleton.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn qwen_real_component_exports_extend_graph() -> Result<bool, E2eConformanceError> {
    Ok(qwen_real_component_runtime()?.extend_graph_export)
}

/// [`build_first_native_graphs_from_real_qwen_component`]'s generic
/// counterpart: builds prefill/decode graphs from whichever Component
/// [`register_inference_component_artifact`] registered under `digest`,
/// instead of the single hardcoded Qwen singleton.
///
/// Takes the generic, WIT-facing [`ModelArchitectureConfig`] directly (#73 /
/// Tachyon integration audit MAG-02), not [`FirstNativeModelConfig`] -- a caller whose
/// own config is Qwen-shaped converts once via
/// `architecture_config_from_first_native_model_config` before calling, exactly like
/// `build_first_native_graphs_for_config` (the Qwen-singleton path) now
/// does internally; a caller for any other architecture never needs a
/// `FirstNativeModelConfig` to exist at all. See
/// `build_first_native_graphs_from_named_component_serves_a_real_second_
/// architecture_family` for the proof that an independently-compiled,
/// non-Qwen Component (real Llama) drives this exact entry point correctly.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_graphs_from_named_component(
    digest: &ComponentDigest,
    config: &ModelArchitectureConfig,
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    let runtime = named_component_runtime(digest)?;
    build_first_native_graphs_with_runtime(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        config,
        weight_shapes_for_architecture_config(config),
        identity,
        prompt_token_count,
    )
}

/// [`build_first_native_graphs_from_named_component`] for a loaded Model
/// Artifact: the graph-builder offers the actual tensor inventory and its
/// declared shapes (`weight_shapes_for_artifact`), so missing or mismatched
/// weights cannot be hidden by inferred baseline-decoder shapes.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_graphs_from_named_component_for_artifact(
    digest: &ComponentDigest,
    config: &ModelArchitectureConfig,
    tensors: &[ModelTensorMetadata],
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    build_first_native_graphs_from_named_component_for_artifact_at_decode_position(
        digest,
        config,
        tensors,
        identity,
        prompt_token_count,
        prompt_token_count.max(1),
    )
}

/// Builds the prompt graph and a decode graph for a particular committed
/// history length. The caller must prepare a new plan for the resulting
/// decode graph; this function does not replace or execute a published plan.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_graphs_from_named_component_for_artifact_at_decode_position(
    digest: &ComponentDigest,
    config: &ModelArchitectureConfig,
    tensors: &[ModelTensorMetadata],
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
    cached_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    let runtime = named_component_runtime(digest)?;
    build_first_native_graphs_with_runtime_at_decode_position(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        config,
        weight_shapes_for_artifact(config, tensors),
        identity,
        prompt_token_count,
        cached_token_count,
    )
}

/// Inputs for building a prefill graph at a committed token boundary. Weight
/// shapes must come from the caller's validated graph-facing tensor inventory.
/// This request builds a graph only; it does not bind or commit session state.
#[derive(Clone, Debug)]
pub struct FirstNativeHistoryPrefillGraphRequest<'a> {
    pub architecture: &'a ModelArchitectureConfig,
    pub weight_shapes: &'a BTreeMap<String, Vec<u64>>,
    pub identity: &'a ModelComponentIdentity,
    pub sequence_length: u64,
    pub cached_token_count: u64,
    /// Validated context limit of the active Model Instance.
    pub max_positions: u64,
    pub segment: Option<(u32, u32)>,
}

/// Build and validate an explicit history-aware prefill graph from a trusted,
/// registered 1.19 Component. Earlier Components or trapped/malformed exports
/// return an error; callers must not treat a failed invocation as a fallback.
/// The execution path must separately bind compatible committed history and
/// recurrent state, and commit their updates together.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_history_prefill_graph_from_named_component(
    digest: &ComponentDigest,
    request: &FirstNativeHistoryPrefillGraphRequest<'_>,
) -> Result<ExecutionGraph, E2eConformanceError> {
    let invalid = |reason: &str| E2eConformanceError::ModelComponentFailed {
        reason: reason.into(),
    };
    request
        .architecture
        .validate()
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: format!("invalid model architecture configuration: {error}"),
        })?;
    let end_position = request
        .cached_token_count
        .checked_add(request.sequence_length)
        .filter(|_| request.sequence_length > 0)
        .ok_or_else(|| invalid("history prefill length is zero or its position overflows"))?;
    if request.max_positions == 0
        || end_position > request.max_positions
        || request
            .architecture
            .decoder_extensions
            .geodesic_hybrid
            .as_ref()
            .is_some_and(|hybrid| end_position > hybrid.max_positions)
    {
        return Err(invalid(
            "history prefill exceeds the model's position limit",
        ));
    }
    let length = i64::try_from(request.sequence_length)
        .map_err(|_| invalid("history prefill length exceeds the Component argument limit"))?;
    let position = i64::try_from(request.cached_token_count)
        .map_err(|_| invalid("history prefill position exceeds the Component argument limit"))?;
    let layers = request.architecture.num_hidden_layers;
    let (start, end) = request.segment.unwrap_or((0, layers));
    if start > end || end > layers {
        return Err(invalid(
            "history prefill segment is outside the model's layer range",
        ));
    }

    let runtime = named_component_runtime(digest)?;
    let mut manager = runtime.manager.lock().unwrap();
    let instance = manager
        .instantiate_prepared_component(runtime.definition)
        .map_err(|error| invalid(&error.to_string()))?;
    let Some(key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(invalid("component instance has no engine key"));
    };
    let result = (|| {
        runtime
            .model_config_capability
            .bind_config(&key, request.architecture.clone());
        let kv_namespace = first_native_component_kv_namespace(request.identity);
        let compatibility_key =
            first_native_component_compatibility_key(request.identity, &kv_namespace);
        runtime.capability.prepare_session(
            &key,
            SessionContext {
                component_id: request.identity.id.as_str().to_string(),
                compatibility_key,
                kv_namespace,
                weight_shapes: request.weight_shapes.clone(),
                output_edge_name: "logits".into(),
            },
        );
        if !runtime.capability.expect_graph_bounds(
            &key,
            ExecutionGraphPhase::Prefill,
            request.sequence_length,
            request.cached_token_count,
        ) {
            return Err(invalid(
                "could not bind the requested history prefill bounds",
            ));
        }
        runtime.capability.set_node_attribute_defaults(
            &key,
            checkpoint_node_attributes(&request.architecture.decoder_extensions),
        );
        let operation = if request.segment.is_some() {
            "build-prefill-graph-segment-with-history"
        } else {
            "build-prefill-graph-with-history"
        };
        let mut arguments = vec![ComponentValue::S64(length), ComponentValue::S64(position)];
        if request.segment.is_some() {
            arguments.extend([ComponentValue::U32(start), ComponentValue::U32(end)]);
        }
        let result = manager
            .invoke(
                ComponentInvocation::new(
                    instance,
                    WitInterface::new(
                        "magnetar:model-component-graph/model-component-graph-producer",
                        "1.0.0",
                    ),
                    operation,
                )
                .with_arguments(arguments),
            )
            .map_err(|error| invalid(&error.to_string()))?;
        let handle = expect_single_string_invocation_result(&result, operation)?;
        let graph = runtime
            .capability
            .take_graph(&key, &handle)
            .ok_or_else(|| invalid("history prefill handle did not resolve to a finished graph"))?;
        require_declared_features_read(&runtime.model_config_capability, &key, operation)?;
        validate_first_scope_graph(&graph)?;
        validate_segment_recurrent_scope(&graph, ExecutionGraphPhase::Prefill, start, end)?;
        validate_rope_frequency_scaling(&graph, request.architecture)?;
        graph
            .validate(&initial_operator_catalog())
            .map_err(|error| invalid(&error.to_string()))?;
        super::history_decode_planning::validate_history_prefill_graph(
            &graph,
            request.cached_token_count,
            request.sequence_length,
        )
        .map_err(|error| invalid(&error.to_string()))?;
        let (input, expected_input) = if start == 0 {
            ("input.token_ids", vec![request.sequence_length])
        } else {
            (
                "input.hidden_states_in",
                vec![request.sequence_length, request.architecture.hidden_size],
            )
        };
        let output_width = if end == layers {
            request.architecture.vocab_size
        } else {
            request.architecture.hidden_size
        };
        if graph
            .edges
            .get(&TensorEdgeId::new(input))
            .is_none_or(|edge| edge.descriptor.shape.dimensions != expected_input)
            || graph
                .edges
                .get(&TensorEdgeId::new("logits"))
                .is_none_or(|edge| {
                    edge.descriptor.shape.dimensions != [request.sequence_length, output_width]
                })
        {
            return Err(invalid(
                "history prefill graph has incompatible boundary tensor shapes",
            ));
        }
        Ok(graph)
    })();
    runtime.capability.clear_session(&key);
    runtime.model_config_capability.clear_config(&key);
    let _ = manager.destroy_instance(instance);
    result
}

/// Inputs for building one multi-token decode graph at a committed boundary.
/// Weight shapes must come from the caller's validated graph-facing tensor
/// inventory. This builds and validates a graph only; it binds no session
/// state and commits no KV rows.
#[derive(Clone, Debug)]
pub struct FirstNativeExtendGraphRequest<'a> {
    pub architecture: &'a ModelArchitectureConfig,
    pub weight_shapes: &'a BTreeMap<String, Vec<u64>>,
    pub identity: &'a ModelComponentIdentity,
    pub cached_token_count: u64,
    pub sequence_length: u64,
    /// Validated context limit of the active Model Instance.
    pub max_positions: u64,
}

/// Builds a `build-extend-graph(cached, length)` graph from a trusted,
/// registered Component. An absent export, a trap or a malformed graph is an
/// error, never a silent downgrade to another graph recipe.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_extend_graph_from_named_component(
    digest: &ComponentDigest,
    request: &FirstNativeExtendGraphRequest<'_>,
) -> Result<ExecutionGraph, E2eConformanceError> {
    let runtime = named_component_runtime(digest)?;
    build_first_native_extend_graph_with_runtime(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        request.architecture,
        request.weight_shapes.clone(),
        request.identity,
        request.cached_token_count,
        request.sequence_length,
        request.max_positions,
    )
}

/// Builds a multi-row extend graph from the same digest-locked real Qwen
/// Component as [`build_first_native_graphs_from_real_qwen_component`].
/// External Provider-qualification crates use this to execute the Component's
/// own graph against populated KV history; no Rust-synthesized graph recipe is
/// substituted.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_extend_graph_from_real_qwen_component(
    fixture: &E2eFixture,
    cached_token_count: u64,
    sequence_length: u64,
) -> Result<ExecutionGraph, E2eConformanceError> {
    build_first_native_extend_graph_for_config(
        &fixture.config,
        &fixture.identity,
        cached_token_count,
        sequence_length,
    )
}

/// [`build_first_native_extend_graph_from_named_component`] for the
/// digest-locked Qwen singleton, using the same inferred weight inventory as
/// its ordinary prefill/decode graph path.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn build_first_native_extend_graph_for_config(
    config: &FirstNativeModelConfig,
    identity: &ModelComponentIdentity,
    cached_token_count: u64,
    sequence_length: u64,
) -> Result<ExecutionGraph, E2eConformanceError> {
    let runtime = qwen_real_component_runtime()?;
    let architecture = architecture_config_from_first_native_model_config(config);
    build_first_native_extend_graph_with_runtime(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        &architecture,
        weight_shapes_for_architecture_config(&architecture),
        identity,
        cached_token_count,
        sequence_length,
        config.architecture.context_length,
    )
}

/// Shared implementation for the generic registry and the Qwen singleton.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[allow(clippy::too_many_arguments)]
fn build_first_native_extend_graph_with_runtime(
    manager: &Mutex<ComponentManager>,
    capability: &GraphBuilderCapability,
    model_config_capability: &ModelConfigCapability,
    definition: ComponentDefinitionId,
    config: &ModelArchitectureConfig,
    weight_shapes: BTreeMap<String, Vec<u64>>,
    identity: &ModelComponentIdentity,
    cached_token_count: u64,
    sequence_length: u64,
    max_positions: u64,
) -> Result<ExecutionGraph, E2eConformanceError> {
    let invalid = |reason: &str| E2eConformanceError::ModelComponentFailed {
        reason: reason.into(),
    };
    config
        .validate()
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: format!("invalid model architecture configuration: {error}"),
        })?;
    let end_position = cached_token_count
        .checked_add(sequence_length)
        .filter(|_| sequence_length > 0)
        .ok_or_else(|| invalid("extend length is zero or its position overflows"))?;
    if max_positions == 0
        || end_position > max_positions
        || config
            .decoder_extensions
            .geodesic_hybrid
            .as_ref()
            .is_some_and(|hybrid| end_position > hybrid.max_positions)
    {
        return Err(invalid("extend graph exceeds the model's position limit"));
    }
    let cached_argument = i64::try_from(cached_token_count)
        .map_err(|_| invalid("extend position exceeds the Component argument limit"))?;
    let length_argument = i64::try_from(sequence_length)
        .map_err(|_| invalid("extend length exceeds the Component argument limit"))?;

    let mut manager = manager.lock().unwrap();
    let instance = manager
        .instantiate_prepared_component(definition)
        .map_err(|error| invalid(&error.to_string()))?;
    let Some(engine_key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(invalid("component instance has no engine key"));
    };
    let result = (|| {
        model_config_capability.bind_config(&engine_key, config.clone());
        let kv_namespace = first_native_component_kv_namespace(identity);
        let compatibility_key = first_native_component_compatibility_key(identity, &kv_namespace);
        capability.prepare_session(
            &engine_key,
            SessionContext {
                component_id: identity.id.as_str().to_string(),
                compatibility_key,
                kv_namespace,
                weight_shapes,
                output_edge_name: "logits".into(),
            },
        );
        capability.set_node_attribute_defaults(
            &engine_key,
            checkpoint_node_attributes(&config.decoder_extensions),
        );
        if !capability.expect_graph_bounds(
            &engine_key,
            ExecutionGraphPhase::Decode,
            sequence_length,
            cached_token_count,
        ) {
            return Err(invalid("could not bind the requested extend-graph bounds"));
        }
        let operation = "build-extend-graph";
        let invocation = manager
            .invoke(
                ComponentInvocation::new(
                    instance,
                    WitInterface::new(
                        "magnetar:model-component-graph/model-component-graph-producer",
                        "1.0.0",
                    ),
                    operation,
                )
                .with_arguments(vec![
                    ComponentValue::S64(cached_argument),
                    ComponentValue::S64(length_argument),
                ]),
            )
            .map_err(|error| invalid(&error.to_string()))?;
        let handle = expect_single_string_invocation_result(&invocation, operation)?;
        let graph = capability
            .take_graph(&engine_key, &handle)
            .ok_or_else(|| invalid("extend-graph handle did not resolve to a finished graph"))?;
        require_declared_features_read(model_config_capability, &engine_key, operation)?;
        validate_first_scope_graph(&graph).map_err(|error| invalid(&error.to_string()))?;
        graph
            .validate(&initial_operator_catalog())
            .map_err(|error| invalid(&error.to_string()))?;
        validate_rope_frequency_scaling(&graph, config)
            .map_err(|error| invalid(&error.to_string()))?;
        validate_extend_graph_boundary(&graph, config, cached_token_count, sequence_length)?;
        Ok(graph)
    })();
    capability.clear_session(&engine_key);
    model_config_capability.clear_config(&engine_key);
    let _ = manager.destroy_instance(instance);
    result
}

/// Validates the executable boundary the verify path relies on. Causal
/// multi-row attention itself is proved by execution against target-only
/// decoding; metadata alone cannot establish that semantics.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn validate_extend_graph_boundary(
    graph: &ExecutionGraph,
    config: &ModelArchitectureConfig,
    cached_token_count: u64,
    sequence_length: u64,
) -> Result<(), E2eConformanceError> {
    let invalid = |reason: &str| E2eConformanceError::ModelComponentFailed {
        reason: format!("invalid extend graph at cached position {cached_token_count}: {reason}"),
    };
    if graph.phase != ExecutionGraphPhase::Decode {
        return Err(invalid("wrong graph phase"));
    }
    if super::kv_history_inputs::has_history_inputs(graph) {
        return Err(invalid(
            "copy-based history inputs are not an in-place extend",
        ));
    }
    if graph
        .edges
        .get(&TensorEdgeId::new("input.token_ids"))
        .is_none_or(|edge| edge.descriptor.shape.dimensions != [sequence_length])
        || graph
            .edges
            .get(&TensorEdgeId::new("logits"))
            .is_none_or(|edge| {
                edge.descriptor.shape.dimensions != [sequence_length, config.vocab_size]
            })
    {
        return Err(invalid("incompatible token or logits boundary shape"));
    }
    let mut append_edges = 0usize;
    for edge in graph.edges.values() {
        let Some(kv) = &edge.kv_cache else {
            continue;
        };
        if kv.behavior == GraphKvCacheBehavior::Append {
            append_edges += 1;
            if edge.descriptor.shape.dimensions.first() != Some(&sequence_length) {
                return Err(invalid("a KV append does not produce exactly the new rows"));
            }
        }
    }
    if append_edges == 0 {
        return Err(invalid("no in-place KV append"));
    }
    Ok(())
}

/// Inputs needed to request a single-sequence encoder graph from a registered
/// Component. Weight shapes are the caller's actual, normalized graph-facing
/// tensor inventory; this API does not load checkpoint weights.
#[derive(Clone, Debug)]
pub struct FirstNativeEncoderGraphRequest {
    pub architecture: ModelArchitectureConfig,
    pub encoder: crate::model_config_capability::EncoderGraphConfig,
    pub weight_shapes: BTreeMap<String, Vec<u64>>,
    pub identity: ModelComponentIdentity,
    pub sequence_length: u64,
}

/// Builds an encoder graph using a trusted, registered Component. The graph
/// takes f32 `input.token_ids` and `input.attention_mask` tensors of length T
/// and produces f32 `hidden_states` of shape `[T, hidden_size]`. This only
/// constructs and validates a graph; it does not load weights or execute it.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_encoder_graph_from_named_component(
    digest: &ComponentDigest,
    request: &FirstNativeEncoderGraphRequest,
) -> Result<ExecutionGraph, E2eConformanceError> {
    request
        .architecture
        .validate()
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: format!("invalid model architecture configuration: {error}"),
        })?;
    if request.sequence_length == 0 || request.sequence_length > request.encoder.max_positions {
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "encoder sequence length is outside the declared position limit".into(),
        });
    }
    let runtime = named_component_runtime(digest)?;
    let mut manager = runtime.manager.lock().unwrap();
    let instance = manager
        .instantiate_prepared_component(runtime.definition)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    let Some(key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "component instance has no engine key".into(),
        });
    };
    let result = (|| {
        runtime
            .model_config_capability
            .bind_config(&key, request.architecture.clone());
        runtime
            .model_config_capability
            .bind_encoder_config(&key, request.encoder.clone())
            .map_err(|error| E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            })?;
        runtime.capability.prepare_session(
            &key,
            SessionContext {
                component_id: request.identity.id.as_str().to_string(),
                compatibility_key: format!(
                    "encoder.{}.{}",
                    request.identity.id, request.identity.version.0
                ),
                kv_namespace: "encoder".into(),
                weight_shapes: request.weight_shapes.clone(),
                output_edge_name: "hidden_states".into(),
            },
        );
        let invocation = ComponentInvocation::new(
            instance,
            WitInterface::new(
                "magnetar:model-component-graph/encoder-component-graph-producer",
                "1.12.0",
            ),
            "build-encoder-graph",
        )
        .with_arguments(vec![ComponentValue::S64(request.sequence_length as i64)]);
        let result = manager.invoke(invocation).map_err(|error| {
            E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            }
        })?;
        let handle = expect_single_string_invocation_result(&result, "build-encoder-graph")?;
        let graph = runtime
            .capability
            .take_graph(&key, &handle)
            .ok_or_else(|| E2eConformanceError::ModelComponentFailed {
                reason: "build-encoder-graph handle did not resolve to a finished graph".into(),
            })?;
        require_declared_features_read(
            &runtime.model_config_capability,
            &key,
            "build-encoder-graph",
        )?;
        validate_first_scope_graph(&graph)?;
        validate_encoder_graph_boundary(&graph, request)?;
        Ok(graph)
    })();
    // Host capability state must be retired on traps and validation failures
    // as well as on success; a trapped Wasm instance is never reused.
    runtime.capability.clear_session(&key);
    runtime.model_config_capability.clear_config(&key);
    let destroyed = manager.destroy_instance(instance).map_err(|error| {
        E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        }
    });
    match result {
        Ok(graph) => {
            destroyed?;
            Ok(graph)
        }
        Err(error) => Err(error),
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn validate_encoder_graph_boundary(
    graph: &ExecutionGraph,
    request: &FirstNativeEncoderGraphRequest,
) -> Result<(), E2eConformanceError> {
    let invalid = || E2eConformanceError::ModelComponentFailed {
        reason: "encoder Component produced an incompatible graph boundary".into(),
    };
    if graph.phase != ExecutionGraphPhase::Encode {
        return Err(invalid());
    }
    for (name, shape) in [
        ("input.token_ids", vec![request.sequence_length]),
        ("input.attention_mask", vec![request.sequence_length]),
        (
            "hidden_states",
            vec![request.sequence_length, request.architecture.hidden_size],
        ),
    ] {
        let id = TensorEdgeId::new(name);
        let edge = graph.edges.get(&id).ok_or_else(invalid)?;
        if edge.descriptor != f32_tensor_descriptor_from_shape(&shape) {
            return Err(invalid());
        }
        let used = if name == "hidden_states" {
            graph.nodes.values().any(|node| node.outputs.contains(&id))
        } else {
            graph.nodes.values().any(|node| node.inputs.contains(&id))
        };
        if !used {
            return Err(invalid());
        }
    }
    if graph.edges.keys().any(|id| {
        id.as_str().starts_with("input.")
            && !matches!(id.as_str(), "input.token_ids" | "input.attention_mask")
    }) {
        return Err(invalid());
    }
    // Merely consuming an input in some node is insufficient: a Component
    // could use token IDs or the mask only in a disconnected branch while
    // producing hidden states independently. Walk backwards from the
    // declared output through authoritative node inputs and outputs.
    let producers: BTreeMap<_, _> = graph
        .nodes
        .values()
        .flat_map(|node| node.outputs.iter().map(move |edge| (edge, node)))
        .collect();
    let output = TensorEdgeId::new("hidden_states");
    let mut reachable = BTreeSet::new();
    let mut pending = vec![&output];
    while let Some(edge) = pending.pop() {
        if !reachable.insert(edge) {
            continue;
        }
        if let Some(node) = producers.get(edge) {
            pending.extend(node.inputs.iter());
        }
    }
    if ["input.token_ids", "input.attention_mask"]
        .iter()
        .any(|required| !reachable.iter().any(|edge| edge.as_str() == *required))
    {
        return Err(invalid());
    }
    Ok(())
}

/// Encoder graph construction fails closed when no Component engine is
/// available; no unattested native fallback graph is synthesized.
#[cfg(not(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine")))]
pub fn build_first_native_encoder_graph_from_named_component(
    _digest: &ComponentDigest,
    _request: &FirstNativeEncoderGraphRequest,
) -> Result<ExecutionGraph, E2eConformanceError> {
    Err(E2eConformanceError::ModelComponentFailed {
        reason: "no Component engine is available on this build target".into(),
    })
}

/// No Component Engine exists on this build target/feature combination
/// (`wasm32`, or `wasmtime-component-engine` disabled) -- fails closed,
/// structurally, exactly like [`first_native_component_graphs_for_prompt`]'s
/// own non-test fallback for the same reason. `E2eRuntimeModelExecutionEngine::
/// execute_generation_step` and `ProductionLoadedModel::prepare_generation`
/// both reach this whenever `component_digest` is `Some` on such a build,
/// so a `None`-digest instance (the pre-existing singleton path, unaffected
/// by this fallback) remains the only thing that can ever run here.
#[cfg(not(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine")))]
pub fn build_first_native_graphs_from_named_component(
    _digest: &ComponentDigest,
    _config: &ModelArchitectureConfig,
    _identity: &ModelComponentIdentity,
    _prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    Err(E2eConformanceError::ModelComponentFailed {
        reason: "no Component engine is available on this build target; a caller-registered \
                 Component cannot be used here"
            .into(),
    })
}

/// No Component Engine exists on this build target/feature combination:
/// fails closed like [`build_first_native_graphs_from_named_component`].
#[cfg(not(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine")))]
pub fn build_first_native_graphs_from_named_component_for_artifact(
    digest: &ComponentDigest,
    config: &ModelArchitectureConfig,
    _tensors: &[ModelTensorMetadata],
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    build_first_native_graphs_from_named_component(digest, config, identity, prompt_token_count)
}

/// Fails closed when this build has no Component engine.
#[cfg(not(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine")))]
pub fn build_first_native_graphs_from_named_component_for_artifact_at_decode_position(
    digest: &ComponentDigest,
    config: &ModelArchitectureConfig,
    _tensors: &[ModelTensorMetadata],
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
    _cached_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    build_first_native_graphs_from_named_component(digest, config, identity, prompt_token_count)
}

/// Builds prefill and decode Execution Graphs by instantiating the real
/// Qwen Model Component (`QWEN_REAL_COMPONENT_BYTES`, compiled once and
/// cached -- see `qwen_real_component_runtime`) and calling its
/// `build-prefill-graph`/`build-decode-graph` exports, which produce the
/// graph through real `graph-builder` host calls into a
/// [`GraphBuilderCapability`] -- not `qwen_prefill_graph`/`qwen_decode_graph`
/// (task 11.5/12.6: this is production's *only* graph source; those Rust
/// functions are test-oracle only now, unreachable from any non-test
/// build). Returns the
/// component's own `ComponentDefinitionId`/`ComponentInstanceId` alongside
/// the graphs so the caller can still emit the same
/// `ComponentValidated`/`ComponentInstantiated` observations the prior
/// fixture-checksum path did. Destroys the fresh instance this call
/// creates before returning -- only the compiled artifact is cached, not
/// instance state, so nothing accumulates across repeated calls.
///
/// Public (`audit-complet-cuda-hot-path-2026-09-08` P1-1) so an external
/// caller with its own real Provider can obtain the exact same real,
/// Component-produced graph production itself dispatches, to drive
/// [`run_first_native_graph_with_provider`] end to end against it --
/// unlike `qwen_prefill_graph`, exposing this does not weaken "production
/// never Rust-synthesizes a graph": this function *is* the production
/// path, unconditionally the real Component either way.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_graphs_from_real_qwen_component(
    fixture: &E2eFixture,
    prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    build_first_native_graphs_for_config(&fixture.config, &fixture.identity, prompt_token_count)
}

/// [`build_first_native_graphs_from_real_qwen_component`]'s actual body,
/// decoupled from [`E2eFixture`] (task group 10): the only two fixture
/// fields that function ever read. Additive -- the public, `E2eFixture`-
/// shaped entry point above is now a one-line wrapper with unchanged
/// behavior, so every existing caller is unaffected; this decoupled form
/// is what production loading (driven by a real ingested `FirstNativeModelConfig`/
/// `ModelComponentIdentity`, not a fixture) calls directly.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn build_first_native_graphs_for_config(
    config: &FirstNativeModelConfig,
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    let runtime = qwen_real_component_runtime()?;
    let architecture_config = architecture_config_from_first_native_model_config(config);
    build_first_native_graphs_with_runtime(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        &architecture_config,
        weight_shapes_for_architecture_config(&architecture_config),
        identity,
        prompt_token_count,
    )
}

/// [`build_first_native_graphs_for_config`]'s actual body, decoupled from
/// *which* compiled Component runtime it operates against
/// (`wire-generic-inference-component-runtime`): identical behavior to the
/// pre-existing single-Qwen-singleton version, just taking the runtime's
/// four pieces as parameters instead of always reading them off
/// [`qwen_real_component_runtime`]'s one process-wide slot. This is what
/// [`build_first_native_graphs_from_named_component`] calls for an
/// arbitrary caller-registered Component (`register_inference_component_
/// artifact`) instead of the single hardcoded-digest Qwen one -- nothing
/// about graph production itself is Qwen-specific: `config`/`identity`
/// already fully parameterize it, exactly as they did before this
/// extraction.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_first_native_graphs_with_runtime(
    manager: &Mutex<ComponentManager>,
    capability: &GraphBuilderCapability,
    model_config_capability: &ModelConfigCapability,
    definition: ComponentDefinitionId,
    config: &ModelArchitectureConfig,
    weight_shapes: BTreeMap<String, Vec<u64>>,
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    build_first_native_graphs_with_runtime_at_decode_position(
        manager,
        capability,
        model_config_capability,
        definition,
        config,
        weight_shapes,
        identity,
        prompt_token_count,
        prompt_token_count.max(1),
    )
}

/// As above, but the decode Component receives the independently supplied
/// committed history length instead of the prefill length.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[allow(clippy::too_many_arguments)]
fn build_first_native_graphs_with_runtime_at_decode_position(
    manager: &Mutex<ComponentManager>,
    capability: &GraphBuilderCapability,
    model_config_capability: &ModelConfigCapability,
    definition: ComponentDefinitionId,
    config: &ModelArchitectureConfig,
    weight_shapes: BTreeMap<String, Vec<u64>>,
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
    cached_token_count: u64,
) -> Result<
    (
        FirstNativeComponentGraphs,
        ComponentDefinitionId,
        ComponentInstanceId,
    ),
    E2eConformanceError,
> {
    config
        .validate()
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: format!("invalid model architecture configuration: {error}"),
        })?;
    let argument = |count: u64| {
        i64::try_from(count).map_err(|_| E2eConformanceError::ModelComponentFailed {
            reason: "graph sequence length exceeds the Component argument limit".into(),
        })
    };
    let prompt_argument = argument(prompt_token_count.max(1))?;
    let cached_argument = argument(cached_token_count)?;
    let mut manager = manager.lock().unwrap();

    let instance = manager
        .instantiate_prepared_component(definition)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    let Some(engine_key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "component instance has no engine key".into(),
        });
    };
    let result = (|| {
        let export_interface = WitInterface::new(
            "magnetar:model-component-graph/model-component-graph-producer",
            "1.0.0",
        );
        let kv_namespace = first_native_component_kv_namespace(identity);
        let compatibility_key = first_native_component_compatibility_key(identity, &kv_namespace);
        let session_context = |weight_shapes: BTreeMap<String, Vec<u64>>| SessionContext {
            component_id: identity.id.as_str().to_string(),
            compatibility_key: compatibility_key.clone(),
            kv_namespace: kv_namespace.clone(),
            weight_shapes,
            output_edge_name: "logits".to_string(),
        };

        model_config_capability.bind_config(&engine_key, config.clone());

        capability.prepare_session(&engine_key, session_context(weight_shapes.clone()));
        capability.set_node_attribute_defaults(
            &engine_key,
            checkpoint_node_attributes(&config.decoder_extensions),
        );
        let prefill_result = manager
            .invoke(
                ComponentInvocation::new(instance, export_interface.clone(), "build-prefill-graph")
                    .with_arguments(vec![ComponentValue::S64(prompt_argument)]),
            )
            .map_err(|error| E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            })?;
        let prefill_handle =
            expect_single_string_invocation_result(&prefill_result, "build-prefill-graph")?;
        let prefill = capability
            .take_graph(&engine_key, &prefill_handle)
            .ok_or_else(|| E2eConformanceError::ModelComponentFailed {
                reason: "build-prefill-graph handle did not resolve to a finished graph".into(),
            })?;
        require_declared_features_read(
            model_config_capability,
            &engine_key,
            "build-prefill-graph",
        )?;

        model_config_capability.bind_config(&engine_key, config.clone());
        capability.prepare_session(&engine_key, session_context(weight_shapes));
        capability.set_node_attribute_defaults(
            &engine_key,
            checkpoint_node_attributes(&config.decoder_extensions),
        );
        let decode_result = manager
            .invoke(
                ComponentInvocation::new(instance, export_interface, "build-decode-graph")
                    .with_arguments(vec![ComponentValue::S64(cached_argument)]),
            )
            .map_err(|error| E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            })?;
        let decode_handle =
            expect_single_string_invocation_result(&decode_result, "build-decode-graph")?;
        let decode = capability
            .take_graph(&engine_key, &decode_handle)
            .ok_or_else(|| E2eConformanceError::ModelComponentFailed {
                reason: "build-decode-graph handle did not resolve to a finished graph".into(),
            })?;
        require_declared_features_read(model_config_capability, &engine_key, "build-decode-graph")?;

        validate_first_scope_graph(&prefill)?;
        validate_first_scope_graph(&decode)?;
        validate_recurrent_graph_pair(&prefill, &decode, config.num_hidden_layers)?;
        validate_rope_frequency_scaling(&prefill, config)?;
        validate_rope_frequency_scaling(&decode, config)?;
        Ok(FirstNativeComponentGraphs {
            prefill_node_count: prefill.nodes.len(),
            decode_node_count: decode.nodes.len(),
            prefill,
            decode,
        })
    })();
    capability.clear_session(&engine_key);
    model_config_capability.clear_config(&engine_key);
    let _ = manager.destroy_instance(instance);
    result.map(|graphs| (graphs, definition, instance))
}

/// Both phases must describe the same fixed-size slots before they can ever
/// share a session. Graph-local edge names need not match between phases.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn validate_recurrent_graph_pair(
    prefill: &ExecutionGraph,
    decode: &ExecutionGraph,
    layer_count: u32,
) -> Result<(), E2eConformanceError> {
    let incompatible = || E2eConformanceError::ModelComponentFailed {
        reason: "prefill and decode graphs have incompatible recurrent state schemas or phases"
            .into(),
    };
    let prefill_states = prefill
        .recurrent_state_bindings()
        .map_err(|_| incompatible())?;
    let decode_states = decode
        .recurrent_state_bindings()
        .map_err(|_| incompatible())?;
    if prefill.phase != ExecutionGraphPhase::Prefill
        || decode.phase != ExecutionGraphPhase::Decode
        || !prefill_states
            .iter()
            .map(|binding| &binding.layout)
            .eq(decode_states.iter().map(|binding| &binding.layout))
        || prefill_states
            .iter()
            .any(|binding| binding.layout.layer >= layer_count)
    {
        return Err(incompatible());
    }
    Ok(())
}

/// A segment may only read or produce state belonging to its own layers.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn validate_segment_recurrent_scope(
    graph: &ExecutionGraph,
    phase: ExecutionGraphPhase,
    start: u32,
    end: u32,
) -> Result<(), E2eConformanceError> {
    if graph.phase != phase
        || graph.edges.values().any(|edge| {
            edge.recurrent_state
                .as_ref()
                .is_some_and(|state| state.layer < start || state.layer >= end)
        })
    {
        return Err(E2eConformanceError::ModelComponentFailed {
            reason:
                "segment graph has an incompatible phase or recurrent state outside its layer range"
                    .into(),
        });
    }
    Ok(())
}

/// Validate the WIT segment precondition before invoking a Component.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn validate_segment_bounds(
    config: &FirstNativeModelConfig,
    start: u32,
    end: u32,
) -> Result<(), E2eConformanceError> {
    if start > end || u64::from(end) > config.architecture.layer_count {
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: format!(
                "invalid decoder segment {start}..{end} for {} layers",
                config.architecture.layer_count
            ),
        });
    }
    Ok(())
}

/// [`build_first_native_graphs_with_runtime`]'s per-Device pipeline-
/// placement counterpart (`add-real-multi-device-model-instance-
/// placement`): builds a real *prefill-segment* Execution Graph for decoder
/// layer range `[start_layer, end_layer)` only, via `build-prefill-graph-
/// segment` (`model-component-graph.wit` 1.3.0) instead of `build-prefill-
/// graph`'s always-whole-stack shape. Prefill-only for now -- decode-
/// segment wiring (`build-decode-graph-segment`) is deferred to whichever
/// phase first needs multi-step segment decode.
///
/// The produced graph's declared output edge is renamed to `"logits"`
/// exactly like a full graph's (via the same `SessionContext::
/// output_edge_name`), *whether or not* this segment actually reaches the
/// real lm-head -- so a caller reads a segment's real output the same way
/// regardless of range, a raw post-layer hidden state for an internal
/// segment or real logits for one ending at `num_hidden_layers`.
///
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_first_native_prefill_graph_segment_with_runtime(
    manager: &Mutex<ComponentManager>,
    capability: &GraphBuilderCapability,
    model_config_capability: &ModelConfigCapability,
    definition: ComponentDefinitionId,
    config: &FirstNativeModelConfig,
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
    start_layer: u32,
    end_layer: u32,
) -> Result<(ExecutionGraph, ComponentDefinitionId, ComponentInstanceId), E2eConformanceError> {
    validate_segment_bounds(config, start_layer, end_layer)?;
    let mut manager = manager.lock().unwrap();

    let instance = manager
        .instantiate_prepared_component(definition)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    let Some(engine_key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "component instance has no engine key".into(),
        });
    };
    let result = (|| {
        let export_interface = WitInterface::new(
            "magnetar:model-component-graph/model-component-graph-producer",
            "1.0.0",
        );
        let architecture_config = architecture_config_from_first_native_model_config(config);
        architecture_config.validate().map_err(|error| {
            E2eConformanceError::ModelComponentFailed {
                reason: format!("invalid model architecture configuration: {error}"),
            }
        })?;
        let weight_shapes = weight_shapes_for_architecture_config(&architecture_config);
        let kv_namespace = first_native_component_kv_namespace(identity);
        let compatibility_key = first_native_component_compatibility_key(identity, &kv_namespace);
        let session_context = SessionContext {
            component_id: identity.id.as_str().to_string(),
            compatibility_key,
            kv_namespace,
            weight_shapes,
            output_edge_name: "logits".to_string(),
        };

        let expected_scaling = architecture_config.clone();
        let node_attributes = checkpoint_node_attributes(&architecture_config.decoder_extensions);
        model_config_capability.bind_config(&engine_key, architecture_config);
        capability.prepare_session(&engine_key, session_context);
        capability.set_node_attribute_defaults(&engine_key, node_attributes);
        let segment_result = manager
            .invoke(
                ComponentInvocation::new(instance, export_interface, "build-prefill-graph-segment")
                    .with_arguments(vec![
                        ComponentValue::S64(prompt_token_count.max(1) as i64),
                        ComponentValue::U32(start_layer),
                        ComponentValue::U32(end_layer),
                    ]),
            )
            .map_err(|error| E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            })?;
        let segment_handle =
            expect_single_string_invocation_result(&segment_result, "build-prefill-graph-segment")?;
        let segment = capability
            .take_graph(&engine_key, &segment_handle)
            .ok_or_else(|| E2eConformanceError::ModelComponentFailed {
                reason: "build-prefill-graph-segment handle did not resolve to a finished graph"
                    .into(),
            })?;
        require_declared_features_read(
            model_config_capability,
            &engine_key,
            "build-prefill-graph-segment",
        )?;

        validate_first_scope_graph(&segment)?;
        validate_segment_recurrent_scope(
            &segment,
            ExecutionGraphPhase::Prefill,
            start_layer,
            end_layer,
        )?;
        validate_rope_frequency_scaling(&segment, &expected_scaling)?;
        Ok(segment)
    })();
    capability.clear_session(&engine_key);
    model_config_capability.clear_config(&engine_key);
    let _ = manager.destroy_instance(instance);
    result.map(|graph| (graph, definition, instance))
}

/// `build_first_native_prefill_graph_segment_with_runtime`, bound to the
/// single real, checked-in Qwen Component singleton
/// (`qwen_real_component_runtime`) -- the segment-graph counterpart of
/// `build_first_native_graphs_for_config`.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_prefill_graph_segment_for_config(
    config: &FirstNativeModelConfig,
    identity: &ModelComponentIdentity,
    prompt_token_count: u64,
    start_layer: u32,
    end_layer: u32,
) -> Result<(ExecutionGraph, ComponentDefinitionId, ComponentInstanceId), E2eConformanceError> {
    let runtime = qwen_real_component_runtime()?;
    build_first_native_prefill_graph_segment_with_runtime(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        config,
        identity,
        prompt_token_count,
        start_layer,
        end_layer,
    )
}

/// [`build_first_native_prefill_graph_segment_with_runtime`]'s decode
/// counterpart: builds a real *decode-segment* Execution Graph for decoder
/// layer range `[start_layer, end_layer)`, via `build-decode-graph-
/// segment` (`model-component-graph.wit` 1.3.0). `cached_token_count` is
/// this segment's own real count of already-committed historical tokens
/// (the same value a full graph's `build-decode-graph` receives), used by
/// the Component to size RoPE position/KV-append offsets correctly --
/// identical for every segment of one pipeline step, since every segment
/// advances through the same token positions together.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_first_native_decode_graph_segment_with_runtime(
    manager: &Mutex<ComponentManager>,
    capability: &GraphBuilderCapability,
    model_config_capability: &ModelConfigCapability,
    definition: ComponentDefinitionId,
    config: &FirstNativeModelConfig,
    identity: &ModelComponentIdentity,
    cached_token_count: u64,
    start_layer: u32,
    end_layer: u32,
) -> Result<(ExecutionGraph, ComponentDefinitionId, ComponentInstanceId), E2eConformanceError> {
    validate_segment_bounds(config, start_layer, end_layer)?;
    let mut manager = manager.lock().unwrap();

    let instance = manager
        .instantiate_prepared_component(definition)
        .map_err(|error| E2eConformanceError::ModelComponentFailed {
            reason: error.to_string(),
        })?;
    let Some(engine_key) = manager.engine_instance_key(instance).map(str::to_string) else {
        let _ = manager.destroy_instance(instance);
        return Err(E2eConformanceError::ModelComponentFailed {
            reason: "component instance has no engine key".into(),
        });
    };
    let result = (|| {
        let export_interface = WitInterface::new(
            "magnetar:model-component-graph/model-component-graph-producer",
            "1.0.0",
        );
        let architecture_config = architecture_config_from_first_native_model_config(config);
        architecture_config.validate().map_err(|error| {
            E2eConformanceError::ModelComponentFailed {
                reason: format!("invalid model architecture configuration: {error}"),
            }
        })?;
        let weight_shapes = weight_shapes_for_architecture_config(&architecture_config);
        let kv_namespace = first_native_component_kv_namespace(identity);
        let compatibility_key = first_native_component_compatibility_key(identity, &kv_namespace);
        let session_context = SessionContext {
            component_id: identity.id.as_str().to_string(),
            compatibility_key,
            kv_namespace,
            weight_shapes,
            output_edge_name: "logits".to_string(),
        };

        let expected_scaling = architecture_config.clone();
        let node_attributes = checkpoint_node_attributes(&architecture_config.decoder_extensions);
        model_config_capability.bind_config(&engine_key, architecture_config);
        capability.prepare_session(&engine_key, session_context);
        capability.set_node_attribute_defaults(&engine_key, node_attributes);
        let segment_result = manager
            .invoke(
                ComponentInvocation::new(instance, export_interface, "build-decode-graph-segment")
                    .with_arguments(vec![
                        ComponentValue::S64(cached_token_count as i64),
                        ComponentValue::U32(start_layer),
                        ComponentValue::U32(end_layer),
                    ]),
            )
            .map_err(|error| E2eConformanceError::ModelComponentFailed {
                reason: error.to_string(),
            })?;
        let segment_handle =
            expect_single_string_invocation_result(&segment_result, "build-decode-graph-segment")?;
        let segment = capability
            .take_graph(&engine_key, &segment_handle)
            .ok_or_else(|| E2eConformanceError::ModelComponentFailed {
                reason: "build-decode-graph-segment handle did not resolve to a finished graph"
                    .into(),
            })?;
        require_declared_features_read(
            model_config_capability,
            &engine_key,
            "build-decode-graph-segment",
        )?;

        validate_first_scope_graph(&segment)?;
        validate_segment_recurrent_scope(
            &segment,
            ExecutionGraphPhase::Decode,
            start_layer,
            end_layer,
        )?;
        validate_rope_frequency_scaling(&segment, &expected_scaling)?;
        Ok(segment)
    })();
    capability.clear_session(&engine_key);
    model_config_capability.clear_config(&engine_key);
    let _ = manager.destroy_instance(instance);
    result.map(|graph| (graph, definition, instance))
}

/// `build_first_native_decode_graph_segment_with_runtime`, bound to the
/// single real, checked-in Qwen Component singleton
/// (`qwen_real_component_runtime`) -- the decode-segment counterpart of
/// [`build_first_native_prefill_graph_segment_for_config`].
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub fn build_first_native_decode_graph_segment_for_config(
    config: &FirstNativeModelConfig,
    identity: &ModelComponentIdentity,
    cached_token_count: u64,
    start_layer: u32,
    end_layer: u32,
) -> Result<(ExecutionGraph, ComponentDefinitionId, ComponentInstanceId), E2eConformanceError> {
    let runtime = qwen_real_component_runtime()?;
    build_first_native_decode_graph_segment_with_runtime(
        &runtime.manager,
        &runtime.capability,
        &runtime.model_config_capability,
        runtime.definition,
        config,
        identity,
        cached_token_count,
        start_layer,
        end_layer,
    )
}

/// Derive a normalized KV/state namespace for a decoder Component session
/// from its own identity. When the Component declares a single architecture
/// family, that normalized family is used (so legacy single-family Qwen
/// fixtures keep `"qwen"` while Llama/Gemma/etc. get their own family);
/// otherwise it falls back to `"decoder"`, matching the `"encoder"`
/// convention used by encoder graph construction.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn first_native_component_kv_namespace(identity: &ModelComponentIdentity) -> String {
    let raw = if identity.supported_architecture_families.len() == 1 {
        identity
            .supported_architecture_families
            .iter()
            .next()
            .map(String::as_str)
            .unwrap_or("decoder")
    } else {
        "decoder"
    };
    let normalized: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = normalized.trim_matches('-');
    if trimmed.is_empty() {
        "decoder".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Build a generic Component compatibility key from the resolved namespace,
/// component ID, and version (`"{namespace}.{id}.{version}"`), matching the
/// `"encoder.{id}.{version}"` convention and keeping legacy single-family Qwen
/// fixtures on `"qwen.{id}.{version}"`.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn first_native_component_compatibility_key(
    identity: &ModelComponentIdentity,
    namespace: &str,
) -> String {
    format!("{namespace}.{}.{}", identity.id, identity.version.0)
}

/// True when `tensor_name` (a manifest tensor's logical name, matching the
/// Component `weight-edge` naming convention) belongs in decoder layer range
/// `[start_layer, end_layer)`: either a `"layers.{n}."`-prefixed per-layer
/// weight with `start_layer <= n < end_layer`, the token embedding (only when
/// `start_layer == 0`, matching the segment's `token_ids`-vs-
/// `hidden_states_in` starting edge), or the final norm/lm-head/final
/// residual-stream mix (only when `end_layer == num_hidden_layers`) -- see
/// `model-component-graph.wit` 1.3.0's doc comment for the same boundary
/// semantics on the Component side. Unrecognized non-layer top-level weights
/// (for example architecture-specific global tensors such as rotary tables or
/// shared norms) are retained rather than silently dropped from every segment.
///
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn first_native_weight_name_in_layer_range(
    tensor_name: &str,
    start_layer: u32,
    end_layer: u32,
    num_hidden_layers: u32,
) -> bool {
    if let Some(rest) = tensor_name.strip_prefix("layers.") {
        let layer_index = rest
            .split('.')
            .next()
            .and_then(|text| text.parse::<u32>().ok());
        return matches!(layer_index, Some(index) if index >= start_layer && index < end_layer);
    }
    match tensor_name {
        "token_embedding" => start_layer == 0,
        "final_norm" | "lm_head" => end_layer == num_hidden_layers,
        // Final residual-stream mix (for example hyper-connection architectures).
        "final_hyper.norm" | "final_hyper.down" | "final_hyper.up" => {
            end_layer == num_hidden_layers
        }
        _ => true,
    }
}

/// [`load_production_model_instance_for_provider`], restricted to decoder
/// layer range `[start_layer, end_layer)` (`add-real-multi-device-model-
/// instance-placement`, the "two `ModelInstance`s + explicit movement"
/// design): filters `manifest`'s own tensor inventory
/// (`first_native_weight_name_in_layer_range`) down to the weights that
/// range's segment graph references, so this Model Instance's readiness
/// (`ModelInstanceDefinition::required_weight_names`, derived from
/// whatever manifest `load_model` receives) reflects only its own real
/// subset -- never the full architecture -- and materialization loads only
/// that subset's real bytes, never the other segment's.
///
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn filter_manifest_for_layer_range(
    manifest: &ModelManifest,
    start_layer: u32,
    end_layer: u32,
    num_hidden_layers: u32,
) -> ModelManifest {
    let mut filtered = manifest.clone();
    filtered.tensors.retain(|tensor| {
        first_native_weight_name_in_layer_range(
            &tensor.name,
            start_layer,
            end_layer,
            num_hidden_layers,
        )
    });
    filtered
}

/// A produced prefill/decode `ExecutionGraph` pair, from whichever source
/// this build's `first_native_component_graphs_for_prompt` actually used
/// (the real Qwen Component under the strict, default build; the Rust-
/// synthesized test-oracle recipe in a test build without a strict
/// engine). Public so an external caller with its own real Provider (see
/// `run_first_native_graph_with_provider`) can obtain the same real graph
/// production drives, via [`build_first_native_graphs_from_real_qwen_component`].
#[derive(Clone)]
pub struct FirstNativeComponentGraphs {
    pub prefill: ExecutionGraph,
    pub prefill_node_count: usize,
    pub decode: ExecutionGraph,
    pub decode_node_count: usize,
}

/// Resource limits every `ComponentManager` this file constructs runs
/// under -- the hardcoded-singleton `qwen_real_component_runtime` and the
/// generic, digest-keyed registry `register_inference_component_artifact`
/// populates alike (astorise/Magnetar audit round 3, MAG-01: this helper's
/// former name, `qwen_component_runtime_limits`, wrongly implied the
/// generic registry path depended on something Qwen-specific; nothing
/// here does -- these are plain resource-budget constants, not a
/// per-architecture policy). Not itself a Component-family-specific
/// concept: a real Llama Component runs under these exact same values,
/// with no branch anywhere selecting different limits per family. If a
/// Component ever legitimately needs a different budget, that has to be
/// expressed through a generic policy or the manifest, never a
/// family-specific branch here.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
pub(super) fn inference_component_runtime_limits() -> ComponentResourceLimits {
    ComponentResourceLimits {
        // 64 MiB: the checksum-only fixture Component fit in 1 MiB, and
        // the tiny 1-layer test fixture's real graph needed only ~19
        // graph-builder calls -- but every caller of this same shared
        // budget also builds graphs for real production checkpoints (task
        // 12.4/12.5), whose per-layer call count (and this session's
        // task-10.5/QKV-bias-support additions) scale with
        // `num_hidden_layers`: a real 24-layer Qwen2.5-0.5B-Instruct
        // config was observed to trip the previous
        // 8 MiB/1,000,000-fuel/1000ms budget (`ResourcePolicy`
        // interruption) building its ~500-call graph. Generous headroom
        // here (not per-config, since each caller is itself a shared,
        // one-time-initialized runtime across every config/Component it
        // ever builds a graph for) still fails closed against a genuinely
        // runaway Component -- it is bounded, not unlimited.
        max_memory_bytes: Some(1 << 26),
        execution_deadline_millis: Some(5_000),
        max_concurrent_invocations: Some(1),
        max_instances: Some(1),
        engine_execution_budget: Some(20_000_000),
        require_memory_limit: true,
    }
}

/// Refuses a graph built while the bound configuration declares a
/// per-layer layout, architecture option, or other feature that the
/// Model Component never read (`express-latent-attention-forms`): a
/// Component compiled against an earlier version cannot know of it, and a
/// graph that ignores it computes another model.
#[cfg(all(not(target_arch = "wasm32"), feature = "wasmtime-component-engine"))]
fn require_declared_features_read(
    model_config: &ModelConfigCapability,
    instance_key: &str,
    export: &str,
) -> Result<(), E2eConformanceError> {
    let unread = model_config.unread_declared_features(instance_key);
    if unread.is_empty() {
        return Ok(());
    }
    Err(E2eConformanceError::ModelComponentFailed {
        reason: format!(
            "{export}: the Model Component never read required model-config values {}; \
             it cannot safely implement this model",
            unread.join(", ")
        ),
    })
}

/// Attributes the Runtime puts on the nodes a Component builds, from what the
/// checkpoint declares and the Component's graph does not carry: a llama.cpp
/// export's value heads are tiled (`DecoderExtensions::tiled_value_heads`),
/// which the `gated-delta-mixer` reads as `value_head_order`.
fn checkpoint_node_attributes(
    extensions: &DecoderExtensions,
) -> BTreeMap<String, Vec<(String, OperatorAttributeValue)>> {
    let mut attributes = BTreeMap::new();
    if extensions.tiled_value_heads {
        attributes.insert(
            "gated-delta-mixer".to_string(),
            vec![(
                "value_head_order".to_string(),
                OperatorAttributeValue::String("tiled".into()),
            )],
        );
    }
    attributes
}

#[cfg(test)]
mod tests;

#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod nemotron_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod olala_tests;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "wasmtime-component-engine"
))]
mod qwen3_5_tests;
