//! Connect pinned Olala embedding and LM-head plans to Runtime row tables.

use magnetar_loader_huggingface::olala_block_weights::plan_pinned_mini_model_weights;
use magnetar_loader_huggingface::olala_embedding_source::{
    prepare_pinned_mini_embedding_source, prepare_pinned_mini_lm_head_source,
};
use magnetar_loader_huggingface::olala_profile::parse_pinned_mini_config;
use magnetar_runtime::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

const CONFIG: &[u8] =
    include_bytes!("../../../components/olala/tests/fixtures/olala-mini.config.json");
const HEADER: &[u8] =
    include_bytes!("../../../loaders/huggingface/testdata/olala-mini/model.header");

#[derive(Debug)]
struct SparseMapping {
    length: u64,
    reads: Arc<Mutex<Vec<(u64, usize)>>>,
}

impl MappedPayload for SparseMapping {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        if !offset.is_multiple_of(3072)
            || out.len() != 3072
            || offset
                .checked_add(out.len() as u64)
                .is_none_or(|end| end > self.length)
        {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: "embedding".into(),
            });
        }
        self.reads.lock().unwrap().push((offset, out.len()));
        let value = (offset / 3072 + 1) as f32;
        let bf16 = ((value.to_bits() >> 16) as u16).to_le_bytes();
        for chunk in out.as_chunks_mut::<2>().0 {
            chunk.copy_from_slice(&bf16);
        }
        Ok(())
    }

    fn prefetch(&self, _: &[(u64, u64)]) {}
}

struct Source {
    mapped: bool,
    ranges: Arc<Mutex<Vec<ProductionPayloadRange>>>,
    reads: Arc<Mutex<Vec<(u64, usize)>>>,
    whole_reads: Arc<Mutex<usize>>,
}

impl ProductionArtifactPayloadSource for Source {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        *self.whole_reads.lock().unwrap() += 1;
        Err(ProductionIngestionError::PayloadUnavailable {
            identity: range.identity.clone(),
        })
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        self.ranges.lock().unwrap().push(range.clone());
        Ok(self.mapped.then(|| {
            Arc::new(SparseMapping {
                length: range.length,
                reads: self.reads.clone(),
            }) as Arc<dyn MappedPayload>
        }))
    }
}

fn manifest(tensor: ModelTensorMetadata) -> ModelManifest {
    ModelManifest {
        schema_version: MODEL_ARTIFACT_SCHEMA_VERSION,
        id: ModelArtifactId::new(
            ModelArtifactKind::ModelWeights,
            ModelName::new("olala-test").unwrap(),
            ModelRevision::new("1").unwrap(),
            ModelDigest::sha256(b"olala-embedding-test"),
        ),
        architecture: ModelArchitecture::new("olala-test", "olala-test"),
        parts: BTreeMap::new(),
        storage_dtype: None,
        compute_dtype: None,
        supported_compute_dtypes: BTreeSet::new(),
        tensors: vec![tensor],
        tokenizer: None,
        tokenizer_config: None,
        chat_template: None,
        prompt_template: None,
        generation: None,
        quantization: None,
        shards: Vec::new(),
        runtime_features: BTreeSet::new(),
        memory_features: BTreeSet::new(),
        provider_capabilities: Vec::new(),
        component: None,
        license: None,
        provenance: None,
        signatures: Vec::new(),
        source: None,
        architecture_config: None,
        artifact_format: ArtifactFormat::HuggingFace,
    }
}

fn setup(manifest: &ModelManifest) -> (Runtime, ModelInstanceId) {
    let architecture = ModelArchitectureImplementation {
        architecture: manifest.architecture.clone(),
        kind: ModelArchitectureImplementationKind::TestFixture,
        required_capabilities: Vec::new(),
    };
    let mut coordinator = ModelLoadingCoordinator::new();
    coordinator.register_architecture(architecture.clone());
    let mut runtime = Runtime::builder()
        .register_provider(Arc::new(ReferenceCpuProvider::new()))
        .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
        .build()
        .unwrap();
    let request = ModelLoadingRequest::new(
        ModelLoadingRequestId::new("olala-embedding"),
        manifest.id.clone(),
    );
    let loaded = load_model(
        &mut coordinator,
        &mut runtime,
        ModelLoadingApiRequest::new(request),
        manifest,
    )
    .unwrap();
    let instance = runtime
        .create_model_instance(
            &loaded,
            architecture,
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .unwrap();
    (runtime, instance)
}

#[test]
fn pinned_embedding_materializes_as_a_row_table_and_refuses_unmapped_sources() {
    assert_eq!(
        ModelDigest::sha256(HEADER).value,
        "sha256:81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5"
    );
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    for mapped in [true, false] {
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let reads = Arc::new(Mutex::new(Vec::new()));
        let whole_reads = Arc::new(Mutex::new(0));
        let source = Source {
            mapped,
            ranges: ranges.clone(),
            reads: reads.clone(),
            whole_reads: whole_reads.clone(),
        };
        let (metadata, source) =
            prepare_pinned_mini_embedding_source(CONFIG, &inventory, source).unwrap();
        let manifest = manifest(metadata);
        let (mut runtime, instance) = setup(&manifest);
        let result = stream_materialize_model_instance_weights_with_row_tables(
            &mut runtime,
            &instance,
            "olala-embedding-test",
            &manifest.tensors,
            &source,
            &BTreeSet::from(["token_embedding".to_string()]),
        );
        assert_eq!(ranges.lock().unwrap()[0].identity, "model.embedding.weight");
        assert_eq!(*whole_reads.lock().unwrap(), 0);
        if mapped {
            result.unwrap();
            let table = runtime
                .model_instance(&instance)
                .unwrap()
                .row_table("token_embedding")
                .unwrap();
            assert_eq!((table.rows(), table.columns()), (151_936, 1536));
            let values = table.read_rows(&[3, 0, 3]).unwrap();
            assert!(values[..1536].iter().all(|&value| value == 4.0));
            assert!(values[1536..3072].iter().all(|&value| value == 1.0));
            assert!(values[3072..].iter().all(|&value| value == 4.0));
            assert_eq!(
                *reads.lock().unwrap(),
                [(9216, 3072), (0, 3072), (9216, 3072)]
            );
        } else {
            assert!(result.is_err());
            assert!(
                runtime
                    .model_instance(&instance)
                    .unwrap()
                    .row_table("token_embedding")
                    .is_none()
            );
            assert!(reads.lock().unwrap().is_empty());
        }
    }
}

/// Exercise the production selector and the pinned loader adapter together.
/// Only the embedding is in this synthetic manifest; it is not a full model.
#[test]
fn pinned_embedding_uses_the_production_row_table_selection() {
    let profile = parse_pinned_mini_config(CONFIG).unwrap();
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    for mapped in [true, false] {
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let reads = Arc::new(Mutex::new(Vec::new()));
        let whole_reads = Arc::new(Mutex::new(0));
        let source = Source {
            mapped,
            ranges: ranges.clone(),
            reads: reads.clone(),
            whole_reads: whole_reads.clone(),
        };
        let (metadata, source) =
            prepare_pinned_mini_embedding_source(CONFIG, &inventory, source).unwrap();
        let mut manifest = manifest(metadata);
        manifest.architecture_config = Some(profile.architecture.clone());
        let mut runtime = Runtime::builder()
            .register_provider(Arc::new(ReferenceCpuProvider::new()))
            .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
            .build()
            .unwrap();
        let result = load_production_model_instance(&mut runtime, &manifest, &source);
        assert_eq!(ranges.lock().unwrap()[0].identity, "model.embedding.weight");
        assert_eq!(*whole_reads.lock().unwrap(), 0);
        if mapped {
            let instance = result.unwrap();
            let table = runtime
                .model_instance(&instance)
                .unwrap()
                .row_table("token_embedding")
                .unwrap();
            let values = table.read_rows(&[3, 0, 3]).unwrap();
            assert!(values[..1536].iter().all(|&value| value == 4.0));
            assert!(values[1536..3072].iter().all(|&value| value == 1.0));
            assert!(values[3072..].iter().all(|&value| value == 4.0));
            assert_eq!(
                *reads.lock().unwrap(),
                [(9216, 3072), (0, 3072), (9216, 3072)]
            );
        } else {
            assert!(result.is_err());
            assert!(reads.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn pinned_lm_head_exposes_stored_rows_without_reading_the_full_tensor() {
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    let plans = plan_pinned_mini_model_weights(CONFIG, &inventory).unwrap();
    let head = plans
        .iter()
        .find(|plan| plan.logical_name() == "lm_head")
        .unwrap();
    assert_eq!(head.operator_shape(), [1536, 151_936]);
    for mapped in [true, false] {
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let reads = Arc::new(Mutex::new(Vec::new()));
        let whole_reads = Arc::new(Mutex::new(0));
        let source = Source {
            mapped,
            ranges: ranges.clone(),
            reads: reads.clone(),
            whole_reads: whole_reads.clone(),
        };
        let result = head.map_lm_head_rows(&source);
        assert_eq!(ranges.lock().unwrap()[0].identity, "lm_head.weight");
        assert_eq!(*whole_reads.lock().unwrap(), 0);
        if mapped {
            let table = result.unwrap();
            assert_eq!((table.rows(), table.columns()), (151_936, 1536));
            let values = table.read_rows(&[3, 0, 3]).unwrap();
            assert!(values[..1536].iter().all(|&value| value == 4.0));
            assert!(values[1536..3072].iter().all(|&value| value == 1.0));
            assert!(values[3072..].iter().all(|&value| value == 4.0));
            assert_eq!(
                *reads.lock().unwrap(),
                [(9216, 3072), (0, 3072), (9216, 3072)]
            );
            reads.lock().unwrap().clear();
            let mut runtime = Runtime::builder()
                .register_provider(Arc::new(ReferenceCpuProvider::new()))
                .build()
                .unwrap();
            let mut hidden = vec![0.0; 1536];
            hidden[0] = 1.0;
            let hidden = HostTensor::new([1, 1536], hidden).unwrap();
            let projected =
                project_row_table_range_reference_cpu(&mut runtime, &hidden, &table, 2..70)
                    .unwrap();
            assert_eq!(projected.logits.shape, [1, 68]);
            assert_eq!(
                projected.logits.data,
                (3..=70).map(|value| value as f32).collect::<Vec<_>>()
            );
            assert_eq!(projected.dispatches.len(), 2);
            assert_eq!(
                *reads.lock().unwrap(),
                (2_u64..70)
                    .map(|row| (row * 3072, 3072_usize))
                    .collect::<Vec<_>>()
            );
        } else {
            assert!(result.is_err());
            assert!(reads.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn pinned_lm_head_materializes_transposed_rows_for_reference_projection() {
    let inventory = magnetar_format_safetensors::parse_header(HEADER, 13_579_677_592)
        .unwrap()
        .tensors;
    for mapped in [true, false] {
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let reads = Arc::new(Mutex::new(Vec::new()));
        let whole_reads = Arc::new(Mutex::new(0));
        let source = Source {
            mapped,
            ranges: ranges.clone(),
            reads: reads.clone(),
            whole_reads: whole_reads.clone(),
        };
        let (metadata, source) =
            prepare_pinned_mini_lm_head_source(CONFIG, &inventory, source).unwrap();
        assert_eq!(metadata.name, "lm_head");
        assert_eq!(metadata.shape, [1536, 151_936]);
        assert_eq!(metadata.layout.as_deref(), Some("transposed"));
        let mut manifest = manifest(metadata);
        manifest.architecture_config = Some(parse_pinned_mini_config(CONFIG).unwrap().architecture);
        let mut runtime = Runtime::builder()
            .register_provider(Arc::new(ReferenceCpuProvider::new()))
            .trust_store(ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone()))
            .build()
            .unwrap();
        let provider = ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME);
        assert!(
            load_production_model_instance_for_provider_with_row_tables(
                &mut runtime,
                &manifest,
                &source,
                &provider,
                &BTreeSet::from(["missing".to_string()]),
            )
            .is_err()
        );
        assert!(ranges.lock().unwrap().is_empty());
        let result = load_production_model_instance_for_provider_with_row_tables(
            &mut runtime,
            &manifest,
            &source,
            &provider,
            &BTreeSet::from(["lm_head".to_string()]),
        );
        assert_eq!(ranges.lock().unwrap()[0].identity, "lm_head.weight");
        assert_eq!(*whole_reads.lock().unwrap(), 0);
        if mapped {
            let instance = result.unwrap();
            let table = runtime
                .model_instance(&instance)
                .unwrap()
                .row_table("lm_head")
                .unwrap()
                .clone();
            assert!(table.has_transposed_storage());
            assert_eq!((table.rows(), table.columns()), (151_936, 1536));
            let mut hidden = vec![0.0; 2 * 1536];
            hidden[0] = 1.0;
            hidden[1536] = 2.0;
            hidden[1537] = 1.0;
            let hidden = HostTensor::new([2, 1536], hidden).unwrap();
            let output =
                project_row_table_range_reference_cpu(&mut runtime, &hidden, &table, 2..70)
                    .unwrap();
            assert_eq!(output.logits.shape, [2, 68]);
            assert_eq!(
                output.logits.data,
                (3..=70)
                    .map(|value| value as f32)
                    .chain((3..=70).map(|value| 3.0 * value as f32))
                    .collect::<Vec<_>>()
            );
            assert_eq!(output.dispatches.len(), 2);
            assert_eq!(*whole_reads.lock().unwrap(), 0);
            assert_eq!(
                *reads.lock().unwrap(),
                (2_u64..70)
                    .map(|row| (row * 3072, 3072_usize))
                    .collect::<Vec<_>>()
            );
        } else {
            assert!(result.is_err());
            assert!(reads.lock().unwrap().is_empty());
        }
    }
}
