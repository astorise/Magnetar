//! A model stays on the Provider it is bound to when another Provider that
//! ranks first for the same operators is registered in the same Runtime.

use super::kernel_release_tests::load;
use super::*;
use crate::provider::{Provider, ProviderError, ProviderMetadata, ProviderRegistry};

const NEIGHBOUR: &str = "magnetar:provider/a-neighbour";

/// Advertises the Reference CPU's Kernels under its own name, as better ones.
/// It runs nothing.
struct Neighbour;

impl Provider for Neighbour {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata::new(NEIGHBOUR, "0.0.0", "test", "Ranks first, runs nothing")
    }
    fn register(&self, _: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        let mut advertisements = ReferenceCpuProvider::new().kernel_advertisements();
        for advertisement in &mut advertisements {
            advertisement.id.provider = ProviderBinding::new(NEIGHBOUR);
            advertisement
                .performance_hints
                .insert("fallback-rank".into(), "0".into());
        }
        advertisements
    }
}

#[test]
fn a_better_ranked_neighbour_takes_no_node_of_the_model() {
    let expected = load().generate();
    let mut model = load();
    model
        .model
        .runtime
        .register_provider(Arc::new(Neighbour))
        .expect("registers");
    assert_eq!(model.generate(), expected);
}
