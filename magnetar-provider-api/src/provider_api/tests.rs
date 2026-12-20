use super::*;

#[test]
fn providers_do_not_accept_precompiled_images_by_default() {
    struct ExistingProvider;
    impl Provider for ExistingProvider {
        fn metadata(&self) -> ProviderMetadata {
            ProviderMetadata::new("test", "1", "test", "no binary loading")
        }
        fn register(&self, _: &mut ProviderRegistry) -> Result<(), ProviderError> {
            Ok(())
        }
    }
    let provider: &dyn Provider = &ExistingProvider;
    assert!(provider.kernel_preparation_api().is_none());
}
