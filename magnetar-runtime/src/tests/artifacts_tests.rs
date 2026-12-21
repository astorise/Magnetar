use super::*;

#[test]
fn ingestion_concurrent_transactions_are_isolated() {
    // "Concurrent Transactions" (proposal): one failed transaction SHALL NOT
    // corrupt another. Simulated here as two independently-tracked
    // transactions against a shared cache: one is revoked (rejected), the
    // other succeeds, and the successful one's commit is unaffected.
    let directory_a = temp_kernel_bundle_dir("ingestion-concurrent-a");
    let digest_a = write_kernel_bundle(&directory_a, b"concurrent-transaction-a");
    let bundle_a = KernelExchangeBundle::open(&directory_a);
    let directory_b = temp_kernel_bundle_dir("ingestion-concurrent-b");
    write_kernel_bundle(&directory_b, b"concurrent-transaction-b");
    let bundle_b = KernelExchangeBundle::open(&directory_b);

    let mut allocator = IngestionTransactionIdAllocator::default();
    let policy = KernelIngestionPolicy::production_default("policy-v1");
    let mut cache = KernelArtifactCache::new();

    let mut transaction_a = KernelIngestionTransaction::new(
        allocator.allocate(),
        ObservedIngestionSource::Ci,
        "policy-v1",
        IngestionQuotas::default(),
    );
    let context_a = IngestionPipelineContext {
        trust_policy_approved: true,
        trust_explicitly_denied: false,
        signed: true,
        signature_verified: true,
        qualification_current: true,
        required_qualification_suite_version: None,
        qualification_target_context: None,
        development_mode_allowed: false,
        revoked: false,
    };
    let outcome_a = run_ingestion_pipeline(&mut transaction_a, &bundle_a, &context_a, &policy)
        .expect("transaction A should be accepted");
    let committed_a =
        commit_accepted_transaction(&mut transaction_a, &outcome_a.validated, &mut cache).unwrap();
    assert_eq!(committed_a, vec![digest_a]);

    let mut transaction_b = KernelIngestionTransaction::new(
        allocator.allocate(),
        ObservedIngestionSource::Ci,
        "policy-v1",
        IngestionQuotas::default(),
    );
    let context_b = IngestionPipelineContext {
        revoked: true,
        ..context_a
    };
    let outcome_b = run_ingestion_pipeline(&mut transaction_b, &bundle_b, &context_b, &policy)
        .expect("pipeline runs to a decision even when revoked");
    assert!(matches!(
        outcome_b.decision,
        IngestionDecisionKind::Reject(_)
    ));
    assert_eq!(transaction_b.state, IngestionState::Rejected);

    // Transaction A's committed content is unaffected by transaction B's
    // rejection.
    assert!(
        cache
            .get(&normalize_to_cache_key(&outcome_a.validated.manifest.artifacts[0]).stable_key())
            .is_some()
    );

    let _ = fs::remove_dir_all(&directory_a);
    let _ = fs::remove_dir_all(&directory_b);
}

#[test]
fn kernel_compilation_abi_descriptor_validates_ownership_and_version() {
    let descriptor = KernelCompilationAbiDescriptor::current();
    assert!(descriptor.validate().is_ok());

    let mut missing_release = descriptor.clone();
    missing_release.ownership.result_buffer.release_required = false;
    assert!(matches!(
        missing_release.validate(),
        Err(KernelCompilationError::AbiIncompatible { .. })
    ));

    let mut wrong_version = descriptor;
    wrong_version.abi_version = crate::provider_abi::ProviderAbiVersion::new(99, 0);
    assert!(matches!(
        wrong_version.validate(),
        Err(KernelCompilationError::AbiIncompatible { .. })
    ));
}
