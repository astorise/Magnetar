use super::*;

fn raw(accesses: &[(&str, u64)], complete_future: bool) -> RawAccessTrace {
    RawAccessTrace {
        format_version: ACCESS_TRACE_FORMAT_VERSION,
        complete_future,
        accesses: accesses
            .iter()
            .map(|(identity, bytes)| RawAccess {
                identity: (*identity).into(),
                bytes: *bytes,
            })
            .collect(),
    }
}

#[test]
fn items_are_numbered_by_first_appearance_and_labels_are_not_exported() {
    let redacted = redact(&raw(
        &[
            ("layer0.expert3.w1", 64),
            ("layer0.expert7.w1", 64),
            ("layer0.expert3.w1", 64),
        ],
        true,
    ))
    .unwrap();
    assert_eq!(redacted.items, 2);
    let items: Vec<ItemId> = redacted.accesses.iter().map(|a| a.item).collect();
    assert_eq!(items, vec![0, 1, 0]);
    assert_eq!(redacted.oracle, OracleStatus::Available);
    let json = redacted.to_json().unwrap();
    assert!(!json.contains("expert"));
    assert!(!json.contains("layer0"));
}

#[test]
fn a_clean_complete_trace_has_an_available_oracle() {
    let redacted = redact(&raw(&[("e0", 8), ("e1", 8)], true)).unwrap();
    assert!(redacted.future_complete);
    assert_eq!(redacted.oracle, OracleStatus::Available);
    assert_eq!(redacted.sensitive_identities, 0);
}

#[test]
fn an_incomplete_future_marks_the_oracle_unavailable() {
    let redacted = redact(&raw(&[("e0", 8), ("e1", 8)], false)).unwrap();
    assert!(!redacted.future_complete);
    assert_eq!(
        redacted.oracle,
        OracleStatus::Unavailable {
            reasons: vec![UnavailableReason::IncompleteFutureAccess]
        }
    );
}

#[test]
fn a_sensitive_identity_marks_the_oracle_unavailable_and_never_reaches_the_export() {
    let path = "/home/operator/private/model.safetensors";
    let secret = "api_token_prod";
    let redacted = redact(&raw(
        &[(path, 16), (secret, 16), (path, 16), ("e2", 4)],
        true,
    ))
    .unwrap();
    assert_eq!(redacted.sensitive_identities, 2);
    assert_eq!(
        redacted.oracle,
        OracleStatus::Unavailable {
            reasons: vec![UnavailableReason::SensitiveIdentity]
        }
    );
    let json = redacted.to_json().unwrap();
    assert!(!json.contains("operator"));
    assert!(!json.contains("safetensors"));
    assert!(!json.contains("token"));
    assert!(!json.contains("private"));
    // The access sequence itself is still exported, as opaque indices.
    assert_eq!(redacted.accesses.len(), 4);
    assert_eq!(redacted.items, 3);
}

#[test]
fn both_failure_reasons_are_reported_together() {
    let redacted = redact(&raw(&[("secret_key_x", 8)], false)).unwrap();
    assert_eq!(
        redacted.oracle,
        OracleStatus::Unavailable {
            reasons: vec![
                UnavailableReason::IncompleteFutureAccess,
                UnavailableReason::SensitiveIdentity
            ]
        }
    );
}

#[test]
fn sensitivity_is_an_allowlist_of_plain_labels() {
    for plain in ["layer0.expert3.w1", "e0", "blk-12_up", "zq-sentinel-4b1d"] {
        assert!(!is_sensitive_identity(plain), "{plain} should pass");
    }
    for sensitive in [
        "",
        "a/b",
        "C:\\weights",
        "user@host",
        "x=1",
        "has space",
        "api_token",
        "Secret-Store",
        "model.gguf",
        &"e".repeat(129),
    ] {
        assert!(is_sensitive_identity(sensitive), "{sensitive} should fail");
    }
}

#[test]
fn malformed_raw_traces_are_refused_without_echoing_labels() {
    let label = "/private/tensor.bin";
    let zero = redact(&raw(&[(label, 0)], true)).unwrap_err();
    assert_eq!(zero, RedactError::ZeroBytes { access: 0 });
    let inconsistent = redact(&raw(&[("e0", 8), ("e0", 9)], true)).unwrap_err();
    assert_eq!(inconsistent, RedactError::InconsistentSize { access: 1 });
    let mut wrong_version = raw(&[("e0", 8)], true);
    wrong_version.format_version = 99;
    assert_eq!(
        redact(&wrong_version).unwrap_err(),
        RedactError::UnsupportedFormatVersion { found: 99 }
    );
    let message = zero.to_string();
    assert!(!message.contains("private"));
}

#[test]
fn uniform_sizes_is_a_property_of_the_whole_trace() {
    assert!(
        redact(&raw(&[("e0", 8), ("e1", 8)], true))
            .unwrap()
            .uniform_sizes()
    );
    assert!(
        !redact(&raw(&[("e0", 8), ("e1", 16)], true))
            .unwrap()
            .uniform_sizes()
    );
    assert!(redact(&raw(&[], true)).unwrap().uniform_sizes());
}
