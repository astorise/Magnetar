//! Unit tests for the parent module.
//!
//! Kept in its own file so coverage tooling classifies it as test
//! source rather than Runtime implementation source.

use super::*;
use serde_json::json;

#[test]
fn nested_mapping_and_sequence_become_a_json_tree() {
    let text = "schema: magnetar-component-trust\n\
                schema_version: 1\n\
                revoked_digests:\n  - sha256:abc\n\
                trusted_publisher_keys:\n  key:\n    publisher:\n      name: kernel-publisher\n";
    assert_eq!(
        parse_yaml_value(text),
        Ok(json!({
            "schema": "magnetar-component-trust",
            "schema_version": 1,
            "revoked_digests": ["sha256:abc"],
            "trusted_publisher_keys": {"key": {"publisher": {"name": "kernel-publisher"}}},
        }))
    );
}

#[test]
fn malformed_yaml_is_reported_with_the_parser_message() {
    let error = parse_yaml_value("key: [unclosed\n").expect_err("malformed YAML");
    assert!(!error.is_empty());
}

#[test]
fn repeated_mapping_key_is_refused_as_a_typed_reader_refuses_it() {
    let error = parse_yaml_value("a: x\na: y\n").expect_err("duplicate key");
    assert_eq!(error, "duplicate field `a`");
}
