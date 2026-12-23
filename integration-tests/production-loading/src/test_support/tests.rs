use super::{component_manifest_bytes, component_manifest_path};
use magnetar_runtime::ComponentDigest;
use std::{
    fs,
    path::{Path, PathBuf},
};

fn write_fixture(dir: &Path) -> (PathBuf, Vec<u8>) {
    let fixture = dir.join("fixture.wasm");
    let original = b"original component".to_vec();
    fs::write(&fixture, &original).unwrap();
    let digest = ComponentDigest::sha256(&original);
    let manifest = format!(
        "artifact:\n  digest:\n    value: \"{}\"\nwit:\n  imports: [] # fixture-contract\n",
        digest.value
    );
    fs::write(component_manifest_path(&fixture), manifest).unwrap();
    (fixture, original)
}

fn write_override(dir: &Path, bytes: &[u8], manifest: &str) -> PathBuf {
    let override_path = dir.join("fresh.wasm");
    fs::write(&override_path, bytes).unwrap();
    fs::write(component_manifest_path(&override_path), manifest).unwrap();
    override_path
}

#[test]
fn a_fresh_component_sidecar_describes_its_own_contract_and_digest() {
    let dir = tempfile::tempdir().unwrap();
    let (fixture, original) = write_fixture(dir.path());
    let fresh = b"fresh component".to_vec();
    let fresh_digest = ComponentDigest::sha256(&fresh);
    let manifest = format!(
        "artifact:\n  digest:\n    value: \"{}\"\nwit:\n  imports: [] # contract-1.21.0\n",
        fresh_digest.value
    );
    let override_path = write_override(dir.path(), &fresh, &manifest);

    let selected = component_manifest_bytes(&fixture, &original, Some(&override_path), &fresh);

    assert_eq!(selected, manifest.as_bytes());
}

#[test]
fn an_override_without_a_sidecar_keeps_the_fixture_contract() {
    let dir = tempfile::tempdir().unwrap();
    let (fixture, original) = write_fixture(dir.path());
    let fresh = b"fresh component".to_vec();
    let fresh_digest = ComponentDigest::sha256(&fresh);
    let original_digest = ComponentDigest::sha256(&original);
    let override_path = dir.path().join("fresh.wasm");
    fs::write(&override_path, &fresh).unwrap();

    let selected = component_manifest_bytes(&fixture, &original, Some(&override_path), &fresh);
    let selected = String::from_utf8(selected).unwrap();

    assert!(selected.contains(&fresh_digest.value));
    assert!(!selected.contains(&original_digest.value));
    assert!(selected.contains("fixture-contract"));
}

#[test]
#[should_panic(expected = "the fresh Component manifest pins its Component")]
fn a_fresh_component_sidecar_with_the_wrong_digest_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (fixture, original) = write_fixture(dir.path());
    let fresh = b"fresh component".to_vec();
    let wrong_digest = ComponentDigest::sha256(&original);
    let manifest = format!(
        "artifact:\n  digest:\n    value: \"{}\"\n",
        wrong_digest.value
    );
    let override_path = write_override(dir.path(), &fresh, &manifest);

    component_manifest_bytes(&fixture, &original, Some(&override_path), &fresh);
}

#[test]
#[should_panic(expected = "the fresh Component manifest pins its Component")]
fn a_sidecar_that_mentions_the_digest_only_in_a_comment_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (fixture, original) = write_fixture(dir.path());
    let fresh = b"fresh component".to_vec();
    let fresh_digest = ComponentDigest::sha256(&fresh);
    let manifest = format!(
        "artifact:\n  digest:\n    value: \"sha256:{}\"\n# reviewed against {}\n",
        "0".repeat(64),
        fresh_digest.value
    );
    let override_path = write_override(dir.path(), &fresh, &manifest);

    component_manifest_bytes(&fixture, &original, Some(&override_path), &fresh);
}

#[test]
fn a_sidecar_with_the_digest_field_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let (fixture, original) = write_fixture(dir.path());
    let fresh = b"fresh component".to_vec();
    let fresh_digest = ComponentDigest::sha256(&fresh);
    let manifest = format!(
        "artifact:\n  digest:\n    value: \"{}\" # pinned by the qualification script\n# the digest is also noted here: {}\n",
        fresh_digest.value, fresh_digest.value
    );
    let override_path = write_override(dir.path(), &fresh, &manifest);

    let selected = component_manifest_bytes(&fixture, &original, Some(&override_path), &fresh);

    assert_eq!(selected, manifest.as_bytes());
}

#[test]
fn a_sidecar_with_a_commented_digest_key_and_a_single_quoted_value_is_accepted() {
    // The rendered template may carry a comment after `digest:` and the value
    // may be single-quoted; both are valid YAML and pin the Component.
    let text = "artifact:\n  digest: # artifact checksum\n    value: 'sha256:abc' # pinned\n";
    assert!(super::manifest_declares_digest(text, "sha256:abc"));
    assert!(!super::manifest_declares_digest(text, "sha256:def"));
}
