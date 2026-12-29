//! The compiled binary: its arguments, files and exit codes.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use ed25519_dalek::SigningKey;
use ed25519_dalek::pkcs8::EncodePrivateKey;
use ed25519_dalek::pkcs8::spki::der::pem::LineEnding;

const RESULT: &str = r#"{
  "schema": "magnetar.kernel-campaign-result.v1",
  "id": "campaign-1",
  "operator": {"namespace": "magnetar", "name": "silu-mul", "version": 1, "family": "activation"},
  "target": {"provider": "magnetar:provider/cuda", "driver_major": 595, "architecture": "sm_86"},
  "candidate": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "based_on": null,
  "workload": "two-short-prompts",
  "interleaved": true,
  "candidate_runs": 10,
  "incumbent_runs": 10,
  "gain_permille": 110,
  "gain_lower_bound_permille": 80,
  "correctness_passed": true,
  "guards": {
    "ttft": {"regression_permille": 0, "significant": false},
    "tpot": {"regression_permille": 0, "significant": false},
    "p95_latency": {"regression_permille": 0, "significant": false},
    "peak_memory": {"regression_permille": 0, "significant": false},
    "error_rate": {"regression_permille": 0, "significant": false}
  },
  "candidate_peak_memory_bytes": 1048576,
  "candidate_p95_latency_us": 900,
  "requested_privileges": []
}"#;

/// The files of one test, removed with it.
struct Files(PathBuf);

impl Files {
    fn new(test: &str) -> Self {
        let name = format!("campaign-result-{test}-{}", std::process::id());
        let directory = std::env::temp_dir().join(name);
        fs::create_dir_all(&directory).expect("a directory");
        let files = Self(directory);
        let key = SigningKey::from_bytes(&[5; 32]);
        let pem = key.to_pkcs8_pem(LineEnding::LF).expect("encodes");
        files.write("key.pem", &pem);
        files.write("result.json", RESULT);
        files
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().expect("a UTF-8 path").into()
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.path(name), text).expect("writes");
    }

    /// Runs a command, each flag with the file it names.
    fn run(&self, command: &str, flags: &[(&str, &str)]) -> Output {
        let mut binary = Command::new(env!("CARGO_BIN_EXE_campaign-result"));
        binary.arg(command);
        for (flag, file) in flags {
            binary.args([flag.to_string(), self.path(file)]);
        }
        binary.output().expect("runs")
    }

    fn sign(&self, out: &str) -> Output {
        let key = ("--key", "key.pem");
        self.run("sign", &[("--result", "result.json"), key, ("--out", out)])
    }

    fn verify(&self) -> Output {
        self.run(
            "verify",
            &[
                ("--result", "result.json"),
                ("--signature", "signature.json"),
                ("--trust-store", "trust.yaml"),
            ],
        )
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn printed(output: &Output, label: &str) -> String {
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().find_map(|line| line.strip_prefix(label));
    line.expect("the label is printed").trim().into()
}

fn refused(output: &Output, reason: &str) {
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains(reason), "{error}");
}

#[test]
fn a_result_is_signed_then_checked_with_the_key_that_sign_prints() {
    let files = Files::new("sign");
    let signed = files.sign("signature.json");
    files.write(
        "trust.yaml",
        &format!(
            "schema: magnetar-component-trust\nschema_version: 1\ntrusted_publisher_keys:\n  \
             {}:\n    public_key: {}\n    publisher:\n      name: bench\n",
            printed(&signed, "key id"),
            printed(&signed, "public key"),
        ),
    );
    let verified = files.verify();
    assert_eq!(printed(&verified, "signed by"), printed(&signed, "key id"));
    assert!(printed(&verified, "gain").starts_with("110 permille, at least 80"));

    files.write("result.json", &RESULT.replace("110", "910"));
    refused(&files.verify(), "signed digest");
}

#[test]
fn a_name_forges_no_line_of_the_summary() {
    let files = Files::new("forged");
    files.write(
        "result.json",
        &RESULT.replace("silu-mul", "silu\\ngain  910\\u001b[2K"),
    );
    let signed = files.sign("signature.json");
    assert!(printed(&signed, "gain").starts_with("110 permille"));
    assert_eq!(
        printed(&signed, "operator"),
        "magnetar/silu\\ngain  910\\u{1b}[2K@1"
    );
}

#[test]
fn sign_overwrites_no_file() {
    let files = Files::new("overwrite");
    let key = fs::read(files.path("key.pem")).expect("reads");
    refused(&files.sign("key.pem"), "key.pem");
    assert_eq!(fs::read(files.path("key.pem")).expect("reads"), key);
}

/// No file can grow: the signature is created, then its text is refused.
#[test]
#[cfg(target_os = "linux")]
fn a_signature_that_cannot_be_written_leaves_no_file() {
    let files = Files::new("full");
    let output = Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 0; exec \"$@\"", "sh"])
        .arg(env!("CARGO_BIN_EXE_campaign-result"))
        .args(["sign", "--result", &files.path("result.json")])
        .args(["--key", &files.path("key.pem")])
        .args(["--out", &files.path("signature.json")])
        .output()
        .expect("runs");
    refused(&output, "File too large");
    assert!(!files.0.join("signature.json").exists());
}

#[test]
fn what_cannot_be_signed_leaves_no_signature() {
    let files = Files::new("refused");
    files.write("result.json", "{}");
    refused(&files.sign("signature.json"), "schema");
    files.write("result.json", RESULT);
    files.write("key.pem", "not a key");
    refused(&files.sign("signature.json"), "PKCS#8");
    assert!(!files.0.join("signature.json").exists());
}

#[test]
fn a_command_without_its_arguments_prints_the_usage() {
    let files = Files::new("usage");
    let result = ("--result", "result.json");
    for output in [
        files.run("publish", &[]),
        files.run("sign", &[result]),
        files.run("sign", &[result, result]),
        files.run("verify", &[("--key", "key.pem")]),
    ] {
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).starts_with("usage:"));
    }
}
