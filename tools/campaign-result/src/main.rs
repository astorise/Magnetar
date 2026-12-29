//! The command line of `campaign_result`.

use std::{
    env,
    error::Error,
    fs,
    io::{self, Write},
    path::Path,
    process,
};

use magnetar_runtime::kernel_execution_trust::KernelTrustStore;
use magnetar_runtime::{
    KernelCampaignResult, campaign_signature_document, parse_campaign_signature,
};

const USAGE: &str = "usage: campaign-result <command> [args]

commands:
  sign --result <file> --key <file> --out <file>
      signs a campaign result with an Ed25519 private key (PKCS#8 PEM) and
      writes its signature
  verify --result <file> --signature <file> --trust-store <file>
      checks the signature against the public keys an operator authorized";

fn main() {
    let mut args = env::args().skip(1);
    let outcome = match args.next().as_deref() {
        Some("sign") => sign(args.collect()),
        Some("verify") => verify(args.collect()),
        _ => usage(),
    };
    if let Err(error) = outcome {
        eprintln!("error: {}", printable(&error.to_string()));
        process::exit(1);
    }
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    process::exit(2);
}

/// The values of `flags`, each given once and nothing else.
fn values<const N: usize>(args: Vec<String>, flags: [&str; N]) -> [String; N] {
    let mut found = [const { None }; N];
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        let slot = flags.iter().position(|known| *known == flag);
        match (slot, args.next()) {
            (Some(index), Some(value)) if found[index].is_none() => found[index] = Some(value),
            _ => usage(),
        }
    }
    found.map(|value| value.unwrap_or_else(|| usage()))
}

fn read(path: &str) -> Result<String, String> {
    campaign_result::read_file(Path::new(path)).map_err(|error| format!("{path}: {error}"))
}

/// Writes a new file, or leaves none. It never writes over a file that is
/// there: it could be the key.
fn write_new(path: &str, text: &str) -> io::Result<()> {
    let mut file = fs::File::create_new(path)?;
    let written = file.write_all(text.as_bytes());
    drop(file);
    if written.is_err() {
        // The first error is the one to report.
        let _ = fs::remove_file(path);
    }
    written
}

fn sign(args: Vec<String>) -> Result<(), Box<dyn Error>> {
    let [result, key_file, out] = values(args, ["--result", "--key", "--out"]);
    let document = read(&result)?;
    let key = campaign_result::read_key(&read(&key_file)?)
        .map_err(|error| format!("{key_file}: not an Ed25519 key in PKCS#8 PEM: {error}"))?;
    let (result, signature) = campaign_result::sign(&document, &key)?;
    write_new(&out, &campaign_signature_document(&signature)?)
        .map_err(|error| format!("{out}: {error}"))?;
    describe(&result);
    println!("signed digest  {}", signature.signed_digest);
    println!("key id         {}", signature.key_id);
    let public_key = key.verifying_key().to_bytes();
    let hex: String = public_key
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!("public key     {hex}");
    Ok(())
}

fn verify(args: Vec<String>) -> Result<(), Box<dyn Error>> {
    let [result, signature, trust] = values(args, ["--result", "--signature", "--trust-store"]);
    let document = read(&result)?;
    let signature = parse_campaign_signature(&read(&signature)?)?;
    let trust = KernelTrustStore::from_trust_store_document(&read(&trust)?)
        .map_err(|error| format!("{trust}: {error}"))?;
    describe(&KernelCampaignResult::verify(
        &document, &signature, &trust,
    )?);
    println!("signed by      {}", signature.key_id);
    Ok(())
}

/// `text` without what could forge a line of the terminal. The parser restricts
/// no character of an operator's name nor of a privilege.
fn printable(text: &str) -> String {
    let escape = |character: char| match character {
        '\'' | '"' => character.to_string(),
        other => other.escape_debug().to_string(),
    };
    text.chars().map(escape).collect()
}

/// What the document claims, for the person who signs or submits it.
fn describe(result: &KernelCampaignResult) {
    let based_on = result
        .based_on
        .as_ref()
        .map_or("the built-in kernels".into(), ToString::to_string);
    println!("result         {}", result.id);
    println!("operator       {}", printable(&result.operator.to_string()));
    println!("target         {}", result.target.key());
    println!("candidate      {}", result.candidate);
    println!("measured over  {based_on}");
    println!(
        "gain           {} permille, at least {}, on {}",
        result.gain_permille, result.gain_lower_bound_permille, result.workload
    );
}
