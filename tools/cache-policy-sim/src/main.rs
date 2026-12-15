//! Command-line front end of the cache-policy simulator.
//!
//! redact RAW.json                       writes the redacted trace (the export) to stdout
//! simulate REDACTED.json --budgets B,.. [--policies P,..] [--lookahead N]
//!          [--fixed-micros N] [--nanos-per-byte N]
//!                                       writes a JSON budget ladder to stdout

use std::process::ExitCode;

use magnetar_cache_policy_sim::sim::{CostModel, Policy, ladder};
use magnetar_cache_policy_sim::{RawAccessTrace, RedactedTrace, redact};

fn usage() -> ExitCode {
    eprintln!(
        "usage:\n  magnetar-cache-policy-sim redact RAW.json\n  magnetar-cache-policy-sim simulate REDACTED.json --budgets B,.. [--policies P,..] [--lookahead N] [--fixed-micros N] [--nanos-per-byte N]"
    );
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::FAILURE
}

fn parse_number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} expects a number, got `{value}`"))
}

fn run_simulate(path: &str, options: &[String]) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let trace: RedactedTrace =
        serde_json::from_str(&text).map_err(|error| format!("{path}: {error}"))?;
    let mut budgets: Vec<u64> = Vec::new();
    let mut policies: Vec<Policy> = Policy::ALL.to_vec();
    let mut lookahead = 0usize;
    let mut cost = CostModel::default();
    let mut args = options.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--budgets" => {
                budgets = value
                    .split(',')
                    .map(|part| parse_number("--budgets", part))
                    .collect::<Result<_, _>>()?;
            }
            "--policies" => {
                policies = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            "--lookahead" => lookahead = parse_number("--lookahead", value)?,
            "--fixed-micros" => cost.fixed_stall_micros = parse_number("--fixed-micros", value)?,
            "--nanos-per-byte" => cost.nanos_per_byte = parse_number("--nanos-per-byte", value)?,
            other => return Err(format!("unknown option `{other}`")),
        }
    }
    if budgets.is_empty() {
        return Err("--budgets is required".into());
    }
    let rows = ladder(&trace, &policies, &budgets, cost, lookahead);
    serde_json::to_string_pretty(&rows).map_err(|error| error.to_string())
}

fn run_redact(path: &str) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let raw: RawAccessTrace =
        serde_json::from_str(&text).map_err(|error| format!("{path}: {error}"))?;
    let redacted = redact(&raw).map_err(|error| error.to_string())?;
    redacted.to_json().map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [command, path] if command == "redact" => run_redact(path),
        [command, path, rest @ ..] if command == "simulate" => run_simulate(path, rest),
        _ => return usage(),
    };
    match result {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(message) => fail(message),
    }
}
