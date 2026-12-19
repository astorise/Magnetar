//! The tuning values a Provider declares, resolved at load (`govern-provider-tuning-and-host-memory`,
//! decisions P4 and P8).
//!
//! A Provider lists its values ([`ProviderTuningDeclaration`]): a name, the environment variable
//! that set the value before the policy existed, its kind and bounds, and its default. The Runtime
//! resolves each one at load in P4's order (the explicit configuration, then that variable, then
//! the default), refuses a value outside its bounds or of the wrong kind with an error that names
//! the value, the text and its source, and hands the Provider what it resolved
//! ([`ProviderTuning`]) through
//! [`crate::ProviderExecutionApi::apply_tuning`]. A Provider used without a Runtime (its own
//! tests, a benchmark) resolves from the environment alone with [`ProviderTuning::resolve`] and no
//! configuration: what it read before.
//!
//! An empty or blank variable counts as unset, as it does for most readers today. Every other text
//! must read as the declared kind: a text the readers used to drop for the default is now refused
//! at load (P4).

use std::collections::BTreeMap;
use std::fmt;

/// What a value is, which fixes how a text of it is read and what bounds it. It is also the
/// value's class (P4): the migration moves sizes first, then counts, then modes and switches.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderTuningKind {
    /// A size in `unit` (bytes, MiB), from `min` to `max`.
    Size {
        unit: &'static str,
        min: u64,
        max: u64,
    },
    /// A count of `unit` (slots, rows, threads, steps), from `min` to `max`.
    Count {
        unit: &'static str,
        min: u64,
        max: u64,
    },
    /// One of `modes`; a text is matched without regard to case and kept in the declared spelling.
    Mode { modes: &'static [&'static str] },
    /// On or off: the text `1` is on and `0` is off.
    Switch,
}

/// A value of one of the kinds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProviderTuningValue {
    Integer(u64),
    Mode(String),
    Switch(bool),
}

impl fmt::Display for ProviderTuningValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(value) => write!(f, "{value}"),
            Self::Mode(mode) => write!(f, "{mode}"),
            Self::Switch(true) => write!(f, "on"),
            Self::Switch(false) => write!(f, "off"),
        }
    }
}

/// One value a Provider declares.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderTuningDeclaration {
    /// The value's name in the configuration, such as `expert_ring`.
    pub name: &'static str,
    /// The environment variable that set it before the policy, read as an override with its
    /// present name and meaning.
    pub environment: Option<&'static str>,
    pub kind: ProviderTuningKind,
    /// The default; `None` when the Provider computes it itself (from the Device, say).
    pub default: Option<ProviderTuningValue>,
}

/// Where a resolved value came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderTuningSource {
    /// `RuntimeConfig::tuning`.
    Configuration,
    /// The declared environment variable.
    Environment(&'static str),
    /// The declared default, or the Provider's own when none is declared.
    Default,
}

impl fmt::Display for ProviderTuningSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration => write!(f, "configuration"),
            Self::Environment(name) => write!(f, "{name}"),
            Self::Default => write!(f, "default"),
        }
    }
}

/// A value the resolution refused. Its message names the Provider, the value, the text and the
/// source, and why.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderTuningError {
    pub provider: String,
    pub name: String,
    pub text: String,
    pub source: String,
    pub reason: String,
}

impl fmt::Display for ProviderTuningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tuning value '{}' of provider '{}' from {}: '{}' {}",
            self.name, self.provider, self.source, self.text, self.reason
        )
    }
}

impl std::error::Error for ProviderTuningError {}

/// The values of one Provider as resolved at load, each with its source.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProviderTuning {
    values: BTreeMap<String, (Option<ProviderTuningValue>, ProviderTuningSource)>,
}

impl ProviderTuning {
    /// Resolves `declarations` for `provider`: a value of `configured`, else the declared
    /// variable's text as `environment` gives it, else the default. A configured name the
    /// Provider does not declare is refused (a misspelt name would otherwise do nothing).
    pub fn resolve(
        provider: &str,
        declarations: &[ProviderTuningDeclaration],
        configured: &BTreeMap<String, ProviderTuningValue>,
        environment: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self, ProviderTuningError> {
        let refuse =
            |name: &str, text: String, source: String, reason: String| ProviderTuningError {
                provider: provider.to_owned(),
                name: name.to_owned(),
                text,
                source,
                reason,
            };
        for (name, value) in configured {
            if !declarations.iter().any(|declared| declared.name == name) {
                return Err(refuse(
                    name,
                    value.to_string(),
                    ProviderTuningSource::Configuration.to_string(),
                    "is not a value this Provider declares".to_owned(),
                ));
            }
        }
        let mut values = BTreeMap::new();
        for declared in declarations {
            let resolved = if let Some(value) = configured.get(declared.name) {
                let source = ProviderTuningSource::Configuration;
                let value = check(declared.kind, value).map_err(|reason| {
                    refuse(declared.name, value.to_string(), source.to_string(), reason)
                })?;
                (Some(value), source)
            } else if let Some((variable, text)) = declared.environment.and_then(|variable| {
                environment(variable)
                    .filter(|text| !text.trim().is_empty())
                    .map(|text| (variable, text))
            }) {
                let source = ProviderTuningSource::Environment(variable);
                let value = parse(declared.kind, &text).map_err(|reason| {
                    refuse(declared.name, text.clone(), source.to_string(), reason)
                })?;
                (Some(value), source)
            } else {
                // A declared default is checked like any other value: a Provider whose default is
                // out of its own bounds, or of another kind, is refused at load too.
                let source = ProviderTuningSource::Default;
                let value = declared
                    .default
                    .as_ref()
                    .map(|value| {
                        check(declared.kind, value).map_err(|reason| {
                            refuse(declared.name, value.to_string(), source.to_string(), reason)
                        })
                    })
                    .transpose()?;
                (value, source)
            };
            values.insert(declared.name.to_owned(), resolved);
        }
        Ok(Self { values })
    }

    /// The value of `name`; `None` when it is not declared or the Provider computes its default.
    pub fn value(&self, name: &str) -> Option<&ProviderTuningValue> {
        self.values.get(name).and_then(|(value, _)| value.as_ref())
    }

    pub fn integer(&self, name: &str) -> Option<u64> {
        match self.value(name)? {
            ProviderTuningValue::Integer(value) => Some(*value),
            _ => None,
        }
    }

    pub fn mode(&self, name: &str) -> Option<&str> {
        match self.value(name)? {
            ProviderTuningValue::Mode(mode) => Some(mode),
            _ => None,
        }
    }

    pub fn switch(&self, name: &str) -> Option<bool> {
        match self.value(name)? {
            ProviderTuningValue::Switch(on) => Some(*on),
            _ => None,
        }
    }

    /// Where `name` came from, when it is declared.
    pub fn source(&self, name: &str) -> Option<ProviderTuningSource> {
        self.values.get(name).map(|(_, source)| *source)
    }

    /// Every declared value, in name order, with its source: for the load line of P6.
    pub fn entries(
        &self,
    ) -> impl Iterator<Item = (&str, Option<&ProviderTuningValue>, ProviderTuningSource)> {
        self.values
            .iter()
            .map(|(name, (value, source))| (name.as_str(), value.as_ref(), *source))
    }
}

/// A configured value checked against its kind and bounds.
fn check(
    kind: ProviderTuningKind,
    value: &ProviderTuningValue,
) -> Result<ProviderTuningValue, String> {
    match (kind, value) {
        (
            ProviderTuningKind::Size { unit, min, max }
            | ProviderTuningKind::Count { unit, min, max },
            ProviderTuningValue::Integer(number),
        ) => {
            if (min..=max).contains(number) {
                Ok(value.clone())
            } else {
                Err(format!("is outside {min} to {max} {unit}"))
            }
        }
        (ProviderTuningKind::Mode { modes }, ProviderTuningValue::Mode(mode)) => modes
            .iter()
            .find(|known| known.eq_ignore_ascii_case(mode))
            .map(|known| ProviderTuningValue::Mode((*known).to_owned()))
            .ok_or_else(|| format!("is not one of {}", modes.join(", "))),
        (ProviderTuningKind::Switch, ProviderTuningValue::Switch(_)) => Ok(value.clone()),
        (kind, _) => Err(format!("is not {}", kind_name(kind))),
    }
}

/// A variable's text read as `kind`.
fn parse(kind: ProviderTuningKind, text: &str) -> Result<ProviderTuningValue, String> {
    let text = text.trim();
    let value = match kind {
        ProviderTuningKind::Size { .. } | ProviderTuningKind::Count { .. } => text
            .parse::<u64>()
            .map(ProviderTuningValue::Integer)
            .map_err(|_| format!("is not {}", kind_name(kind)))?,
        ProviderTuningKind::Mode { .. } => ProviderTuningValue::Mode(text.to_owned()),
        ProviderTuningKind::Switch => match text {
            "1" => ProviderTuningValue::Switch(true),
            "0" => ProviderTuningValue::Switch(false),
            _ => return Err("is not a switch (1 is on, 0 is off)".to_owned()),
        },
    };
    check(kind, &value)
}

fn kind_name(kind: ProviderTuningKind) -> String {
    match kind {
        ProviderTuningKind::Size { unit, .. } => format!("a size in {unit}"),
        ProviderTuningKind::Count { unit, .. } => format!("a count of {unit}"),
        ProviderTuningKind::Mode { modes } => format!("one of {}", modes.join(", ")),
        ProviderTuningKind::Switch => "a switch".to_owned(),
    }
}

#[cfg(test)]
mod tests;
