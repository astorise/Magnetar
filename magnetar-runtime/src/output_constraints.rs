//! Precompiled output constraints (`enforce-precompiled-output-constraints`,
//! E10).
//!
//! A regex subset or a JSON Schema subset is compiled once, before the decode
//! loop starts, into a byte-level DFA with explicit budgets. Per DFA state,
//! the set of vocabulary tokens that keep the output on the grammar is
//! computed lazily and cached (bounded). Logits of disallowed tokens are set to
//! `-inf` before selection, EOS is allowed only in an accepting state, and the
//! state advances with each committed token.
//!
//! Every failure is a [`OutputConstraintError`] naming the item that is
//! unsupported or the budget that was exhausted. Nothing falls back to
//! unconstrained output, and nothing compiles inside the decode loop.
//!
//! Supported regex subset: literals (including non-ASCII literals, matched as
//! their UTF-8 bytes), ASCII classes `[...]` with ranges and `\d \w \s`
//! escapes, alternation, `(...)` and `(?:...)` groups, `?`, `*`, `+` and
//! bounded `{m}`, `{m,}`, `{m,n}`. A leading `^` and a trailing `$` are
//! accepted because a constraint always matches the whole output. Anything
//! else (`.`, negated classes, lazy quantifiers, anchors inside the pattern,
//! backreferences, word boundaries, lookaround, other escapes) is
//! `Unsupported`.
//!
//! Supported JSON Schema subset: `type` of `object` (with `properties`,
//! `required`, `additionalProperties` absent or `false`), `string`, `integer`,
//! `number`, `boolean`, `null`, `array` (with a single `items` schema), and
//! `enum`/`const` over literal values. Annotation keywords (`title`,
//! `description`, `$schema`, `$id`, `$comment`, `default`, `examples`) are
//! ignored. Any other keyword is `Unsupported`. Output is compact JSON (no
//! insignificant whitespace), object members are emitted in key order, and
//! optional properties may be omitted. Properties not declared in
//! `properties` are never emitted, so every output validates against the
//! declared schema.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use crate::TokenId;
use crate::generation::GenerationParameters;
use crate::inference_api::InferenceApiError;
use crate::sampling::AllowedTokens;
use crate::tokenizer::{DecodeInput, Tokenizer};

/// Logit value written for a token the grammar does not allow.
pub const MASKED_LOGIT: f32 = f32::NEG_INFINITY;

const DEAD_STATE: u32 = u32::MAX;

/// Explicit compilation and caching budgets. Exceeding any of them is a
/// structured error, never a truncated automaton.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstraintBudgets {
    /// Longest regex pattern or JSON Schema text, in bytes.
    pub max_source_bytes: usize,
    /// Most NFA states built from the grammar.
    pub max_nfa_states: usize,
    /// Most DFA states after subset construction.
    pub max_dfa_states: usize,
    /// Largest bound accepted in `{m,n}` and nesting limit for groups and
    /// schema objects/arrays.
    pub max_repeat: u32,
    /// Deepest group nesting (regex) or schema nesting (JSON Schema).
    pub max_nesting: usize,
    /// Most per-state token masks kept at once; the cache is cleared when it
    /// would exceed this.
    pub max_mask_cache_states: usize,
}

impl Default for ConstraintBudgets {
    fn default() -> Self {
        Self {
            max_source_bytes: 4096,
            max_nfa_states: 16_384,
            max_dfa_states: 2_048,
            max_repeat: 128,
            max_nesting: 16,
            max_mask_cache_states: 256,
        }
    }
}

/// The grammar a request asks its output to follow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputGrammar {
    /// A regex in the supported subset, matched against the whole output.
    Regex(String),
    /// A JSON Schema document in the supported subset.
    JsonSchema(String),
    /// An EBNF grammar in the supported subset (see [`crate::output_grammar`]),
    /// matched against the whole output.
    Ebnf(String),
}

/// Token id to bytes, indexed by token id (which is the logits index, since
/// constrained requests need a vocabulary starting at token id 0). An empty
/// entry is a token the grammar can never emit (special or undecodable).
#[derive(Clone, PartialEq, Eq)]
pub struct TokenVocabulary {
    token_bytes: Vec<Box<[u8]>>,
}

impl fmt::Debug for TokenVocabulary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TokenVocabulary")
            .field("tokens", &self.token_bytes.len())
            .finish()
    }
}

impl TokenVocabulary {
    /// Builds a vocabulary from one byte string per token id.
    pub fn new(token_bytes: Vec<Vec<u8>>) -> Result<Self, OutputConstraintError> {
        if u32::try_from(token_bytes.len()).is_err() {
            return Err(OutputConstraintError::VocabularyInvalid {
                reason: "vocabulary is larger than the token id space".into(),
            });
        }
        Ok(Self {
            token_bytes: token_bytes.into_iter().map(Vec::into_boxed_slice).collect(),
        })
    }

    /// Number of tokens (the logits length the vocabulary must match).
    pub fn len(&self) -> usize {
        self.token_bytes.len()
    }

    /// Whether the vocabulary is empty.
    pub fn is_empty(&self) -> bool {
        self.token_bytes.is_empty()
    }

    /// The bytes token `token` emits (empty when it can never be emitted).
    pub fn bytes(&self, token: usize) -> &[u8] {
        self.token_bytes
            .get(token)
            .map_or(&[][..], |bytes| bytes.as_ref())
    }
}

/// An output constraint carried on [`GenerationParameters`]. `vocabulary` is
/// bound by the runtime from the request's tokenizer before generation (see
/// [`bind_vocabulary`]); a constraint without one is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputConstraint {
    pub grammar: OutputGrammar,
    pub budgets: ConstraintBudgets,
    pub vocabulary: Option<Arc<TokenVocabulary>>,
}

impl OutputConstraint {
    /// A regex constraint under the default budgets, with no vocabulary yet.
    pub fn regex(pattern: impl Into<String>) -> Self {
        Self {
            grammar: OutputGrammar::Regex(pattern.into()),
            budgets: ConstraintBudgets::default(),
            vocabulary: None,
        }
    }

    /// A JSON Schema constraint under the default budgets, with no vocabulary
    /// yet.
    pub fn json_schema(schema: impl Into<String>) -> Self {
        Self {
            grammar: OutputGrammar::JsonSchema(schema.into()),
            budgets: ConstraintBudgets::default(),
            vocabulary: None,
        }
    }

    /// An EBNF grammar constraint under the default budgets, with no
    /// vocabulary yet.
    pub fn ebnf(text: impl Into<String>) -> Self {
        Self {
            grammar: OutputGrammar::Ebnf(text.into()),
            budgets: ConstraintBudgets::default(),
            vocabulary: None,
        }
    }
}

/// Why a constraint cannot be compiled, or what the request did to violate
/// it. Each variant names the item responsible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputConstraintError {
    /// A grammar feature outside the supported subset.
    Unsupported { feature: String },
    /// A compilation budget was exhausted.
    BudgetExceeded { budget: &'static str, limit: usize },
    /// The grammar is malformed or contradicts itself.
    InvalidGrammar { reason: String },
    /// The grammar matches nothing.
    EmptyLanguage,
    /// The vocabulary is unusable for this constraint.
    VocabularyInvalid { reason: String },
    /// No token keeps the output on the grammar in this state.
    NoValidToken { state: u32, accepting: bool },
    /// A token was committed that the grammar does not allow.
    TokenRejected { token_id: TokenId },
    /// EOS was committed in a state that does not accept.
    EosNotAccepting { state: u32 },
}

impl fmt::Display for OutputConstraintError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { feature } => {
                write!(
                    formatter,
                    "output constraint feature is unsupported: {feature}"
                )
            }
            Self::BudgetExceeded { budget, limit } => {
                write!(
                    formatter,
                    "output constraint budget '{budget}' exceeded (limit {limit})"
                )
            }
            Self::InvalidGrammar { reason } => {
                write!(formatter, "output constraint grammar is invalid: {reason}")
            }
            Self::EmptyLanguage => formatter.write_str("output constraint matches no output"),
            Self::VocabularyInvalid { reason } => {
                write!(
                    formatter,
                    "output constraint vocabulary is invalid: {reason}"
                )
            }
            Self::NoValidToken { state, accepting } => write!(
                formatter,
                "no valid token in output constraint state {state} (accepting: {accepting})"
            ),
            Self::TokenRejected { token_id } => {
                write!(
                    formatter,
                    "token {token_id} is not allowed by the output constraint"
                )
            }
            Self::EosNotAccepting { state } => write!(
                formatter,
                "EOS committed in output constraint state {state}, which does not accept"
            ),
        }
    }
}

impl std::error::Error for OutputConstraintError {}

impl From<OutputConstraintError> for InferenceApiError {
    fn from(error: OutputConstraintError) -> Self {
        match error {
            OutputConstraintError::Unsupported { feature } => InferenceApiError::Unsupported {
                reason: format!("output constraint feature is unsupported: {feature}"),
            },
            OutputConstraintError::NoValidToken { .. }
            | OutputConstraintError::TokenRejected { .. }
            | OutputConstraintError::EosNotAccepting { .. } => {
                InferenceApiError::GenerationFailed {
                    reason: error.to_string(),
                }
            }
            other => InferenceApiError::GenerationRejected {
                reason: other.to_string(),
            },
        }
    }
}

pub(crate) type ParseResult<T> = Result<T, OutputConstraintError>;

/// A byte set as a 256-bit bitmap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ByteSet([u64; 4]);

impl ByteSet {
    pub(crate) fn insert(&mut self, byte: u8) {
        self.0[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }

    fn remove(&mut self, byte: u8) {
        self.0[usize::from(byte >> 6)] &= !(1u64 << (byte & 63));
    }

    fn contains(&self, byte: u8) -> bool {
        self.0[usize::from(byte >> 6)] & (1u64 << (byte & 63)) != 0
    }

    pub(crate) fn insert_range(&mut self, low: u8, high: u8) {
        for byte in low..=high {
            self.insert(byte);
        }
    }

    pub(crate) fn union_with(&mut self, other: &ByteSet) {
        for (word, other_word) in self.0.iter_mut().zip(other.0.iter()) {
            *word |= other_word;
        }
    }

    fn of(bytes: &[u8]) -> Self {
        let mut set = Self::default();
        for &byte in bytes {
            set.insert(byte);
        }
        set
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().all(|word| *word == 0)
    }
}

/// The grammar as a tree over bytes. Both front ends (regex and JSON Schema)
/// produce this, and one builder compiles it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Node {
    Empty,
    Literal(Vec<u8>),
    Class(ByteSet),
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
    },
    /// `{` members `}`; a required member must be present, an optional one may
    /// be omitted. Members are emitted in this order.
    Object(Vec<Member>),
    /// `[` (item (`,` item)*)? `]`.
    Array(Box<Node>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Member {
    /// The JSON key with its quotes and the following colon.
    key: Vec<u8>,
    value: Node,
    required: bool,
}

fn ascii_class(bytes: &[u8]) -> Node {
    Node::Class(ByteSet::of(bytes))
}

fn range_class(low: u8, high: u8) -> Node {
    let mut set = ByteSet::default();
    set.insert_range(low, high);
    Node::Class(set)
}

pub(crate) fn digit_set() -> ByteSet {
    let mut set = ByteSet::default();
    set.insert_range(b'0', b'9');
    set
}

pub(crate) fn word_set() -> ByteSet {
    let mut set = ByteSet::default();
    set.insert_range(b'a', b'z');
    set.insert_range(b'A', b'Z');
    set.insert_range(b'0', b'9');
    set.insert(b'_');
    set
}

pub(crate) fn space_set() -> ByteSet {
    ByteSet::of(b" \t\n\r\x0b\x0c")
}

// ---------------------------------------------------------------------------
// Regex front end.
// ---------------------------------------------------------------------------

enum Escaped {
    Set(ByteSet),
    Char(char),
}

enum ClassItem {
    Set(ByteSet),
    Char(char),
}

struct RegexParser<'a> {
    chars: Vec<char>,
    pos: usize,
    pub(crate) budgets: &'a ConstraintBudgets,
}

impl RegexParser<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn invalid(&self, reason: &str) -> OutputConstraintError {
        OutputConstraintError::InvalidGrammar {
            reason: format!("regex character {}: {reason}", self.pos),
        }
    }

    fn unsupported(feature: impl Into<String>) -> OutputConstraintError {
        OutputConstraintError::Unsupported {
            feature: feature.into(),
        }
    }

    fn alternation(&mut self, depth: usize) -> ParseResult<Node> {
        let mut branches = vec![self.concatenation(depth)?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.concatenation(depth)?);
        }
        if branches.len() == 1 {
            Ok(branches.remove(0))
        } else {
            Ok(Node::Alt(branches))
        }
    }

    fn concatenation(&mut self, depth: usize) -> ParseResult<Node> {
        let mut items = Vec::new();
        loop {
            match self.peek() {
                None | Some('|') | Some(')') => break,
                // A trailing `$` at the top level is the end anchor.
                Some('$') if depth == 0 && self.pos + 1 == self.chars.len() => break,
                Some(_) => {}
            }
            let atom = self.atom(depth)?;
            items.push(self.quantified(atom)?);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.remove(0),
            _ => Node::Seq(items),
        })
    }

    fn atom(&mut self, depth: usize) -> ParseResult<Node> {
        let Some(character) = self.peek() else {
            return Err(self.invalid("missing operand"));
        };
        match character {
            '(' => self.group(depth),
            '[' => self.class().map(Node::Class),
            '\\' => {
                self.pos += 1;
                Ok(match self.escape()? {
                    Escaped::Set(set) => Node::Class(set),
                    Escaped::Char(literal) => literal_node(literal),
                })
            }
            '.' => Err(Self::unsupported(
                "'.' wildcard (spell out a class instead)",
            )),
            '*' | '+' | '?' => Err(self.invalid("quantifier without an operand")),
            '{' => Err(self.invalid("'{' without an operand (escape it as \\{)")),
            '^' | '$' => Err(Self::unsupported("anchor inside a pattern")),
            ')' => Err(self.invalid("unbalanced ')'")),
            other => {
                self.pos += 1;
                Ok(literal_node(other))
            }
        }
    }

    fn group(&mut self, depth: usize) -> ParseResult<Node> {
        self.pos += 1;
        if depth + 1 > self.budgets.max_nesting {
            return Err(OutputConstraintError::BudgetExceeded {
                budget: "regex nesting",
                limit: self.budgets.max_nesting,
            });
        }
        if self.peek() == Some('?') {
            if self.peek_at(1) == Some(':') {
                self.pos += 2;
            } else {
                return Err(Self::unsupported("group modifier other than (?:"));
            }
        }
        let inner = self.alternation(depth + 1)?;
        if self.peek() != Some(')') {
            return Err(self.invalid("unclosed group"));
        }
        self.pos += 1;
        Ok(inner)
    }

    fn quantified(&mut self, atom: Node) -> ParseResult<Node> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some('{') => self.bounds()?,
            _ => return Ok(atom),
        };
        if self.peek() == Some('?') {
            return Err(Self::unsupported("lazy quantifier"));
        }
        if matches!(self.peek(), Some('*' | '+' | '?' | '{')) {
            return Err(self.invalid("stacked quantifier"));
        }
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
        })
    }

    fn bounds(&mut self) -> ParseResult<(u32, Option<u32>)> {
        self.pos += 1;
        let min = self
            .number()
            .ok_or_else(|| self.invalid("missing lower bound in {m,n}"))?;
        let max = if self.peek() == Some(',') {
            self.pos += 1;
            self.number()
        } else {
            Some(min)
        };
        if self.peek() != Some('}') {
            return Err(self.invalid("unterminated {m,n}"));
        }
        self.pos += 1;
        let limit = self.budgets.max_repeat;
        let largest = max.unwrap_or(min).max(min);
        if largest > limit {
            return Err(OutputConstraintError::BudgetExceeded {
                budget: "regex repeat bound",
                limit: usize::try_from(limit).unwrap_or(usize::MAX),
            });
        }
        if max.is_some_and(|max| max < min) {
            return Err(self.invalid("{m,n} with n below m"));
        }
        Ok((min, max))
    }

    fn number(&mut self) -> Option<u32> {
        let start = self.pos;
        let mut value: u32 = 0;
        while let Some(digit) = self.peek().and_then(|c| c.to_digit(10)) {
            value = value.saturating_mul(10).saturating_add(digit);
            self.pos += 1;
        }
        (self.pos > start).then_some(value)
    }

    fn escape(&mut self) -> ParseResult<Escaped> {
        let Some(character) = self.peek() else {
            return Err(self.invalid("trailing backslash"));
        };
        self.pos += 1;
        Ok(match character {
            'd' => Escaped::Set(digit_set()),
            'w' => Escaped::Set(word_set()),
            's' => Escaped::Set(space_set()),
            'n' => Escaped::Char('\n'),
            't' => Escaped::Char('\t'),
            'r' => Escaped::Char('\r'),
            'D' | 'W' | 'S' => {
                return Err(Self::unsupported(format!(
                    "negated class escape \\{character}"
                )));
            }
            'b' | 'B' => return Err(Self::unsupported("word boundary \\b or \\B")),
            '1'..='9' => return Err(Self::unsupported("backreference")),
            c if c.is_ascii_alphanumeric() => {
                return Err(Self::unsupported(format!("escape \\{c}")));
            }
            other => Escaped::Char(other),
        })
    }

    fn class_item(&mut self) -> ParseResult<ClassItem> {
        let Some(character) = self.peek() else {
            return Err(self.invalid("unclosed class"));
        };
        self.pos += 1;
        if character == '\\' {
            return Ok(match self.escape()? {
                Escaped::Set(set) => ClassItem::Set(set),
                Escaped::Char(literal) => ClassItem::Char(literal),
            });
        }
        Ok(ClassItem::Char(character))
    }

    fn class(&mut self) -> ParseResult<ByteSet> {
        self.pos += 1;
        if self.peek() == Some('^') {
            return Err(Self::unsupported("negated class [^...]"));
        }
        let mut set = ByteSet::default();
        loop {
            match self.peek() {
                None => return Err(self.invalid("unclosed class")),
                Some(']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => {}
            }
            match self.class_item()? {
                ClassItem::Set(member) => set.union_with(&member),
                ClassItem::Char(low) => {
                    if self.peek() == Some('-') && self.peek_at(1).is_some_and(|c| c != ']') {
                        self.pos += 1;
                        let ClassItem::Char(high) = self.class_item()? else {
                            return Err(self.invalid("class escape used as a range end"));
                        };
                        if !low.is_ascii() || !high.is_ascii() {
                            return Err(Self::unsupported("non-ASCII class range"));
                        }
                        if low > high {
                            return Err(self.invalid("reversed class range"));
                        }
                        set.insert_range(low as u8, high as u8);
                    } else {
                        if !low.is_ascii() {
                            return Err(Self::unsupported("non-ASCII character in a class"));
                        }
                        set.insert(low as u8);
                    }
                }
            }
        }
        if set.is_empty() {
            return Err(self.invalid("empty class"));
        }
        Ok(set)
    }
}

fn literal_node(character: char) -> Node {
    let mut buffer = [0u8; 4];
    Node::Literal(character.encode_utf8(&mut buffer).as_bytes().to_vec())
}

fn parse_regex(pattern: &str, budgets: &ConstraintBudgets) -> ParseResult<Node> {
    if pattern.len() > budgets.max_source_bytes {
        return Err(OutputConstraintError::BudgetExceeded {
            budget: "source bytes",
            limit: budgets.max_source_bytes,
        });
    }
    let mut parser = RegexParser {
        chars: pattern.chars().collect(),
        pos: 0,
        budgets,
    };
    if parser.peek() == Some('^') {
        parser.pos += 1;
    }
    let node = parser.alternation(0)?;
    if parser.peek() == Some('$') && parser.pos + 1 == parser.chars.len() {
        parser.pos += 1;
    }
    if parser.pos != parser.chars.len() {
        return Err(parser.invalid("unbalanced ')'"));
    }
    Ok(node)
}

// ---------------------------------------------------------------------------
// JSON Schema front end.
// ---------------------------------------------------------------------------

const ANNOTATION_KEYWORDS: &[&str] = &[
    "$schema",
    "$id",
    "$comment",
    "title",
    "description",
    "default",
    "examples",
];

const CONSTRAINT_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
];

fn schema_node(
    value: &serde_json::Value,
    depth: usize,
    budgets: &ConstraintBudgets,
) -> ParseResult<Node> {
    if depth > budgets.max_nesting {
        return Err(OutputConstraintError::BudgetExceeded {
            budget: "schema nesting",
            limit: budgets.max_nesting,
        });
    }
    let Some(object) = value.as_object() else {
        return Err(OutputConstraintError::Unsupported {
            feature: "boolean or non-object schema".into(),
        });
    };
    for key in object.keys() {
        let known = ANNOTATION_KEYWORDS.contains(&key.as_str())
            || CONSTRAINT_KEYWORDS.contains(&key.as_str());
        if !known {
            return Err(OutputConstraintError::Unsupported {
                feature: format!("keyword '{key}'"),
            });
        }
    }
    let literal_values: Option<Vec<&serde_json::Value>> =
        match (object.get("enum"), object.get("const")) {
            (Some(_), Some(_)) => {
                return Err(OutputConstraintError::InvalidGrammar {
                    reason: "enum and const in one schema".into(),
                });
            }
            (Some(serde_json::Value::Array(values)), None) => {
                if values.is_empty() {
                    return Err(OutputConstraintError::InvalidGrammar {
                        reason: "enum must not be empty".into(),
                    });
                }
                Some(values.iter().collect())
            }
            (Some(_), None) => {
                return Err(OutputConstraintError::InvalidGrammar {
                    reason: "enum must be an array".into(),
                });
            }
            (None, Some(value)) => Some(vec![value]),
            (None, None) => None,
        };
    if let Some(values) = literal_values {
        return enumeration_node(object, &values);
    }
    let type_name = match object.get("type") {
        Some(serde_json::Value::String(name)) => name.as_str(),
        Some(_) => {
            return Err(OutputConstraintError::Unsupported {
                feature: "type union or non-string type".into(),
            });
        }
        None => {
            return Err(OutputConstraintError::Unsupported {
                feature: "schema without a type".into(),
            });
        }
    };
    match type_name {
        "string" => Ok(json_string_node()),
        "integer" => Ok(json_integer_node()),
        "number" => Ok(json_number_node()),
        "boolean" => Ok(Node::Alt(vec![
            Node::Literal(b"true".to_vec()),
            Node::Literal(b"false".to_vec()),
        ])),
        "null" => Ok(Node::Literal(b"null".to_vec())),
        "object" => object_node(object, depth, budgets),
        "array" => {
            let items = object
                .get("items")
                .ok_or_else(|| OutputConstraintError::Unsupported {
                    feature: "array without items".into(),
                })?;
            if !items.is_object() {
                return Err(OutputConstraintError::Unsupported {
                    feature: "array items other than a single schema".into(),
                });
            }
            Ok(Node::Array(Box::new(schema_node(
                items,
                depth + 1,
                budgets,
            )?)))
        }
        other => Err(OutputConstraintError::Unsupported {
            feature: format!("type '{other}'"),
        }),
    }
}

fn enumeration_node(
    object: &serde_json::Map<String, serde_json::Value>,
    values: &[&serde_json::Value],
) -> ParseResult<Node> {
    if ["properties", "required", "items", "additionalProperties"]
        .iter()
        .any(|keyword| object.contains_key(*keyword))
    {
        return Err(OutputConstraintError::Unsupported {
            feature: "enum or const combined with object or array keywords".into(),
        });
    }
    match object.get("type") {
        None => {}
        Some(serde_json::Value::String(type_name)) => {
            for value in values {
                if !value_matches_type(value, type_name) {
                    return Err(OutputConstraintError::InvalidGrammar {
                        reason: format!("enum value does not match type '{type_name}'"),
                    });
                }
            }
        }
        // A type union (or any non-string `type`) is not supported anywhere
        // else, and an enum must not slip past that restriction.
        Some(_) => {
            return Err(OutputConstraintError::Unsupported {
                feature: "enum or const combined with a type union".into(),
            });
        }
    }
    let mut alternatives = Vec::with_capacity(values.len());
    for value in values {
        let text = serde_json::to_string(value).map_err(|error| {
            OutputConstraintError::InvalidGrammar {
                reason: format!("enum value is not serializable: {error}"),
            }
        })?;
        alternatives.push(Node::Literal(text.into_bytes()));
    }
    Ok(if alternatives.len() == 1 {
        alternatives.remove(0)
    } else {
        Node::Alt(alternatives)
    })
}

fn value_matches_type(value: &serde_json::Value, type_name: &str) -> bool {
    match type_name {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        _ => false,
    }
}

fn object_node(
    object: &serde_json::Map<String, serde_json::Value>,
    depth: usize,
    budgets: &ConstraintBudgets,
) -> ParseResult<Node> {
    match object.get("additionalProperties") {
        None | Some(serde_json::Value::Bool(false)) => {}
        Some(_) => {
            return Err(OutputConstraintError::Unsupported {
                feature: "additionalProperties other than false".into(),
            });
        }
    }
    let empty = serde_json::Map::new();
    let properties = match object.get("properties") {
        None => &empty,
        Some(serde_json::Value::Object(properties)) => properties,
        Some(_) => {
            return Err(OutputConstraintError::InvalidGrammar {
                reason: "properties must be an object".into(),
            });
        }
    };
    let mut required = BTreeSet::new();
    match object.get("required") {
        None => {}
        Some(serde_json::Value::Array(names)) => {
            for name in names {
                let Some(name) = name.as_str() else {
                    return Err(OutputConstraintError::InvalidGrammar {
                        reason: "required must list property names".into(),
                    });
                };
                required.insert(name);
            }
        }
        Some(_) => {
            return Err(OutputConstraintError::InvalidGrammar {
                reason: "required must be an array".into(),
            });
        }
    }
    for name in &required {
        if !properties.contains_key(*name) {
            return Err(OutputConstraintError::InvalidGrammar {
                reason: format!("required property '{name}' is not declared in properties"),
            });
        }
    }
    let mut members = Vec::with_capacity(properties.len());
    for (name, sub_schema) in properties {
        let mut key = serde_json::to_string(name)
            .map_err(|error| OutputConstraintError::InvalidGrammar {
                reason: format!("property name is not serializable: {error}"),
            })?
            .into_bytes();
        key.push(b':');
        members.push(Member {
            key,
            value: schema_node(sub_schema, depth + 1, budgets)?,
            required: required.contains(name.as_str()),
        });
    }
    Ok(Node::Object(members))
}

fn json_string_node() -> Node {
    let mut plain = ByteSet::default();
    plain.insert_range(0x20, 0x7e);
    plain.remove(b'"');
    plain.remove(b'\\');
    let mut hex = ByteSet::default();
    hex.insert_range(b'0', b'9');
    hex.insert_range(b'a', b'f');
    hex.insert_range(b'A', b'F');
    let mut hex_without_d = hex;
    hex_without_d.remove(b'd');
    hex_without_d.remove(b'D');
    let surrogate_prefix = ByteSet::of(b"dD");
    let mut high_range = ByteSet::default();
    high_range.insert_range(b'0', b'7');
    let utf8_sequences = vec![
        Node::Seq(vec![range_class(0xc2, 0xdf), range_class(0x80, 0xbf)]),
        Node::Seq(vec![
            range_class(0xe0, 0xe0),
            range_class(0xa0, 0xbf),
            range_class(0x80, 0xbf),
        ]),
        Node::Seq(vec![
            range_class(0xe1, 0xec),
            range_class(0x80, 0xbf),
            range_class(0x80, 0xbf),
        ]),
        Node::Seq(vec![
            range_class(0xed, 0xed),
            range_class(0x80, 0x9f),
            range_class(0x80, 0xbf),
        ]),
        Node::Seq(vec![
            range_class(0xee, 0xef),
            range_class(0x80, 0xbf),
            range_class(0x80, 0xbf),
        ]),
        Node::Seq(vec![
            range_class(0xf0, 0xf0),
            range_class(0x90, 0xbf),
            range_class(0x80, 0xbf),
            range_class(0x80, 0xbf),
        ]),
        Node::Seq(vec![
            range_class(0xf1, 0xf3),
            range_class(0x80, 0xbf),
            range_class(0x80, 0xbf),
            range_class(0x80, 0xbf),
        ]),
        Node::Seq(vec![
            range_class(0xf4, 0xf4),
            range_class(0x80, 0x8f),
            range_class(0x80, 0xbf),
            range_class(0x80, 0xbf),
        ]),
    ];
    let mut alternatives = vec![Node::Class(plain)];
    alternatives.extend(utf8_sequences);
    alternatives.push(Node::Seq(vec![
        Node::Literal(b"\\".to_vec()),
        ascii_class(b"\"\\/bfnrt"),
    ]));
    // `\u` escapes that never form a surrogate: a lone surrogate is not valid
    // JSON text. Code units D800-DFFF are excluded by the `d`/`D` split.
    alternatives.push(Node::Seq(vec![
        Node::Literal(b"\\u".to_vec()),
        Node::Class(hex_without_d),
        Node::Repeat {
            node: Box::new(Node::Class(hex)),
            min: 3,
            max: Some(3),
        },
    ]));
    alternatives.push(Node::Seq(vec![
        Node::Literal(b"\\u".to_vec()),
        Node::Class(surrogate_prefix),
        Node::Class(high_range),
        Node::Repeat {
            node: Box::new(Node::Class(hex)),
            min: 2,
            max: Some(2),
        },
    ]));
    Node::Seq(vec![
        Node::Literal(b"\"".to_vec()),
        Node::Repeat {
            node: Box::new(Node::Alt(alternatives)),
            min: 0,
            max: None,
        },
        Node::Literal(b"\"".to_vec()),
    ])
}

fn json_digits() -> Node {
    Node::Repeat {
        node: Box::new(range_class(b'0', b'9')),
        min: 1,
        max: None,
    }
}

fn json_integer_node() -> Node {
    Node::Seq(vec![
        Node::Repeat {
            node: Box::new(ascii_class(b"-")),
            min: 0,
            max: Some(1),
        },
        Node::Alt(vec![
            Node::Literal(b"0".to_vec()),
            Node::Seq(vec![
                range_class(b'1', b'9'),
                Node::Repeat {
                    node: Box::new(range_class(b'0', b'9')),
                    min: 0,
                    max: None,
                },
            ]),
        ]),
    ])
}

fn json_number_node() -> Node {
    let fraction = Node::Repeat {
        node: Box::new(Node::Seq(vec![Node::Literal(b".".to_vec()), json_digits()])),
        min: 0,
        max: Some(1),
    };
    let exponent = Node::Repeat {
        node: Box::new(Node::Seq(vec![
            ascii_class(b"eE"),
            Node::Repeat {
                node: Box::new(ascii_class(b"+-")),
                min: 0,
                max: Some(1),
            },
            // At most two exponent digits: a longer exponent is valid JSON
            // text but overflows f64 in common parsers, so it is not emitted.
            Node::Repeat {
                node: Box::new(range_class(b'0', b'9')),
                min: 1,
                max: Some(2),
            },
        ])),
        min: 0,
        max: Some(1),
    };
    Node::Seq(vec![json_integer_node(), fraction, exponent])
}

// ---------------------------------------------------------------------------
// Automaton construction.
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(crate) struct NfaState {
    pub(crate) epsilon: Vec<u32>,
    edges: Vec<(ByteSet, u32)>,
}

/// Builds the NFA by continuation: `build(node, next)` returns the entry state
/// of a machine that matches `node` and then continues at `next`. Shared
/// continuations are referenced, never copied, which keeps optional object
/// members and array loops linear in size.
pub(crate) struct NfaBuilder<'a> {
    pub(crate) states: Vec<NfaState>,
    pub(crate) budgets: &'a ConstraintBudgets,
}

impl NfaBuilder<'_> {
    pub(crate) fn state(&mut self) -> ParseResult<u32> {
        if self.states.len() >= self.budgets.max_nfa_states {
            return Err(OutputConstraintError::BudgetExceeded {
                budget: "nfa states",
                limit: self.budgets.max_nfa_states,
            });
        }
        let index = u32::try_from(self.states.len()).map_err(|_| {
            OutputConstraintError::BudgetExceeded {
                budget: "nfa states",
                limit: self.budgets.max_nfa_states,
            }
        })?;
        self.states.push(NfaState::default());
        Ok(index)
    }

    fn literal(&mut self, bytes: &[u8], next: u32) -> ParseResult<u32> {
        let mut current = next;
        for &byte in bytes.iter().rev() {
            let state = self.state()?;
            self.states[state as usize]
                .edges
                .push((ByteSet::of(&[byte]), current));
            current = state;
        }
        Ok(current)
    }

    pub(crate) fn build(&mut self, node: &Node, next: u32) -> ParseResult<u32> {
        match node {
            Node::Empty => Ok(next),
            Node::Literal(bytes) => self.literal(bytes, next),
            Node::Class(set) => {
                let state = self.state()?;
                self.states[state as usize].edges.push((*set, next));
                Ok(state)
            }
            Node::Seq(items) => {
                let mut current = next;
                for item in items.iter().rev() {
                    current = self.build(item, current)?;
                }
                Ok(current)
            }
            Node::Alt(branches) => {
                let state = self.state()?;
                for branch in branches {
                    let entry = self.build(branch, next)?;
                    self.states[state as usize].epsilon.push(entry);
                }
                Ok(state)
            }
            Node::Repeat { node, min, max } => {
                let mut current = match max {
                    None => {
                        let looping = self.state()?;
                        let body = self.build(node, looping)?;
                        self.states[looping as usize].epsilon = vec![body, next];
                        looping
                    }
                    Some(max) => {
                        let mut rest = next;
                        for _ in *min..*max {
                            let body = self.build(node, rest)?;
                            let optional = self.state()?;
                            self.states[optional as usize].epsilon = vec![next, body];
                            rest = optional;
                        }
                        rest
                    }
                };
                for _ in 0..*min {
                    current = self.build(node, current)?;
                }
                Ok(current)
            }
            Node::Array(item) => {
                let close = self.literal(b"]", next)?;
                let after_item = self.state()?;
                let item_then_loop = self.build(item, after_item)?;
                let more = self.literal(b",", item_then_loop)?;
                self.states[after_item as usize].epsilon = vec![more, close];
                let first_item = self.build(item, after_item)?;
                let body = self.state()?;
                self.states[body as usize].epsilon = vec![close, first_item];
                self.literal(b"[", body)
            }
            Node::Object(members) => {
                let close = self.literal(b"}", next)?;
                // `after[c]`: entry of the members from some index on, where
                // `c` says whether a member has already been emitted (and so a
                // comma separator is due before the next one).
                let mut after = [close, close];
                for member in members.iter().rev() {
                    let mut current = [0u32; 2];
                    for comma in [false, true] {
                        let continuation_present = after[1];
                        let value_entry = self.build(&member.value, continuation_present)?;
                        let with_key = self.literal(&member.key, value_entry)?;
                        let separator: &[u8] = if comma { b"," } else { b"" };
                        let present = self.literal(separator, with_key)?;
                        let slot = usize::from(comma);
                        current[slot] = if member.required {
                            present
                        } else {
                            let optional = self.state()?;
                            self.states[optional as usize].epsilon = vec![after[slot], present];
                            optional
                        };
                    }
                    after = current;
                }
                self.literal(b"{", after[0])
            }
        }
    }
}

/// A deterministic byte automaton over `u32` state indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledConstraint {
    transitions: Vec<u32>,
    accepting: Vec<bool>,
    start: u32,
}

impl CompiledConstraint {
    /// Number of live DFA states after pruning.
    pub fn state_count(&self) -> usize {
        self.accepting.len()
    }

    /// The start state.
    pub fn start(&self) -> u32 {
        self.start
    }

    /// Whether `state` accepts (the output so far is a complete match).
    pub fn is_accepting(&self, state: u32) -> bool {
        self.accepting.get(state as usize).copied().unwrap_or(false)
    }

    /// The state after `byte` from `state`, or `None` when the byte leaves the
    /// grammar.
    pub fn step(&self, state: u32, byte: u8) -> Option<u32> {
        if state == DEAD_STATE {
            return None;
        }
        let next = self.transitions[state as usize * 256 + usize::from(byte)];
        (next != DEAD_STATE).then_some(next)
    }

    /// The state after all of `bytes` from `state`, or `None` when they leave
    /// the grammar.
    pub fn run(&self, state: u32, bytes: &[u8]) -> Option<u32> {
        bytes
            .iter()
            .try_fold(state, |current, &byte| self.step(current, byte))
    }

    /// Whether `bytes` match the whole grammar.
    pub fn matches(&self, bytes: &[u8]) -> bool {
        self.run(self.start, bytes)
            .is_some_and(|state| self.is_accepting(state))
    }

    /// Checks the invariants the rest of the runtime relies on.
    pub fn validate(&self) -> ParseResult<()> {
        let count = self.accepting.len();
        let well_formed = self.transitions.len() == count * 256
            && (self.start as usize) < count
            && self
                .transitions
                .iter()
                .all(|next| *next == DEAD_STATE || (*next as usize) < count);
        if well_formed {
            Ok(())
        } else {
            Err(OutputConstraintError::InvalidGrammar {
                reason: "compiled automaton failed validation".into(),
            })
        }
    }
}

pub(crate) fn determinize(
    nfa: &[NfaState],
    start: u32,
    accept: u32,
    budgets: &ConstraintBudgets,
) -> ParseResult<(Vec<u32>, Vec<bool>)> {
    let mut stamps = vec![0u32; nfa.len()];
    let mut generation = 0u32;
    let mut close = |seeds: &[u32]| -> Vec<u32> {
        generation = generation.wrapping_add(1);
        let mut out = Vec::new();
        let mut stack = seeds.to_vec();
        while let Some(state) = stack.pop() {
            let slot = state as usize;
            if stamps[slot] == generation {
                continue;
            }
            stamps[slot] = generation;
            out.push(state);
            stack.extend(nfa[slot].epsilon.iter().copied());
        }
        out.sort_unstable();
        out
    };
    let start_set = close(&[start]);
    let mut accepting = vec![start_set.binary_search(&accept).is_ok()];
    let mut index: HashMap<Vec<u32>, u32> = HashMap::from([(start_set.clone(), 0)]);
    let mut sets = vec![start_set];
    let mut transitions = vec![DEAD_STATE; 256];
    let mut current = 0usize;
    while current < sets.len() {
        let members = sets[current].clone();
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 256];
        for &member in &members {
            for (set, target) in &nfa[member as usize].edges {
                for byte in 0..=255u8 {
                    if set.contains(byte) {
                        buckets[usize::from(byte)].push(*target);
                    }
                }
            }
        }
        for (byte, targets) in buckets.iter_mut().enumerate() {
            if targets.is_empty() {
                continue;
            }
            targets.sort_unstable();
            targets.dedup();
            let set = close(targets);
            let id = if let Some(&existing) = index.get(&set) {
                existing
            } else {
                if sets.len() >= budgets.max_dfa_states {
                    return Err(OutputConstraintError::BudgetExceeded {
                        budget: "dfa states",
                        limit: budgets.max_dfa_states,
                    });
                }
                let id = u32::try_from(sets.len()).map_err(|_| {
                    OutputConstraintError::BudgetExceeded {
                        budget: "dfa states",
                        limit: budgets.max_dfa_states,
                    }
                })?;
                accepting.push(set.binary_search(&accept).is_ok());
                index.insert(set.clone(), id);
                sets.push(set);
                transitions.extend(std::iter::repeat_n(DEAD_STATE, 256));
                id
            };
            transitions[current * 256 + byte] = id;
        }
        current += 1;
    }
    Ok((transitions, accepting))
}

/// Drops states that cannot reach an accepting state, so that every remaining
/// state has a continuation and a missing transition means "leaves the grammar".
pub(crate) fn prune(
    transitions: Vec<u32>,
    accepting: Vec<bool>,
) -> ParseResult<CompiledConstraint> {
    let count = accepting.len();
    let mut reverse: Vec<Vec<u32>> = vec![Vec::new(); count];
    for state in 0..count {
        for byte in 0..256 {
            let next = transitions[state * 256 + byte];
            if next != DEAD_STATE {
                reverse[next as usize].push(state as u32);
            }
        }
    }
    let mut alive = vec![false; count];
    let mut stack = Vec::new();
    for (state, accepts) in accepting.iter().enumerate() {
        if *accepts {
            alive[state] = true;
            stack.push(state);
        }
    }
    while let Some(state) = stack.pop() {
        for &previous in &reverse[state] {
            if !alive[previous as usize] {
                alive[previous as usize] = true;
                stack.push(previous as usize);
            }
        }
    }
    if !alive.first().copied().unwrap_or(false) {
        return Err(OutputConstraintError::EmptyLanguage);
    }
    let mut renumber = vec![DEAD_STATE; count];
    let mut kept = 0u32;
    for state in 0..count {
        if alive[state] {
            renumber[state] = kept;
            kept += 1;
        }
    }
    let mut new_transitions = Vec::with_capacity(kept as usize * 256);
    let mut new_accepting = Vec::with_capacity(kept as usize);
    for state in 0..count {
        if !alive[state] {
            continue;
        }
        new_accepting.push(accepting[state]);
        for byte in 0..256 {
            let next = transitions[state * 256 + byte];
            new_transitions.push(if next != DEAD_STATE && alive[next as usize] {
                renumber[next as usize]
            } else {
                DEAD_STATE
            });
        }
    }
    let automaton = CompiledConstraint {
        transitions: new_transitions,
        accepting: new_accepting,
        start: renumber[0],
    };
    automaton.validate()?;
    Ok(automaton)
}

/// Compiles `grammar` into a validated byte automaton under `budgets`, before
/// the decode loop. The regex and JSON Schema front ends parse into the shared
/// `Node` built here; the EBNF front end (`output_grammar::compile_grammar`)
/// expands rules and checks regularity itself and returns a validated automaton
/// under the same `budgets` plus the default
/// [`GrammarBudgets`](crate::output_grammar::GrammarBudgets) (`OutputConstraint`
/// carries no grammar-specific budgets today).
pub fn compile(
    grammar: &OutputGrammar,
    budgets: &ConstraintBudgets,
) -> Result<CompiledConstraint, OutputConstraintError> {
    let node = match grammar {
        OutputGrammar::Regex(pattern) => parse_regex(pattern, budgets)?,
        OutputGrammar::Ebnf(text) => {
            return crate::output_grammar::compile_grammar(
                text,
                budgets,
                &crate::output_grammar::GrammarBudgets::default(),
            );
        }
        OutputGrammar::JsonSchema(text) => {
            if text.len() > budgets.max_source_bytes {
                return Err(OutputConstraintError::BudgetExceeded {
                    budget: "source bytes",
                    limit: budgets.max_source_bytes,
                });
            }
            let value: serde_json::Value = serde_json::from_str(text).map_err(|error| {
                OutputConstraintError::InvalidGrammar {
                    reason: format!("JSON Schema is not valid JSON: {error}"),
                }
            })?;
            schema_node(&value, 0, budgets)?
        }
    };
    let mut builder = NfaBuilder {
        states: Vec::new(),
        budgets,
    };
    let accept = builder.state()?;
    let start = builder.build(&node, accept)?;
    let (transitions, accepting) = determinize(&builder.states, start, accept, budgets)?;
    prune(transitions, accepting)
}

// ---------------------------------------------------------------------------
// Token masking at generation time.
// ---------------------------------------------------------------------------

/// Whether a committed step ends the output (EOS in an accepting state) or
/// continues it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintStep {
    Continue,
    Finished,
}

/// The per-request constraint state: the automaton's current state plus a
/// bounded cache of per-state allowed-token sets.
pub struct ConstraintRuntime {
    automaton: Arc<CompiledConstraint>,
    vocabulary: Arc<TokenVocabulary>,
    eos_token_ids: Vec<TokenId>,
    state: u32,
    masks: HashMap<u32, Arc<[u64]>>,
    mask_cache_limit: usize,
    masks_computed: u64,
}

impl ConstraintRuntime {
    /// Builds the runtime for `parameters`, compiling its grammar. `None` when
    /// the request carries no constraint. `eos_token_ids` are the request's
    /// end-of-sequence tokens.
    pub fn for_request(
        parameters: &GenerationParameters,
        eos_token_ids: &[TokenId],
    ) -> Result<Option<Self>, OutputConstraintError> {
        let Some(constraint) = parameters.output_constraint.as_ref() else {
            return Ok(None);
        };
        let vocabulary = constraint.vocabulary.clone().ok_or_else(|| {
            OutputConstraintError::VocabularyInvalid {
                reason: "no token vocabulary is bound to the output constraint".into(),
            }
        })?;
        let automaton = Arc::new(compile(&constraint.grammar, &constraint.budgets)?);
        Self::new(
            automaton,
            vocabulary,
            eos_token_ids,
            constraint.budgets.max_mask_cache_states,
        )
        .map(Some)
    }

    /// Builds the runtime over an already compiled automaton.
    pub fn new(
        automaton: Arc<CompiledConstraint>,
        vocabulary: Arc<TokenVocabulary>,
        eos_token_ids: &[TokenId],
        mask_cache_limit: usize,
    ) -> Result<Self, OutputConstraintError> {
        if mask_cache_limit == 0 {
            return Err(OutputConstraintError::BudgetExceeded {
                budget: "mask cache states",
                limit: 0,
            });
        }
        let mut eos_token_ids = eos_token_ids
            .iter()
            .copied()
            .filter(|id| (*id as usize) < vocabulary.len())
            .collect::<Vec<_>>();
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();
        Ok(Self {
            state: automaton.start(),
            automaton,
            vocabulary,
            eos_token_ids,
            masks: HashMap::new(),
            mask_cache_limit,
            masks_computed: 0,
        })
    }

    /// The current automaton state.
    pub fn state(&self) -> u32 {
        self.state
    }

    /// Whether the output so far is a complete match.
    pub fn is_accepting(&self) -> bool {
        self.automaton.is_accepting(self.state)
    }

    /// How many per-state masks have been computed (cache misses).
    pub fn masks_computed(&self) -> u64 {
        self.masks_computed
    }

    /// The allowed-token bitset for the current state, computed once per
    /// state and cached. Errors when no token is allowed.
    pub fn allowed(&mut self) -> Result<Arc<[u64]>, OutputConstraintError> {
        if let Some(mask) = self.masks.get(&self.state) {
            return Ok(Arc::clone(mask));
        }
        let mask = self.compute_mask(self.state);
        if mask.iter().all(|word| *word == 0) {
            return Err(OutputConstraintError::NoValidToken {
                state: self.state,
                accepting: self.is_accepting(),
            });
        }
        if self.masks.len() >= self.mask_cache_limit {
            self.masks.clear();
        }
        self.masks_computed += 1;
        let mask: Arc<[u64]> = mask.into();
        self.masks.insert(self.state, Arc::clone(&mask));
        Ok(mask)
    }

    /// [`Self::allowed`] as what a sampling request may choose from.
    pub(crate) fn allowed_tokens(&mut self) -> Result<AllowedTokens, OutputConstraintError> {
        let tokens = self.vocabulary.len();
        AllowedTokens::from_words(self.allowed()?, tokens).ok_or_else(|| {
            OutputConstraintError::VocabularyInvalid {
                reason: "the mask does not have one bit a token".into(),
            }
        })
    }

    fn compute_mask(&self, state: u32) -> Vec<u64> {
        let len = self.vocabulary.len();
        let accepting = self.automaton.is_accepting(state);
        let mut mask = vec![0u64; len.div_ceil(64)];
        for token in 0..len {
            let allowed = if self
                .eos_token_ids
                .binary_search(&(token as TokenId))
                .is_ok()
            {
                accepting
            } else {
                let bytes = self.vocabulary.bytes(token);
                !bytes.is_empty() && self.automaton.run(state, bytes).is_some()
            };
            if allowed {
                mask[token / 64] |= 1u64 << (token % 64);
            }
        }
        mask
    }

    /// Whether `token` is set in a mask returned by [`Self::allowed`].
    pub fn mask_contains(mask: &[u64], token: TokenId) -> bool {
        mask.get(token as usize / 64)
            .is_some_and(|word| word & (1u64 << (token % 64)) != 0)
    }

    /// Sets every logit the grammar disallows to `-inf`. `logits` is indexed by
    /// token id and must match the vocabulary length. Returns how many tokens
    /// remain allowed.
    pub fn mask_logits(&mut self, logits: &mut [f32]) -> Result<usize, OutputConstraintError> {
        if logits.len() != self.vocabulary.len() {
            return Err(OutputConstraintError::VocabularyInvalid {
                reason: format!(
                    "logits length {} does not match the vocabulary length {}",
                    logits.len(),
                    self.vocabulary.len()
                ),
            });
        }
        let mask = self.allowed()?;
        let mut allowed = 0usize;
        for (token, logit) in logits.iter_mut().enumerate() {
            if Self::mask_contains(&mask, token as TokenId) {
                allowed += 1;
            } else {
                *logit = MASKED_LOGIT;
            }
        }
        Ok(allowed)
    }

    /// Advances the state with the committed `token`. EOS finishes the output
    /// and is rejected unless the state accepts.
    pub fn advance(&mut self, token: TokenId) -> Result<ConstraintStep, OutputConstraintError> {
        if (token as usize) >= self.vocabulary.len() {
            return Err(OutputConstraintError::TokenRejected { token_id: token });
        }
        if self.eos_token_ids.binary_search(&token).is_ok() {
            return if self.is_accepting() {
                Ok(ConstraintStep::Finished)
            } else {
                Err(OutputConstraintError::EosNotAccepting { state: self.state })
            };
        }
        let bytes = self.vocabulary.bytes(token as usize);
        let next = if bytes.is_empty() {
            None
        } else {
            self.automaton.run(self.state, bytes)
        };
        match next {
            Some(next) => {
                self.state = next;
                Ok(ConstraintStep::Continue)
            }
            None => Err(OutputConstraintError::TokenRejected { token_id: token }),
        }
    }
}

/// The vocabulary of `tokenizer`, one byte string per token id. Each token is
/// decoded alone; a token whose text is not whole UTF-8, or that is a special
/// token, gets no bytes and so is never emitted under a constraint (fail
/// closed). Requires the vocabulary to start at token id 0.
pub fn vocabulary_from_tokenizer(
    tokenizer: &dyn Tokenizer,
) -> Result<TokenVocabulary, OutputConstraintError> {
    let metadata = tokenizer.metadata();
    if metadata.token_id_range.start != 0 {
        return Err(OutputConstraintError::VocabularyInvalid {
            reason: "the vocabulary does not start at token id 0".into(),
        });
    }
    let special: BTreeSet<TokenId> = metadata
        .special_tokens
        .iter()
        .chain(metadata.additional_special_tokens.iter())
        .map(|token| token.id)
        .collect();
    let mut token_bytes = Vec::with_capacity(metadata.vocabulary_size as usize);
    for id in 0..metadata.vocabulary_size {
        let bytes = if special.contains(&id) {
            Vec::new()
        } else {
            match tokenizer.decode(DecodeInput {
                token_ids: vec![id],
                skip_special_tokens: false,
                clean_up_tokenization_spaces: false,
                streaming_state: None,
            }) {
                Ok(output) if !output.text.contains('\u{fffd}') => output.text.into_bytes(),
                _ => Vec::new(),
            }
        };
        token_bytes.push(bytes);
    }
    let mut decode_sequence = |ids: &[TokenId]| {
        tokenizer
            .decode(DecodeInput {
                token_ids: ids.to_vec(),
                skip_special_tokens: false,
                clean_up_tokenization_spaces: false,
                streaming_state: None,
            })
            .ok()
            .map(|output| output.text)
    };
    if let Some(reason) = decoding_composition_failure(&token_bytes, &mut decode_sequence) {
        return Err(OutputConstraintError::VocabularyInvalid { reason });
    }
    TokenVocabulary::new(token_bytes)
}

/// How many windows of consecutive tokens `decoding_composition_failure` probes.
const COMPOSITION_PROBES: usize = 64;
/// Tokens per probed window.
const COMPOSITION_WINDOW: usize = 4;

/// A constraint reasons about the bytes each token adds, so decoding a token
/// sequence must equal the concatenation of its tokens decoded one by one. A
/// tokenizer whose decoder joins tokens (for example with spaces) breaks that
/// and the constraint would accept text the tokenizer never produces. Probes a
/// deterministic spread of windows over the tokens that have bytes and returns
/// the reason for the first window that differs.
fn decoding_composition_failure(
    token_bytes: &[Vec<u8>],
    decode_sequence: &mut dyn FnMut(&[TokenId]) -> Option<String>,
) -> Option<String> {
    let usable: Vec<TokenId> = token_bytes
        .iter()
        .enumerate()
        .filter(|(_, bytes)| !bytes.is_empty())
        .map(|(id, _)| id as TokenId)
        .collect();
    if usable.len() < 2 {
        return None;
    }
    let window = COMPOSITION_WINDOW.min(usable.len());
    let span = usable.len() - window + 1;
    let probes = COMPOSITION_PROBES.min(span);
    for probe in 0..probes {
        let start = probe * span / probes;
        let ids = &usable[start..start + window];
        let joined: Vec<u8> = ids
            .iter()
            .flat_map(|id| token_bytes[*id as usize].iter().copied())
            .collect();
        match decode_sequence(ids) {
            Some(text) if text.as_bytes() == joined.as_slice() => {}
            _ => {
                return Some(format!(
                    "the tokenizer's decoding is not compositional: tokens {ids:?} do not \
                     decode to the concatenation of their individual decodings"
                ));
            }
        }
    }
    None
}

/// Binds the request tokenizer's vocabulary to `parameters`' constraint, if it
/// has one and none is bound yet. A no-op without a constraint.
pub fn bind_vocabulary(
    parameters: &mut GenerationParameters,
    tokenizer: &dyn Tokenizer,
) -> Result<(), OutputConstraintError> {
    if let Some(constraint) = parameters.output_constraint.as_mut()
        && constraint.vocabulary.is_none()
    {
        constraint.vocabulary = Some(Arc::new(vocabulary_from_tokenizer(tokenizer)?));
    }
    Ok(())
}

/// The refusal for a constraint on the prefix-reuse or speculation step path,
/// which cannot advance or roll back the constraint state. `None` when the
/// request carries no constraint.
pub fn step_path_refusal(parameters: &GenerationParameters) -> Option<InferenceApiError> {
    parameters
        .output_constraint
        .as_ref()
        .map(|_| InferenceApiError::Unsupported {
            reason: "output constraints are not supported on the prefix-reuse and speculation \
                 step path (the constraint state cannot be rolled back there); disable \
                 prefix reuse and speculation for a constrained request"
                .into(),
        })
}

#[cfg(test)]
mod tests;
