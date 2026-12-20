//! EBNF grammar constraints (`enforce-precompiled-output-constraints`, E10).
//!
//! A small EBNF-style grammar is parsed, checked and compiled once, before the
//! decode loop starts, into the same [`CompiledConstraint`] byte automaton the
//! regex and JSON Schema constraints produce. The automaton is then served by
//! [`ConstraintRuntime::new`](crate::output_constraints::ConstraintRuntime::new) unchanged, so allowed-token masks, EOS handling
//! (EOS only in an accepting state) and failure reporting are the regex path's.
//!
//! Syntax. Whitespace and `#` line comments are ignored, every rule ends with
//! `;`, and the first rule is the start rule:
//!
//! ```text
//! rule        = name "=" alternation ";"
//! alternation = sequence { "|" sequence }
//! sequence    = repetition { repetition }
//! repetition  = primary [ "?" | "*" | "+" ]
//! primary     = name                    rule reference
//!             | "text"                  literal; escapes \" \\ \n \r \t
//!             | "[" items "]"           ASCII class: characters, a-z ranges, \d \w \s
//!             | "\d" | "\w" | "\s"      shorthand classes
//!             | "(" alternation ")"
//! ```
//!
//! The empty string is written `""`. Non-ASCII characters are matched as their
//! UTF-8 bytes in literals; inside a class they are `Unsupported`, as are
//! negated classes (`[^...]`).
//!
//! Regularity. Compilation is by bounded expansion, which is exact only when
//! the grammar is regular. Accepted: non-recursive rules (expanded inline), and
//! recursion whose every cycle reference sits in tail position, such as
//! `s = "x" s | "y"` or mutually right-linear rules. Refused, each with a named
//! error and never approximated: left recursion (a rule that reaches itself
//! without consuming input), non-tail recursion (a cycle that must remember a
//! return point, such as `s = "(" s ")"`), undefined rules, recursive rules that
//! are never used, grammars with an empty language, and any compilation that
//! exceeds the source, rule, expansion, nesting, NFA or DFA budget.

use std::collections::HashMap;

use crate::output_constraints::{
    ByteSet, CompiledConstraint, ConstraintBudgets, NfaBuilder, Node, OutputConstraintError,
    ParseResult, determinize, digit_set, prune, space_set, word_set,
};

/// Limits specific to grammars, on top of [`ConstraintBudgets`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrammarBudgets {
    /// Most distinct rule names (defined or referenced).
    pub max_rules: usize,
    /// Most rule instances built: one per distinct (rule, continuation) pair.
    pub max_rule_expansions: usize,
}

impl Default for GrammarBudgets {
    fn default() -> Self {
        Self {
            max_rules: 64,
            max_rule_expansions: 1024,
        }
    }
}

/// A grammar expression. Rule references are indices into the rule table.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Expr {
    Literal(Vec<u8>),
    Class(ByteSet),
    Reference(usize),
    Seq(Vec<Expr>),
    Alt(Vec<Expr>),
    Repeat {
        expr: Box<Expr>,
        min: u32,
        max: Option<u32>,
    },
}

/// A parsed grammar whose every referenced rule is defined.
struct Grammar {
    names: Vec<String>,
    bodies: Vec<Expr>,
    start: usize,
}

/// Compiles the EBNF `text` under `budgets` and `grammar_budgets` into a
/// validated byte automaton. This runs before the decode loop; the result is
/// served to a request through [`ConstraintRuntime::new`](crate::output_constraints::ConstraintRuntime::new). Each call returns
/// an independent automaton, and many runtimes may share one through `Arc`.
///
/// [`ConstraintRuntime::new`](crate::output_constraints::ConstraintRuntime::new): crate::output_constraints::ConstraintRuntime::new
pub fn compile_grammar(
    text: &str,
    budgets: &ConstraintBudgets,
    grammar_budgets: &GrammarBudgets,
) -> ParseResult<CompiledConstraint> {
    let grammar = parse_grammar(text, budgets, grammar_budgets)?;
    check_regular(&grammar)?;
    let mut builder = GrammarBuilder {
        bodies: &grammar.bodies,
        nfa: NfaBuilder {
            states: Vec::new(),
            budgets,
        },
        entries: HashMap::new(),
        expansions: 0,
        budget: *grammar_budgets,
    };
    let accept = builder.nfa.state()?;
    let start = builder.reference(grammar.start, accept)?;
    let (transitions, accepting) = determinize(&builder.nfa.states, start, accept, budgets)?;
    prune(transitions, accepting)
}

// ---------------------------------------------------------------------------
// Parsing.
// ---------------------------------------------------------------------------

/// What an escape or a class member denotes: one byte, or a byte set.
enum Atom {
    Byte(u8),
    Set(ByteSet),
}

struct Parser<'a> {
    text: &'a str,
    position: usize,
    budgets: &'a ConstraintBudgets,
    grammar_budgets: &'a GrammarBudgets,
    names: Vec<String>,
    indices: HashMap<String, usize>,
    bodies: Vec<Option<Expr>>,
    start: Option<usize>,
}

fn is_identifier_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_identifier_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn parse_grammar(
    text: &str,
    budgets: &ConstraintBudgets,
    grammar_budgets: &GrammarBudgets,
) -> ParseResult<Grammar> {
    if text.len() > budgets.max_source_bytes {
        return Err(OutputConstraintError::BudgetExceeded {
            budget: "source bytes",
            limit: budgets.max_source_bytes,
        });
    }
    let mut parser = Parser {
        text,
        position: 0,
        budgets,
        grammar_budgets,
        names: Vec::new(),
        indices: HashMap::new(),
        bodies: Vec::new(),
        start: None,
    };
    parser.rules()?;
    let Parser {
        names,
        bodies,
        start,
        ..
    } = parser;
    let start = start.ok_or_else(|| OutputConstraintError::InvalidGrammar {
        reason: "the grammar has no rules".into(),
    })?;
    let bodies = bodies
        .into_iter()
        .zip(&names)
        .map(|(body, name)| {
            body.ok_or_else(|| OutputConstraintError::InvalidGrammar {
                reason: format!("rule `{name}` is referenced but never defined"),
            })
        })
        .collect::<ParseResult<Vec<Expr>>>()?;
    Ok(Grammar {
        names,
        bodies,
        start,
    })
}

impl Parser<'_> {
    fn byte_at(&self, offset: usize) -> Option<u8> {
        self.position
            .checked_add(offset)
            .and_then(|index| self.text.as_bytes().get(index))
            .copied()
    }

    fn peek(&self) -> Option<u8> {
        self.byte_at(0)
    }

    fn step(&mut self, count: usize) {
        self.position = self.position.saturating_add(count);
    }

    fn invalid(&self, reason: &str) -> OutputConstraintError {
        OutputConstraintError::InvalidGrammar {
            reason: format!("{reason} at byte {}", self.position),
        }
    }

    fn skip_layout(&mut self) {
        while let Some(byte) = self.peek() {
            match byte {
                b' ' | b'\t' | b'\r' | b'\n' => self.step(1),
                b'#' => {
                    while self.peek().is_some_and(|next| next != b'\n') {
                        self.step(1);
                    }
                }
                _ => break,
            }
        }
    }

    fn expect(&mut self, byte: u8, what: &str) -> ParseResult<()> {
        self.skip_layout();
        if self.peek() == Some(byte) {
            self.step(1);
            Ok(())
        } else {
            Err(self.invalid(&format!("expected {what}")))
        }
    }

    fn identifier(&mut self) -> Option<String> {
        if !self.peek().is_some_and(is_identifier_start) {
            return None;
        }
        let start = self.position;
        while self.peek().is_some_and(is_identifier_continue) {
            self.step(1);
        }
        self.text.get(start..self.position).map(str::to_owned)
    }

    fn intern(&mut self, name: String) -> ParseResult<usize> {
        if let Some(&index) = self.indices.get(&name) {
            return Ok(index);
        }
        if self.names.len() >= self.grammar_budgets.max_rules {
            return Err(OutputConstraintError::BudgetExceeded {
                budget: "grammar rules",
                limit: self.grammar_budgets.max_rules,
            });
        }
        let index = self.names.len();
        self.indices.insert(name.clone(), index);
        self.names.push(name);
        self.bodies.push(None);
        Ok(index)
    }

    fn rules(&mut self) -> ParseResult<()> {
        loop {
            self.skip_layout();
            if self.peek().is_none() {
                break;
            }
            self.rule()?;
        }
        Ok(())
    }

    fn rule(&mut self) -> ParseResult<()> {
        self.skip_layout();
        let name = self
            .identifier()
            .ok_or_else(|| self.invalid("expected a rule name"))?;
        let index = self.intern(name.clone())?;
        if self.bodies[index].is_some() {
            return Err(OutputConstraintError::InvalidGrammar {
                reason: format!("rule `{name}` is defined twice"),
            });
        }
        self.expect(b'=', "`=` after the rule name")?;
        let body = self.alternation(0)?;
        self.expect(b';', "`;` ending the rule")?;
        self.bodies[index] = Some(body);
        if self.start.is_none() {
            self.start = Some(index);
        }
        Ok(())
    }

    fn alternation(&mut self, depth: usize) -> ParseResult<Expr> {
        let mut branches = vec![self.sequence(depth)?];
        loop {
            self.skip_layout();
            if self.peek() != Some(b'|') {
                break;
            }
            self.step(1);
            branches.push(self.sequence(depth)?);
        }
        if branches.len() == 1 {
            Ok(branches.remove(0))
        } else {
            Ok(Expr::Alt(branches))
        }
    }

    fn sequence(&mut self, depth: usize) -> ParseResult<Expr> {
        let mut items = Vec::new();
        loop {
            self.skip_layout();
            if matches!(self.peek(), None | Some(b';' | b'|' | b')')) {
                break;
            }
            items.push(self.repetition(depth)?);
        }
        match items.len() {
            0 => Err(self.invalid("empty alternative (write \"\" for the empty string)")),
            1 => Ok(items.remove(0)),
            _ => Ok(Expr::Seq(items)),
        }
    }

    fn repetition(&mut self, depth: usize) -> ParseResult<Expr> {
        let primary = self.primary(depth)?;
        self.skip_layout();
        let (min, max) = match self.peek() {
            Some(b'?') => (0, Some(1)),
            Some(b'*') => (0, None),
            Some(b'+') => (1, None),
            _ => return Ok(primary),
        };
        self.step(1);
        Ok(Expr::Repeat {
            expr: Box::new(primary),
            min,
            max,
        })
    }

    fn primary(&mut self, depth: usize) -> ParseResult<Expr> {
        self.skip_layout();
        match self.peek() {
            Some(b'"') => Ok(Expr::Literal(self.string()?)),
            Some(b'[') => Ok(Expr::Class(self.class()?)),
            Some(b'\\') => match self.escape()? {
                Atom::Byte(byte) => Ok(Expr::Literal(vec![byte])),
                Atom::Set(set) => Ok(Expr::Class(set)),
            },
            Some(b'(') => {
                let inner_depth = depth
                    .checked_add(1)
                    .filter(|inner| *inner <= self.budgets.max_nesting)
                    .ok_or(OutputConstraintError::BudgetExceeded {
                        budget: "grammar nesting",
                        limit: self.budgets.max_nesting,
                    })?;
                self.step(1);
                let inner = self.alternation(inner_depth)?;
                self.expect(b')', "`)` closing the group")?;
                Ok(inner)
            }
            Some(byte) if is_identifier_start(byte) => {
                let name = self
                    .identifier()
                    .ok_or_else(|| self.invalid("expected a rule name"))?;
                Ok(Expr::Reference(self.intern(name)?))
            }
            Some(_) => Err(self.invalid("unexpected character")),
            None => Err(self.invalid("unexpected end of grammar")),
        }
    }

    fn string(&mut self) -> ParseResult<Vec<u8>> {
        self.step(1);
        let mut bytes = Vec::new();
        loop {
            match self.peek() {
                None => return Err(self.invalid("unterminated string literal")),
                Some(b'"') => {
                    self.step(1);
                    return Ok(bytes);
                }
                Some(b'\\') => match self.escape()? {
                    Atom::Byte(byte) => bytes.push(byte),
                    Atom::Set(_) => {
                        return Err(self.invalid("class shorthand inside a string literal"));
                    }
                },
                Some(_) => {
                    let character = self
                        .text
                        .get(self.position..)
                        .and_then(|rest| rest.chars().next())
                        .ok_or_else(|| self.invalid("invalid text position"))?;
                    let mut buffer = [0u8; 4];
                    bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
                    self.step(character.len_utf8());
                }
            }
        }
    }

    /// Parses `\` followed by one escape character, starting at the backslash.
    fn escape(&mut self) -> ParseResult<Atom> {
        self.step(1);
        let Some(byte) = self.peek() else {
            return Err(self.invalid("unterminated escape"));
        };
        self.step(1);
        Ok(match byte {
            b'd' => Atom::Set(digit_set()),
            b'w' => Atom::Set(word_set()),
            b's' => Atom::Set(space_set()),
            b'n' => Atom::Byte(b'\n'),
            b'r' => Atom::Byte(b'\r'),
            b't' => Atom::Byte(b'\t'),
            b'\\' | b'"' | b'[' | b']' | b'-' => Atom::Byte(byte),
            _ => return Err(self.invalid("unknown escape")),
        })
    }

    fn class_atom(&mut self) -> ParseResult<Atom> {
        match self.peek() {
            None => Err(self.invalid("unterminated character class")),
            Some(b'\\') => self.escape(),
            Some(byte) if byte.is_ascii() => {
                self.step(1);
                Ok(Atom::Byte(byte))
            }
            Some(_) => Err(OutputConstraintError::Unsupported {
                feature: "non-ASCII character class member".into(),
            }),
        }
    }

    fn class(&mut self) -> ParseResult<ByteSet> {
        self.step(1);
        if self.peek() == Some(b'^') {
            return Err(OutputConstraintError::Unsupported {
                feature: "negated character class".into(),
            });
        }
        let mut set = ByteSet::default();
        loop {
            match self.peek() {
                None => return Err(self.invalid("unterminated character class")),
                Some(b']') => {
                    self.step(1);
                    break;
                }
                Some(_) => match self.class_atom()? {
                    Atom::Set(members) => set.union_with(&members),
                    Atom::Byte(low) => {
                        if self.peek() == Some(b'-')
                            && self.byte_at(1).is_some_and(|next| next != b']')
                        {
                            self.step(1);
                            let Atom::Byte(high) = self.class_atom()? else {
                                return Err(self.invalid("a class shorthand cannot end a range"));
                            };
                            if high < low {
                                return Err(self.invalid("reversed character class range"));
                            }
                            set.insert_range(low, high);
                        } else {
                            set.insert(low);
                        }
                    }
                },
            }
        }
        if set.is_empty() {
            return Err(self.invalid("empty character class"));
        }
        Ok(set)
    }
}

// ---------------------------------------------------------------------------
// Regularity checks, before any automaton is built.
// ---------------------------------------------------------------------------

/// Whether `expr` can match the empty string, given which rules can.
fn is_nullable(expr: &Expr, nullable: &[bool]) -> bool {
    match expr {
        Expr::Literal(bytes) => bytes.is_empty(),
        Expr::Class(_) => false,
        Expr::Reference(rule) => nullable[*rule],
        Expr::Seq(items) => items.iter().all(|item| is_nullable(item, nullable)),
        Expr::Alt(branches) => branches.iter().any(|branch| is_nullable(branch, nullable)),
        Expr::Repeat { expr, min, .. } => *min == 0 || is_nullable(expr, nullable),
    }
}

fn nullable_rules(bodies: &[Expr]) -> Vec<bool> {
    let mut nullable = vec![false; bodies.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (rule, body) in bodies.iter().enumerate() {
            if !nullable[rule] && is_nullable(body, &nullable) {
                nullable[rule] = true;
                changed = true;
            }
        }
    }
    nullable
}

/// The rules `expr` can reach without consuming input first.
fn left_references(expr: &Expr, nullable: &[bool], out: &mut Vec<usize>) {
    match expr {
        Expr::Literal(_) | Expr::Class(_) => {}
        Expr::Reference(rule) => out.push(*rule),
        Expr::Seq(items) => {
            for item in items {
                left_references(item, nullable, out);
                if !is_nullable(item, nullable) {
                    break;
                }
            }
        }
        Expr::Alt(branches) => {
            for branch in branches {
                left_references(branch, nullable, out);
            }
        }
        Expr::Repeat { expr, .. } => left_references(expr, nullable, out),
    }
}

/// Every rule reference, with whether it is in tail position: there the
/// builder passes the enclosing continuation unchanged.
fn references(expr: &Expr, tail: bool, out: &mut Vec<(usize, bool)>) {
    match expr {
        Expr::Literal(_) | Expr::Class(_) => {}
        Expr::Reference(rule) => out.push((*rule, tail)),
        Expr::Seq(items) => {
            let last = items.len().saturating_sub(1);
            for (index, item) in items.iter().enumerate() {
                references(item, tail && index == last, out);
            }
        }
        Expr::Alt(branches) => {
            for branch in branches {
                references(branch, tail, out);
            }
        }
        // `?` hands its body the continuation itself; `*` and `+` loop back.
        Expr::Repeat { expr, min, max } => {
            references(expr, tail && *min == 0 && *max == Some(1), out);
        }
    }
}

/// `reach[from][to]`: whether `to` is reachable from `from` by one or more
/// edges. `reach[rule][rule]` holds exactly when `rule` lies on a cycle.
fn reachability(edges: &[Vec<usize>]) -> Vec<Vec<bool>> {
    edges
        .iter()
        .map(|successors| {
            let mut seen = vec![false; edges.len()];
            let mut stack = successors.clone();
            while let Some(rule) = stack.pop() {
                if !seen[rule] {
                    seen[rule] = true;
                    stack.extend(edges[rule].iter().copied());
                }
            }
            seen
        })
        .collect()
}

fn check_regular(grammar: &Grammar) -> ParseResult<()> {
    let names = &grammar.names;
    let nullable = nullable_rules(&grammar.bodies);
    let left: Vec<Vec<usize>> = grammar
        .bodies
        .iter()
        .map(|body| {
            let mut out = Vec::new();
            left_references(body, &nullable, &mut out);
            out
        })
        .collect();
    let left_reach = reachability(&left);
    if let Some(rule) = (0..names.len()).find(|&rule| left_reach[rule][rule]) {
        return Err(OutputConstraintError::Unsupported {
            feature: format!("left recursion in rule `{}`", names[rule]),
        });
    }

    let refs: Vec<Vec<(usize, bool)>> = grammar
        .bodies
        .iter()
        .map(|body| {
            let mut out = Vec::new();
            references(body, true, &mut out);
            out
        })
        .collect();
    let edges: Vec<Vec<usize>> = refs
        .iter()
        .map(|targets| targets.iter().map(|(target, _)| *target).collect())
        .collect();
    let reach = reachability(&edges);
    for (rule, targets) in refs.iter().enumerate() {
        for &(target, tail) in targets {
            // The edge `rule -> target` lies on a cycle exactly when `target`
            // reaches `rule` again.
            if !tail && reach[target][rule] {
                return Err(OutputConstraintError::Unsupported {
                    feature: format!(
                        "non-tail recursion: rule `{}` refers to rule `{}` inside a cycle",
                        names[rule], names[target]
                    ),
                });
            }
        }
    }
    for (rule, name) in names.iter().enumerate() {
        if rule != grammar.start && !reach[grammar.start][rule] && reach[rule][rule] {
            return Err(OutputConstraintError::InvalidGrammar {
                reason: format!("recursive rule `{name}` is never used"),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Automaton construction by continuation.
// ---------------------------------------------------------------------------

/// A node with no rule reference, in the shared NFA tree, or `None` when it
/// contains a reference.
fn plain_node(expr: &Expr) -> Option<Node> {
    Some(match expr {
        Expr::Literal(bytes) => Node::Literal(bytes.clone()),
        Expr::Class(set) => Node::Class(*set),
        Expr::Reference(_) => return None,
        Expr::Seq(items) => Node::Seq(
            items
                .iter()
                .map(plain_node)
                .collect::<Option<Vec<Node>>>()?,
        ),
        Expr::Alt(branches) => Node::Alt(
            branches
                .iter()
                .map(plain_node)
                .collect::<Option<Vec<Node>>>()?,
        ),
        Expr::Repeat { expr, min, max } => Node::Repeat {
            node: Box::new(plain_node(expr)?),
            min: *min,
            max: *max,
        },
    })
}

fn has_reference(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(_) | Expr::Class(_) => false,
        Expr::Reference(_) => true,
        Expr::Seq(items) | Expr::Alt(items) => items.iter().any(has_reference),
        Expr::Repeat { expr, .. } => has_reference(expr),
    }
}

struct GrammarBuilder<'a> {
    bodies: &'a [Expr],
    nfa: NfaBuilder<'a>,
    /// Entry state of each (rule, continuation) instance already built.
    entries: HashMap<(usize, u32), u32>,
    expansions: usize,
    budget: GrammarBudgets,
}

impl GrammarBuilder<'_> {
    /// The entry state of `rule` followed by `next`. Each pair is built once.
    /// The entry is registered before its body is built, so a tail reference
    /// back to it closes a cycle without a new state.
    fn reference(&mut self, rule: usize, next: u32) -> ParseResult<u32> {
        if let Some(&entry) = self.entries.get(&(rule, next)) {
            return Ok(entry);
        }
        let expansions = self
            .expansions
            .checked_add(1)
            .filter(|count| *count <= self.budget.max_rule_expansions)
            .ok_or(OutputConstraintError::BudgetExceeded {
                budget: "rule expansions",
                limit: self.budget.max_rule_expansions,
            })?;
        self.expansions = expansions;
        let entry = self.nfa.state()?;
        self.entries.insert((rule, next), entry);
        let bodies = self.bodies;
        let body = self.build(&bodies[rule], next)?;
        self.nfa.states[entry as usize].epsilon.push(body);
        Ok(entry)
    }

    fn build(&mut self, expr: &Expr, next: u32) -> ParseResult<u32> {
        match expr {
            Expr::Reference(rule) => self.reference(*rule, next),
            Expr::Seq(items) if has_reference(expr) => {
                let mut current = next;
                for item in items.iter().rev() {
                    current = self.build(item, current)?;
                }
                Ok(current)
            }
            Expr::Alt(branches) if has_reference(expr) => {
                let state = self.nfa.state()?;
                for branch in branches {
                    let entry = self.build(branch, next)?;
                    self.nfa.states[state as usize].epsilon.push(entry);
                }
                Ok(state)
            }
            Expr::Repeat {
                expr: inner,
                min,
                max,
            } if has_reference(expr) => {
                let mut current = match max {
                    None => {
                        let looping = self.nfa.state()?;
                        let body = self.build(inner, looping)?;
                        self.nfa.states[looping as usize].epsilon = vec![body, next];
                        looping
                    }
                    Some(max) => {
                        let mut rest = next;
                        for _ in *min..*max {
                            let body = self.build(inner, rest)?;
                            let optional = self.nfa.state()?;
                            self.nfa.states[optional as usize].epsilon = vec![next, body];
                            rest = optional;
                        }
                        rest
                    }
                };
                for _ in 0..*min {
                    current = self.build(inner, current)?;
                }
                Ok(current)
            }
            _ => {
                let node =
                    plain_node(expr).ok_or_else(|| OutputConstraintError::InvalidGrammar {
                        reason: "internal: a rule reference inside a plain expression".into(),
                    })?;
                self.nfa.build(&node, next)
            }
        }
    }
}
