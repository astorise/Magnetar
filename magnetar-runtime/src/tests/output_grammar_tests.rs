use std::sync::Arc;

use crate::TokenId;
use crate::output_constraints::{
    CompiledConstraint, ConstraintBudgets, ConstraintRuntime, ConstraintStep,
    OutputConstraintError, OutputGrammar, TokenVocabulary, compile,
};
use crate::output_grammar::{GrammarBudgets, compile_grammar};

/// Fixture tokens: 0 `a`, 1 `b`, 2 `ab`, 3 `c`, 4 `bc`, 5 `1`, 6 `2`, 7 `_`,
/// 8 `ba`, 9 `x`, 10 `y`, 11 `z`, 12 `w`, 13 EOS (no bytes).
const EOS: TokenId = 13;

fn fixture_vocabulary() -> Arc<TokenVocabulary> {
    Arc::new(
        TokenVocabulary::new(vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"ab".to_vec(),
            b"c".to_vec(),
            b"bc".to_vec(),
            b"1".to_vec(),
            b"2".to_vec(),
            b"_".to_vec(),
            b"ba".to_vec(),
            b"x".to_vec(),
            b"y".to_vec(),
            b"z".to_vec(),
            b"w".to_vec(),
            Vec::new(),
        ])
        .expect("vocabulary"),
    )
}

fn grammar(text: &str) -> CompiledConstraint {
    compile_grammar(
        text,
        &ConstraintBudgets::default(),
        &GrammarBudgets::default(),
    )
    .unwrap_or_else(|error| panic!("{text:?} should compile: {error}"))
}

fn grammar_error(text: &str) -> OutputConstraintError {
    compile_grammar(
        text,
        &ConstraintBudgets::default(),
        &GrammarBudgets::default(),
    )
    .err()
    .unwrap_or_else(|| panic!("{text:?} should be refused"))
}

fn regex(pattern: &str) -> CompiledConstraint {
    compile(
        &OutputGrammar::Regex(pattern.into()),
        &ConstraintBudgets::default(),
    )
    .unwrap_or_else(|error| panic!("{pattern:?} should compile: {error}"))
}

fn assert_unsupported(text: &str, needle: &str) {
    match grammar_error(text) {
        OutputConstraintError::Unsupported { feature } => {
            assert!(feature.contains(needle), "{text:?}: {feature}");
        }
        other => panic!("{text:?}: expected Unsupported({needle}), got {other:?}"),
    }
}

fn assert_invalid(text: &str, needle: &str) {
    match grammar_error(text) {
        OutputConstraintError::InvalidGrammar { reason } => {
            assert!(reason.contains(needle), "{text:?}: {reason}");
        }
        other => panic!("{text:?}: expected InvalidGrammar({needle}), got {other:?}"),
    }
}

fn all_strings(alphabet: &[u8], max_len: usize) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new()];
    let mut frontier = vec![Vec::new()];
    for _ in 0..max_len {
        let mut next = Vec::new();
        for prefix in &frontier {
            for &byte in alphabet {
                let mut candidate = prefix.clone();
                candidate.push(byte);
                next.push(candidate);
            }
        }
        out.extend(next.iter().cloned());
        frontier = next;
    }
    out
}

struct Rng(u64);

impl Rng {
    fn draw(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.draw() % bound as u64) as usize
    }
}

// ---------------------------------------------------------------------------
// Equivalence with the regex constraint.
// ---------------------------------------------------------------------------

/// Pairs of a regex and an EBNF grammar with the same language.
const EQUIVALENT: [(&str, &str); 8] = [
    ("abc", r#"s = "abc";"#),
    ("a|bc|", r#"s = "a" | "bc" | "";"#),
    ("(ab|c)+a?", r#"s = ("ab" | "c")+ "a"?;"#),
    ("a?b?c?", r#"s = "a"? "b"? "c"?;"#),
    ("[ab]+(c|ab)*", r#"s = [ab]+ ("c" | "ab")*;"#),
    ("\\d\\w", r"s = \d \w;"),
    ("(?:a|b)*c", r#"s = ("a" | "b")* "c";"#),
    ("(xz)*(y|xw)", r#"s = ("x" "z")* ("y" | "x" "w");"#),
];

#[test]
fn a_grammar_accepts_exactly_the_strings_its_regex_accepts() {
    let alphabet = b"abcxyzw0_1";
    let strings = all_strings(alphabet, 4);
    for (pattern, text) in EQUIVALENT {
        let automaton = grammar(text);
        let reference = regex(pattern);
        for input in &strings {
            assert_eq!(
                automaton.matches(input),
                reference.matches(input),
                "{text:?} vs regex {pattern:?} on {:?}",
                String::from_utf8_lossy(input)
            );
        }
    }
}

#[test]
fn a_grammar_masks_and_finishes_exactly_like_its_regex_on_the_fixture_vocabulary() {
    let vocabulary = fixture_vocabulary();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (pattern, text) in EQUIVALENT {
        let regex_automaton = Arc::new(regex(pattern));
        let grammar_automaton = Arc::new(grammar(text));
        let mut finished = 0usize;
        for _ in 0..150 {
            let mut from_regex = ConstraintRuntime::new(
                Arc::clone(&regex_automaton),
                Arc::clone(&vocabulary),
                &[EOS],
                8,
            )
            .expect("regex runtime");
            let mut from_grammar = ConstraintRuntime::new(
                Arc::clone(&grammar_automaton),
                Arc::clone(&vocabulary),
                &[EOS],
                8,
            )
            .expect("grammar runtime");
            for _ in 0..16 {
                let mask_regex = from_regex.allowed();
                let mask_grammar = from_grammar.allowed();
                assert_eq!(mask_grammar, mask_regex, "{text:?} masks at a step");
                assert_eq!(from_grammar.is_accepting(), from_regex.is_accepting());
                let Ok(mask) = mask_regex else {
                    break;
                };
                let allowed: Vec<TokenId> = (0..vocabulary.len() as TokenId)
                    .filter(|token| ConstraintRuntime::mask_contains(&mask, *token))
                    .collect();
                let token = allowed[rng.below(allowed.len())];
                let step_regex = from_regex.advance(token);
                let step_grammar = from_grammar.advance(token);
                assert_eq!(step_grammar, step_regex, "{text:?} advance({token})");
                if step_regex == Ok(ConstraintStep::Finished) {
                    finished += 1;
                    break;
                }
            }
        }
        assert!(finished > 0, "{text:?} never finished");
    }
}

#[test]
fn rule_references_expand_to_the_same_language_as_the_inlined_regex() {
    let automaton = grammar(r#"s = word " " word; word = [a-c]+;"#);
    let reference = regex("[a-c]+ [a-c]+");
    for input in all_strings(b"abc ", 5) {
        assert_eq!(
            automaton.matches(&input),
            reference.matches(&input),
            "{:?}",
            String::from_utf8_lossy(&input)
        );
    }
}

#[test]
fn compilation_is_deterministic() {
    let text = r#"s = ("a" | "b")+ "c"?; t = s;"#;
    assert_eq!(grammar(text), grammar(text));
}

// ---------------------------------------------------------------------------
// Regularity: tail recursion is exact; left and non-tail recursion are refused.
// ---------------------------------------------------------------------------

#[test]
fn tail_recursion_is_accepted_and_matches_the_regular_language() {
    let right_recursive = grammar(r#"s = "a" s | "b";"#);
    let reference = regex("a*b");
    for input in all_strings(b"ab", 5) {
        assert_eq!(right_recursive.matches(&input), reference.matches(&input));
    }
    let optional_tail = grammar(r#"s = "a" s?;"#);
    let plus = regex("a+");
    for input in all_strings(b"ab", 4) {
        assert_eq!(optional_tail.matches(&input), plus.matches(&input));
    }
}

#[test]
fn mutually_right_linear_rules_are_regular_and_accepted() {
    let automaton = grammar(r#"s = "x" t | "y"; t = "z" s | "w";"#);
    let reference = regex("(xz)*(y|xw)");
    for input in all_strings(b"xyzw", 6) {
        assert_eq!(automaton.matches(&input), reference.matches(&input));
    }
    assert!(automaton.matches(b"xzy"));
    assert!(automaton.matches(b"xw"));
    assert!(!automaton.matches(b"xzw"));
}

#[test]
fn direct_left_recursion_is_refused_by_name() {
    assert_unsupported(r#"s = s "a" | "b";"#, "left recursion in rule `s`");
}

#[test]
fn indirect_left_recursion_is_refused_by_name() {
    assert_unsupported(r#"s = t "a" | "b"; t = s "c";"#, "left recursion");
}

#[test]
fn left_recursion_behind_a_nullable_prefix_is_refused() {
    assert_unsupported(r#"s = "" s "a" | "b";"#, "left recursion in rule `s`");
    assert_unsupported(r#"s = "a"? s "x" | "y";"#, "left recursion in rule `s`");
}

#[test]
fn a_reference_after_a_consuming_literal_is_not_left_recursion() {
    // `t` follows "x", so `s` reaches itself only after consuming input. The
    // cycle is tail-only, and s = "x" t with t = s | "z" is the regular x+z.
    let automaton = grammar(r#"s = "x" t; t = s | "z";"#);
    let reference = regex("x+z");
    for input in all_strings(b"xz", 5) {
        assert_eq!(
            automaton.matches(&input),
            reference.matches(&input),
            "{:?}",
            String::from_utf8_lossy(&input)
        );
    }
}

#[test]
fn general_non_tail_recursion_is_refused_by_name() {
    assert_unsupported(r#"s = "(" s ")" | "";"#, "non-tail recursion");
    assert_unsupported(
        r#"s = "(" t | ""; t = s ")";"#,
        "non-tail recursion: rule `t` refers to rule `s`",
    );
}

#[test]
fn an_unused_recursive_rule_is_invalid_but_an_unused_plain_rule_is_fine() {
    assert_invalid(
        r#"s = "a"; t = "x" t | "y";"#,
        "recursive rule `t` is never used",
    );
    let automaton = grammar(r#"s = "a"; t = "b";"#);
    assert!(automaton.matches(b"a"));
    assert!(!automaton.matches(b"b"));
}

#[test]
fn an_empty_language_is_named() {
    assert_eq!(
        grammar_error(r#"s = a; a = "x" a;"#),
        OutputConstraintError::EmptyLanguage
    );
}

// ---------------------------------------------------------------------------
// Malformed grammars and unsupported features.
// ---------------------------------------------------------------------------

#[test]
fn undefined_and_duplicate_rules_are_invalid() {
    assert_invalid(r#"s = a "x";"#, "rule `a` is referenced but never defined");
    assert_invalid(r#"s = "a"; s = "b";"#, "rule `s` is defined twice");
}

#[test]
fn malformed_syntax_is_invalid_and_never_approximated() {
    for (text, needle) in [
        (r#"s = | "a";"#, "empty alternative"),
        (r#"s = "a""#, "expected `;`"),
        (r#"s = "abc;"#, "unterminated string"),
        (r#"s = "\q";"#, "unknown escape"),
        ("s = [];", "empty character class"),
        ("s = [z-a];", "reversed character class range"),
        ("s = [z-ab];", "reversed character class range"),
        ("s = @;", "unexpected character"),
        ("s = (\"a\";", "closing the group"),
        ("s = \"a\"));", "expected `;`"),
        ("", "no rules"),
        ("# only a comment\n", "no rules"),
        ("s = \"a\"**;", "unexpected character"),
    ] {
        assert_invalid(text, needle);
    }
}

#[test]
fn a_dash_before_the_closing_bracket_is_a_literal_dash() {
    let automaton = grammar(r#"s = [a-];"#);
    assert!(automaton.matches(b"a"));
    assert!(automaton.matches(b"-"));
    assert!(!automaton.matches(b"b"));
}

#[test]
fn features_outside_the_subset_are_unsupported_by_name() {
    assert_unsupported("s = [^a];", "negated character class");
    assert_unsupported("s = [é];", "non-ASCII character class member");
}

#[test]
fn non_ascii_literals_match_their_utf8_bytes_and_layout_and_escapes_are_honoured() {
    let accented = grammar(r#"s = "é";"#);
    assert!(accented.matches("é".as_bytes()));
    let layout = grammar("# comment\n s = \"a\" # trailing\n  \"b\" ;");
    assert!(layout.matches(b"ab"));
    let escaped = grammar(r#"s = "\"\\\n";"#);
    assert!(escaped.matches(b"\"\\\n"));
}

#[test]
fn the_rule_count_budget_is_enforced_at_its_boundary() {
    let text = r#"s = a b; a = "x"; b = "y";"#;
    let at_limit = GrammarBudgets {
        max_rules: 3,
        ..GrammarBudgets::default()
    };
    assert!(compile_grammar(text, &ConstraintBudgets::default(), &at_limit).is_ok());
    let below = GrammarBudgets {
        max_rules: 2,
        ..GrammarBudgets::default()
    };
    assert_eq!(
        compile_grammar(text, &ConstraintBudgets::default(), &below),
        Err(OutputConstraintError::BudgetExceeded {
            budget: "grammar rules",
            limit: 2,
        })
    );
}

#[test]
fn the_expansion_budget_is_enforced_at_its_boundary() {
    // `s` is built once; `a` once per distinct continuation (after the second
    // `a` and after the first): three instances in all.
    let text = r#"s = a a; a = "x";"#;
    let three = GrammarBudgets {
        max_rule_expansions: 3,
        ..GrammarBudgets::default()
    };
    assert!(compile_grammar(text, &ConstraintBudgets::default(), &three).is_ok());
    let two = GrammarBudgets {
        max_rule_expansions: 2,
        ..GrammarBudgets::default()
    };
    assert_eq!(
        compile_grammar(text, &ConstraintBudgets::default(), &two),
        Err(OutputConstraintError::BudgetExceeded {
            budget: "rule expansions",
            limit: 2,
        })
    );
}

#[test]
fn the_source_nfa_dfa_and_nesting_budgets_are_enforced() {
    let defaults = ConstraintBudgets::default();
    let source = ConstraintBudgets {
        max_source_bytes: 8,
        ..defaults
    };
    assert_eq!(
        compile_grammar(r#"s = "abcdefgh";"#, &source, &GrammarBudgets::default()),
        Err(OutputConstraintError::BudgetExceeded {
            budget: "source bytes",
            limit: 8,
        })
    );
    let nfa = ConstraintBudgets {
        max_nfa_states: 3,
        ..defaults
    };
    assert_eq!(
        compile_grammar(r#"s = "abcdef";"#, &nfa, &GrammarBudgets::default()),
        Err(OutputConstraintError::BudgetExceeded {
            budget: "nfa states",
            limit: 3,
        })
    );
    let dfa = ConstraintBudgets {
        max_dfa_states: 2,
        ..defaults
    };
    assert_eq!(
        compile_grammar(r#"s = "abc";"#, &dfa, &GrammarBudgets::default()),
        Err(OutputConstraintError::BudgetExceeded {
            budget: "dfa states",
            limit: 2,
        })
    );
    let nesting = ConstraintBudgets {
        max_nesting: 2,
        ..defaults
    };
    assert!(compile_grammar(r#"s = (("a"));"#, &nesting, &GrammarBudgets::default()).is_ok());
    assert_eq!(
        compile_grammar(r#"s = ((("a")));"#, &nesting, &GrammarBudgets::default()),
        Err(OutputConstraintError::BudgetExceeded {
            budget: "grammar nesting",
            limit: 2,
        })
    );
}

// ---------------------------------------------------------------------------
// EOS, failure and isolation at generation time.
// ---------------------------------------------------------------------------

#[test]
fn eos_is_allowed_only_in_an_accepting_state() {
    let automaton = Arc::new(grammar(r#"s = "a" "b";"#));
    let vocabulary = fixture_vocabulary();
    let mut runtime = ConstraintRuntime::new(automaton, vocabulary, &[EOS], 8).expect("runtime");
    let mask = runtime.allowed().expect("mask");
    assert!(!ConstraintRuntime::mask_contains(&mask, EOS));
    assert_eq!(
        runtime.advance(EOS),
        Err(OutputConstraintError::EosNotAccepting {
            state: runtime.state()
        })
    );
    assert_eq!(runtime.advance(0), Ok(ConstraintStep::Continue));
    let mask = runtime.allowed().expect("mask");
    assert!(!ConstraintRuntime::mask_contains(&mask, EOS));
    assert_eq!(runtime.advance(1), Ok(ConstraintStep::Continue));
    let mask = runtime.allowed().expect("mask");
    assert!(ConstraintRuntime::mask_contains(&mask, EOS));
    assert_eq!(runtime.advance(EOS), Ok(ConstraintStep::Finished));
}

#[test]
fn an_optional_grammar_accepts_eos_at_the_start() {
    let automaton = Arc::new(grammar(r#"s = "a"?;"#));
    let mut runtime =
        ConstraintRuntime::new(automaton, fixture_vocabulary(), &[EOS], 8).expect("runtime");
    let mask = runtime.allowed().expect("mask");
    assert!(ConstraintRuntime::mask_contains(&mask, EOS));
    assert_eq!(runtime.advance(EOS), Ok(ConstraintStep::Finished));
}

#[test]
fn a_state_with_no_valid_token_is_a_structured_error() {
    let vocabulary =
        Arc::new(TokenVocabulary::new(vec![b"a".to_vec(), Vec::new()]).expect("vocabulary"));
    let mut runtime = ConstraintRuntime::new(Arc::new(grammar(r#"s = "b";"#)), vocabulary, &[1], 8)
        .expect("runtime");
    assert_eq!(
        runtime.allowed().map(|_| ()),
        Err(OutputConstraintError::NoValidToken {
            state: runtime.state(),
            accepting: false,
        })
    );
}

#[test]
fn two_runtimes_over_one_compiled_grammar_are_isolated() {
    let automaton = Arc::new(grammar(r#"s = [ab]+ "c";"#));
    let vocabulary = fixture_vocabulary();
    let mut first =
        ConstraintRuntime::new(Arc::clone(&automaton), Arc::clone(&vocabulary), &[EOS], 8)
            .expect("first runtime");
    let mut second =
        ConstraintRuntime::new(Arc::clone(&automaton), Arc::clone(&vocabulary), &[EOS], 8)
            .expect("second runtime");
    assert_eq!(Arc::strong_count(&automaton), 3);

    // The first request advances; the second is untouched and has computed
    // no masks of its own.
    assert_eq!(first.advance(0), Ok(ConstraintStep::Continue));
    assert_eq!(second.state(), automaton.start());
    assert_eq!(second.masks_computed(), 0);

    // A token the grammar refuses in the second request leaves the first alone.
    let first_state = first.state();
    assert!(second.advance(3).is_err());
    assert_eq!(first.state(), first_state);
    assert_eq!(second.state(), automaton.start());

    // Cancelling the first request mid-output releases only its own state.
    drop(first);
    assert_eq!(Arc::strong_count(&automaton), 2);

    // The second request still completes to its own end.
    assert_eq!(second.advance(2), Ok(ConstraintStep::Continue));
    assert_eq!(second.advance(3), Ok(ConstraintStep::Continue));
    assert_eq!(second.advance(EOS), Ok(ConstraintStep::Finished));

    // A later request over the same automaton starts from the start state.
    let mut third = ConstraintRuntime::new(Arc::clone(&automaton), vocabulary, &[EOS], 8)
        .expect("third runtime");
    assert_eq!(third.state(), automaton.start());
    assert_eq!(third.advance(1), Ok(ConstraintStep::Continue));
}
