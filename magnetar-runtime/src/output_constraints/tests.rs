use super::*;
use std::collections::BTreeSet;

const BUDGETS: ConstraintBudgets = ConstraintBudgets {
    max_source_bytes: 4096,
    max_nfa_states: 16_384,
    max_dfa_states: 2_048,
    max_repeat: 128,
    max_nesting: 16,
    max_mask_cache_states: 256,
};

fn compile_regex(pattern: &str) -> CompiledConstraint {
    compile(&OutputGrammar::Regex(pattern.into()), &BUDGETS)
        .unwrap_or_else(|error| panic!("{pattern:?} should compile: {error}"))
}

fn compile_schema(schema: &str) -> CompiledConstraint {
    compile(&OutputGrammar::JsonSchema(schema.into()), &BUDGETS)
        .unwrap_or_else(|error| panic!("schema should compile: {error}"))
}

fn regex_error(pattern: &str, budgets: &ConstraintBudgets) -> OutputConstraintError {
    compile(&OutputGrammar::Regex(pattern.into()), budgets)
        .err()
        .unwrap_or_else(|| panic!("{pattern:?} should be refused"))
}

fn schema_error(schema: &str) -> OutputConstraintError {
    compile(&OutputGrammar::JsonSchema(schema.into()), &BUDGETS)
        .err()
        .unwrap_or_else(|| panic!("schema should be refused: {schema}"))
}

/// Reference semantics: the end positions `node` can reach from `start`,
/// computed on the AST directly, independent of the NFA and DFA builders.
fn reference_ends(node: &Node, input: &[u8], start: usize) -> BTreeSet<usize> {
    match node {
        Node::Empty => BTreeSet::from([start]),
        Node::Literal(bytes) => {
            if input[start..].starts_with(bytes) {
                BTreeSet::from([start + bytes.len()])
            } else {
                BTreeSet::new()
            }
        }
        Node::Class(set) => {
            if start < input.len() && set.contains(input[start]) {
                BTreeSet::from([start + 1])
            } else {
                BTreeSet::new()
            }
        }
        Node::Seq(items) => items
            .iter()
            .fold(BTreeSet::from([start]), |positions, item| {
                positions
                    .into_iter()
                    .flat_map(|p| reference_ends(item, input, p))
                    .collect()
            }),
        Node::Alt(branches) => branches
            .iter()
            .flat_map(|branch| reference_ends(branch, input, start))
            .collect(),
        Node::Repeat { node, min, max } => {
            let mut layer = BTreeSet::from([start]);
            let mut result = BTreeSet::new();
            let bound = input.len() + *min as usize + 2;
            for count in 0..=bound {
                let within_max = max.is_none_or(|max| count <= max as usize);
                if !within_max {
                    break;
                }
                if count >= *min as usize {
                    result.extend(layer.iter().copied());
                }
                layer = layer
                    .into_iter()
                    .flat_map(|p| reference_ends(node, input, p))
                    .collect();
                if layer.is_empty() {
                    break;
                }
            }
            result
        }
        Node::Object(_) | Node::Array(_) => panic!("reference covers regex nodes only"),
    }
}

fn reference_matches(pattern: &str, input: &[u8]) -> bool {
    let node = parse_regex(pattern, &BUDGETS).expect("reference pattern parses");
    reference_ends(&node, input, 0).contains(&input.len())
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

#[test]
fn regex_automaton_agrees_with_reference_semantics_exhaustively() {
    let patterns = [
        "abc",
        "a|bc|",
        "(ab|c)+a?",
        "a*b{2}c{1,3}",
        "[a-b]{0,2}c",
        "(?:a|b)*c{2,}",
        "a?b?c?",
        "[ab]+(c|ab)*",
        "a{2,4}|b{0}",
        "\\d\\w",
    ];
    let alphabet = b"abc0_1";
    let strings = all_strings(alphabet, 4);
    for pattern in patterns {
        let automaton = compile_regex(pattern);
        for input in &strings {
            assert_eq!(
                automaton.matches(input),
                reference_matches(pattern, input),
                "pattern {pattern:?} on {:?}",
                String::from_utf8_lossy(input)
            );
        }
    }
}

#[test]
fn regex_anchors_and_non_ascii_literals_follow_full_match_semantics() {
    let anchored = compile_regex("^ab$");
    assert!(anchored.matches(b"ab"));
    assert!(!anchored.matches(b"xab"));
    let accented = compile_regex("caf\u{e9}");
    assert!(accented.matches("caf\u{e9}".as_bytes()));
    assert!(!accented.matches(b"cafe"));
}

#[test]
fn regex_unsupported_features_are_named_not_approximated() {
    let cases = [
        (".", "'.' wildcard"),
        ("[^a]", "negated class"),
        ("a+?", "lazy quantifier"),
        ("a\\b", "word boundary"),
        ("(a)\\1", "backreference"),
        ("(?=a)a", "group modifier"),
        ("a^b", "anchor"),
        ("\\x41", "escape"),
        ("[\u{e9}]", "non-ASCII character in a class"),
    ];
    for (pattern, expected) in cases {
        match regex_error(pattern, &BUDGETS) {
            OutputConstraintError::Unsupported { feature } => {
                assert!(
                    feature.contains(expected),
                    "{pattern:?} reported {feature:?}, expected {expected:?}"
                );
            }
            other => panic!("{pattern:?} should be unsupported, got {other:?}"),
        }
    }
}

#[test]
fn regex_malformed_patterns_are_invalid_grammar() {
    for pattern in [
        "*a", "a**", "(ab", "ab)", "[a-", "[z-a]", "a{3,2}", "a{,2}", "a{2",
    ] {
        assert!(
            matches!(
                regex_error(pattern, &BUDGETS),
                OutputConstraintError::InvalidGrammar { .. }
            ),
            "{pattern:?} should be an invalid grammar"
        );
    }
}

#[test]
fn regex_budgets_name_the_exhausted_item() {
    let long = "a".repeat(5000);
    assert_eq!(
        regex_error(&long, &BUDGETS),
        OutputConstraintError::BudgetExceeded {
            budget: "source bytes",
            limit: 4096
        }
    );
    assert_eq!(
        regex_error("a{0,200}", &BUDGETS),
        OutputConstraintError::BudgetExceeded {
            budget: "regex repeat bound",
            limit: 128
        }
    );
    let deep = format!("{}a{}", "(".repeat(17), ")".repeat(17));
    assert_eq!(
        regex_error(&deep, &BUDGETS),
        OutputConstraintError::BudgetExceeded {
            budget: "regex nesting",
            limit: 16
        }
    );
    let tight_nfa = ConstraintBudgets {
        max_nfa_states: 8,
        ..BUDGETS
    };
    assert_eq!(
        regex_error("abcdefghijklmnop", &tight_nfa),
        OutputConstraintError::BudgetExceeded {
            budget: "nfa states",
            limit: 8
        }
    );
    // (a|b)*a(a|b){10} needs about 2^11 DFA states.
    let tight_dfa = ConstraintBudgets {
        max_dfa_states: 64,
        ..BUDGETS
    };
    assert_eq!(
        regex_error("(a|b)*a(a|b){10}", &tight_dfa),
        OutputConstraintError::BudgetExceeded {
            budget: "dfa states",
            limit: 64
        }
    );
}

#[test]
fn schema_object_emits_required_and_optional_members_in_key_order() {
    let automaton = compile_schema(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a"]}"#,
    );
    for accepted in [
        r#"{"a":1}"#,
        r#"{"a":-12,"b":"x\"y"}"#,
        r#"{"a":0,"b":"caf\u00e9"}"#,
        r#"{"a":10,"b":""}"#,
    ] {
        assert!(automaton.matches(accepted.as_bytes()), "{accepted}");
    }
    for rejected in [
        r"{}",
        r#"{"b":"x"}"#,
        r#"{"a":01}"#,
        r#"{"a":1,}"#,
        r#"{"b":"x","a":1}"#,
        r#"{"a":1,"c":2}"#,
        r#"{"a": 1}"#,
        r#"{"a":1}x"#,
        r#"{"a":1.5}"#,
        r#"{"a":"1"}"#,
        r#"{"a":1,"b":"\ud800"}"#,
        r#"{"a":1,"b":"\ud83d\ude00"}"#,
    ] {
        assert!(!automaton.matches(rejected.as_bytes()), "{rejected}");
    }
}

#[test]
fn schema_scalars_and_arrays_follow_their_types() {
    let numbers = compile_schema(r#"{"type":"number"}"#);
    for value in ["0", "-1.5", "2e10", "3.25E-2"] {
        assert!(numbers.matches(value.as_bytes()), "{value}");
    }
    for value in ["01", "1.", ".5", "1e", "--1"] {
        assert!(!numbers.matches(value.as_bytes()), "{value}");
    }
    let flags = compile_schema(r#"{"type":"boolean"}"#);
    assert!(flags.matches(b"true") && flags.matches(b"false") && !flags.matches(b"null"));
    let nothing = compile_schema(r#"{"type":"null"}"#);
    assert!(nothing.matches(b"null") && !nothing.matches(b"nul"));
    let list = compile_schema(r#"{"type":"array","items":{"type":"integer"}}"#);
    for value in ["[]", "[1]", "[1,-2,3]"] {
        assert!(list.matches(value.as_bytes()), "{value}");
    }
    for value in ["[,]", "[1,]", "[1 ]", "[1,2"] {
        assert!(!list.matches(value.as_bytes()), "{value}");
    }
}

#[test]
fn schema_enum_and_const_accept_only_their_literals() {
    let colours = compile_schema(r#"{"enum":["red","green",1]}"#);
    assert!(
        colours.matches(br#""red""#) && colours.matches(b"1") && colours.matches(br#""green""#)
    );
    assert!(!colours.matches(br#""blue""#) && !colours.matches(b"2"));
    let fixed = compile_schema(r#"{"const":"yes"}"#);
    assert!(fixed.matches(br#""yes""#) && !fixed.matches(br#""no""#));
}

#[test]
fn schema_unsupported_keywords_and_shapes_are_named() {
    let cases = [
        (r#"{"type":"string","pattern":"^a"}"#, "keyword 'pattern'"),
        (r##"{"$ref":"#/defs/x"}"##, "keyword '$ref'"),
        (r#"{"anyOf":[{"type":"string"}]}"#, "keyword 'anyOf'"),
        (r#"{"type":"string","minLength":2}"#, "keyword 'minLength'"),
        (r#"{"type":["string","null"]}"#, "type union"),
        (r#"{"type":"array"}"#, "array without items"),
        (
            r#"{"type":"object","additionalProperties":true}"#,
            "additionalProperties other than false",
        ),
        (r"true", "boolean or non-object schema"),
        (r#"{"enum":[]}"#, "enum must not be empty"),
    ];
    for (schema, expected) in cases {
        let error = schema_error(schema);
        let text = error.to_string();
        assert!(text.contains(expected), "{schema} reported {text:?}");
    }
    assert!(matches!(
        schema_error(r#"{"type":"integer","enum":["one"]}"#),
        OutputConstraintError::InvalidGrammar { .. }
    ));
    assert!(matches!(
        schema_error(r#"{"type":"object","required":["x"],"properties":{}}"#),
        OutputConstraintError::InvalidGrammar { .. }
    ));
}

#[test]
fn schema_nesting_budget_is_enforced() {
    let mut schema = String::from(r#"{"type":"integer"}"#);
    for _ in 0..20 {
        schema = format!(r#"{{"type":"array","items":{schema}}}"#);
    }
    assert_eq!(
        schema_error(&schema),
        OutputConstraintError::BudgetExceeded {
            budget: "schema nesting",
            limit: 16
        }
    );
}

/// A small JSON Schema validator for the subset the compiler emits, used as
/// the oracle for generated documents.
fn validates(schema: &serde_json::Value, document: &serde_json::Value) -> bool {
    use serde_json::Value;
    let object = schema.as_object().expect("object schema");
    if let Some(Value::Array(values)) = object.get("enum") {
        return values.contains(document);
    }
    if let Some(value) = object.get("const") {
        return value == document;
    }
    match object.get("type").and_then(Value::as_str).expect("typed") {
        "string" => document.is_string(),
        // Any number without a fractional part is an integer in JSON Schema,
        // including ones beyond 64 bits.
        "integer" => document.as_f64().is_some_and(|value| value.fract() == 0.0),
        "number" => document.is_number(),
        "boolean" => document.is_boolean(),
        "null" => document.is_null(),
        "array" => document.as_array().is_some_and(|items| {
            let item_schema = &object["items"];
            items.iter().all(|item| validates(item_schema, item))
        }),
        "object" => {
            let Some(members) = document.as_object() else {
                return false;
            };
            let properties = object
                .get("properties")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let required = object
                .get("required")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            required
                .iter()
                .all(|name| members.contains_key(name.as_str().expect("name")))
                && members.iter().all(|(name, value)| {
                    properties
                        .get(name)
                        .is_some_and(|sub| validates(sub, value))
                })
        }
        other => panic!("validator does not know type {other}"),
    }
}

/// A deterministic xorshift generator, so failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

#[test]
fn schema_generated_documents_validate_against_the_declared_schema() {
    let schema_text = r#"{
        "type":"object",
        "properties":{
            "id":{"type":"integer"},
            "name":{"type":"string"},
            "ok":{"type":"boolean"},
            "tags":{"type":"array","items":{"enum":["x","y"]}},
            "inner":{"type":"object","properties":{"v":{"type":"number"}},"required":["v"]}
        },
        "required":["id","ok"]
    }"#;
    let schema: serde_json::Value = serde_json::from_str(schema_text).expect("schema is JSON");
    let automaton = compile_schema(schema_text);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut validated = 0usize;
    let mut distinct = BTreeSet::new();
    for _ in 0..1200 {
        let mut state = automaton.start();
        let mut bytes = Vec::new();
        let mut finished = false;
        for _ in 0..400 {
            if automaton.is_accepting(state) && rng.below(4) == 0 {
                finished = true;
                break;
            }
            let allowed: Vec<u8> = (0..=255u8)
                .filter(|byte| automaton.step(state, *byte).is_some())
                .collect();
            if allowed.is_empty() {
                break;
            }
            let byte = allowed[rng.below(allowed.len())];
            bytes.push(byte);
            state = automaton.step(state, byte).expect("allowed byte steps");
        }
        if !finished {
            continue;
        }
        let document: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_else(|error| {
            panic!("not JSON {:?}: {error}", String::from_utf8_lossy(&bytes))
        });
        assert!(
            validates(&schema, &document),
            "generated document does not validate: {}",
            String::from_utf8_lossy(&bytes)
        );
        distinct.insert(bytes);
        validated += 1;
    }
    assert!(validated >= 100, "only {validated} documents completed");
    assert!(
        distinct.len() >= 50,
        "only {} distinct documents",
        distinct.len()
    );
}

// ---------------------------------------------------------------------------
// Token masking on synthetic vocabularies.
// ---------------------------------------------------------------------------

/// Tokens: 0 `a`, 1 `b`, 2 `ab`, 3 `c`, 4 EOS (no bytes).
fn small_vocabulary() -> Arc<TokenVocabulary> {
    Arc::new(
        TokenVocabulary::new(vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"ab".to_vec(),
            b"c".to_vec(),
            Vec::new(),
        ])
        .expect("vocabulary"),
    )
}

fn runtime_for(pattern: &str, vocabulary: Arc<TokenVocabulary>, cache: usize) -> ConstraintRuntime {
    ConstraintRuntime::new(Arc::new(compile_regex(pattern)), vocabulary, &[4], cache)
        .expect("runtime")
}

fn allowed_tokens(runtime: &mut ConstraintRuntime, vocabulary_len: usize) -> Vec<TokenId> {
    let mask = runtime.allowed().expect("mask");
    (0..vocabulary_len as TokenId)
        .filter(|token| ConstraintRuntime::mask_contains(&mask, *token))
        .collect()
}

#[test]
fn masks_follow_the_state_and_allow_eos_only_when_accepting() {
    let vocabulary = small_vocabulary();
    let mut runtime = runtime_for("ab", Arc::clone(&vocabulary), 8);
    assert_eq!(allowed_tokens(&mut runtime, 5), vec![0, 2]);
    assert_eq!(runtime.advance(0), Ok(ConstraintStep::Continue));
    assert_eq!(allowed_tokens(&mut runtime, 5), vec![1]);
    assert_eq!(runtime.advance(1), Ok(ConstraintStep::Continue));
    assert!(runtime.is_accepting());
    assert_eq!(allowed_tokens(&mut runtime, 5), vec![4]);
    assert_eq!(runtime.advance(4), Ok(ConstraintStep::Finished));
}

#[test]
fn eos_committed_before_acceptance_is_refused() {
    let mut runtime = runtime_for("ab", small_vocabulary(), 8);
    assert_eq!(
        runtime.advance(4),
        Err(OutputConstraintError::EosNotAccepting {
            state: runtime.state()
        })
    );
}

#[test]
fn a_token_outside_the_grammar_is_refused_and_leaves_the_state_unchanged() {
    let mut runtime = runtime_for("ab", small_vocabulary(), 8);
    let before = runtime.state();
    assert_eq!(
        runtime.advance(3),
        Err(OutputConstraintError::TokenRejected { token_id: 3 })
    );
    assert_eq!(runtime.state(), before);
}

#[test]
fn a_state_with_no_valid_token_is_a_structured_error_not_a_hang() {
    // Only `a` exists, so after `a` the grammar `ab` has no continuation.
    let vocabulary =
        Arc::new(TokenVocabulary::new(vec![b"a".to_vec(), Vec::new()]).expect("vocabulary"));
    let mut runtime = runtime_for("ab", Arc::clone(&vocabulary), 8);
    assert_eq!(runtime.advance(0), Ok(ConstraintStep::Continue));
    let error = runtime
        .allowed()
        .expect_err("no token keeps the output valid");
    assert_eq!(
        error,
        OutputConstraintError::NoValidToken {
            state: runtime.state(),
            accepting: false
        }
    );
}

#[test]
fn masked_logits_are_negative_infinity_for_disallowed_tokens() {
    let mut runtime = runtime_for("ab", small_vocabulary(), 8);
    let mut logits = vec![0.5f32, 9.0, 0.1, 7.0, 3.0];
    assert_eq!(runtime.mask_logits(&mut logits), Ok(2));
    assert_eq!(logits[0], 0.5);
    assert_eq!(logits[2], 0.1);
    assert_eq!(logits[1], f32::NEG_INFINITY);
    assert_eq!(logits[3], f32::NEG_INFINITY);
    assert_eq!(logits[4], f32::NEG_INFINITY);
    let mut short = vec![0.0f32; 3];
    assert!(matches!(
        runtime.mask_logits(&mut short),
        Err(OutputConstraintError::VocabularyInvalid { .. })
    ));
}

#[test]
fn per_state_masks_are_computed_once_and_the_cache_is_bounded() {
    let vocabulary = small_vocabulary();
    let mut runtime = runtime_for("ab", Arc::clone(&vocabulary), 8);
    runtime.allowed().expect("mask");
    runtime.allowed().expect("mask");
    assert_eq!(
        runtime.masks_computed(),
        1,
        "a repeated state hits the cache"
    );
    runtime.advance(0).expect("a");
    runtime.allowed().expect("mask");
    assert_eq!(runtime.masks_computed(), 2);

    // With room for one mask, alternating between two states recomputes.
    let mut tight = runtime_for("ab", Arc::clone(&vocabulary), 1);
    tight.allowed().expect("start");
    tight.advance(0).expect("a");
    tight.allowed().expect("after a");
    tight.allowed().expect("after a again");
    assert_eq!(tight.masks_computed(), 2);
}

#[test]
fn a_zero_mask_cache_is_refused() {
    let error = ConstraintRuntime::new(Arc::new(compile_regex("a")), small_vocabulary(), &[], 0)
        .err()
        .expect("refused");
    assert!(matches!(
        error,
        OutputConstraintError::BudgetExceeded {
            budget: "mask cache states",
            ..
        }
    ));
}

#[test]
fn a_request_without_a_vocabulary_is_refused_before_compilation() {
    let parameters = GenerationParameters {
        output_constraint: Some(OutputConstraint::regex("a")),
        ..GenerationParameters::default()
    };
    let error = ConstraintRuntime::for_request(&parameters, &[])
        .err()
        .expect("refused");
    assert!(matches!(
        error,
        OutputConstraintError::VocabularyInvalid { .. }
    ));
}

#[test]
fn constrained_random_walks_over_a_synthetic_vocabulary_follow_the_grammar() {
    // Multi-byte tokens over `{a, b, c, 1}` plus EOS (the last id).
    let alphabet = *b"abc1";
    let mut token_bytes: Vec<Vec<u8>> = Vec::new();
    for string in all_strings(&alphabet, 3).into_iter().skip(1) {
        token_bytes.push(string);
    }
    token_bytes.push(Vec::new());
    let eos = (token_bytes.len() - 1) as TokenId;
    let vocabulary = Arc::new(TokenVocabulary::new(token_bytes.clone()).expect("vocabulary"));
    let patterns = ["(ab|c)+a?", "a{2,4}1?", "[ab]{1,3}(c|1)"];
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for pattern in patterns {
        let automaton = Arc::new(compile_regex(pattern));
        let mut finished_runs = 0usize;
        for _ in 0..200 {
            let mut runtime =
                ConstraintRuntime::new(Arc::clone(&automaton), Arc::clone(&vocabulary), &[eos], 16)
                    .expect("runtime");
            let mut emitted = Vec::new();
            let mut done = false;
            for _ in 0..24 {
                let mask = runtime.allowed().expect("a valid token exists");
                let allowed: Vec<TokenId> = (0..token_bytes.len() as TokenId)
                    .filter(|token| ConstraintRuntime::mask_contains(&mask, *token))
                    .collect();
                let token = allowed[rng.below(allowed.len())];
                match runtime.advance(token).expect("masked token is accepted") {
                    ConstraintStep::Finished => {
                        done = true;
                        break;
                    }
                    ConstraintStep::Continue => {
                        emitted.extend_from_slice(&token_bytes[token as usize]);
                    }
                }
            }
            if done {
                finished_runs += 1;
                assert!(
                    reference_matches(pattern, &emitted),
                    "{pattern:?} finished on {:?}",
                    String::from_utf8_lossy(&emitted)
                );
            } else {
                // Not finished: still a prefix of some match.
                assert!(
                    automaton.run(automaton.start(), &emitted).is_some(),
                    "{pattern:?} emitted a non-prefix"
                );
            }
        }
        assert!(finished_runs > 0, "{pattern:?} never completed");
    }
}

#[test]
fn json_constrained_walks_over_a_byte_vocabulary_validate() {
    let schema_text = r#"{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}},"required":["n"]}"#;
    let schema: serde_json::Value = serde_json::from_str(schema_text).expect("schema");
    // Every byte is its own token, plus EOS.
    let mut token_bytes: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
    token_bytes.push(Vec::new());
    let eos = (token_bytes.len() - 1) as TokenId;
    let vocabulary = Arc::new(TokenVocabulary::new(token_bytes).expect("vocabulary"));
    let automaton = Arc::new(compile_schema(schema_text));
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut validated = 0usize;
    for _ in 0..120 {
        let mut runtime =
            ConstraintRuntime::new(Arc::clone(&automaton), Arc::clone(&vocabulary), &[eos], 4)
                .expect("runtime");
        let mut bytes = Vec::new();
        for _ in 0..300 {
            let mask = runtime.allowed().expect("valid token");
            let allowed: Vec<TokenId> = (0..=eos)
                .filter(|token| ConstraintRuntime::mask_contains(&mask, *token))
                .collect();
            let token = allowed[rng.below(allowed.len())];
            if runtime.advance(token).expect("accepted") == ConstraintStep::Finished {
                let document: serde_json::Value =
                    serde_json::from_slice(&bytes).expect("finished output is JSON");
                assert!(
                    validates(&schema, &document),
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                validated += 1;
                break;
            }
            bytes.push(token as u8);
        }
    }
    assert!(validated >= 10, "only {validated} outputs finished");
}

#[test]
fn step_path_refusal_names_the_constraint_only_when_present() {
    let plain = GenerationParameters::default();
    assert!(step_path_refusal(&plain).is_none());
    let constrained = GenerationParameters {
        output_constraint: Some(OutputConstraint::regex("a")),
        ..GenerationParameters::default()
    };
    assert!(matches!(
        step_path_refusal(&constrained),
        Some(InferenceApiError::Unsupported { .. })
    ));
}

#[test]
fn errors_map_to_the_structured_inference_api_variants() {
    assert!(matches!(
        InferenceApiError::from(OutputConstraintError::Unsupported {
            feature: "'.' wildcard".into()
        }),
        InferenceApiError::Unsupported { .. }
    ));
    assert!(matches!(
        InferenceApiError::from(OutputConstraintError::NoValidToken {
            state: 1,
            accepting: false
        }),
        InferenceApiError::GenerationFailed { .. }
    ));
    assert!(matches!(
        InferenceApiError::from(OutputConstraintError::BudgetExceeded {
            budget: "dfa states",
            limit: 1
        }),
        InferenceApiError::GenerationRejected { .. }
    ));
}

#[test]
fn a_constraint_is_refused_at_validation_only_with_prefix_reuse_or_speculation() {
    use crate::generation::GenerationError;
    let constrained = GenerationParameters {
        output_constraint: Some(OutputConstraint::regex("a")),
        ..GenerationParameters::default()
    };
    assert!(constrained.validate().is_ok());
    let stepped = GenerationParameters {
        prefix_scope: Some("scope".into()),
        ..constrained
    };
    assert!(matches!(
        stepped.validate(),
        Err(GenerationError::ParameterInvalid {
            parameter: "output constraint",
            ..
        })
    ));
}

#[test]
fn a_decoder_that_joins_tokens_is_not_compositional() {
    // Whole-sequence decoding joins tokens with a space, as a real BPE decoder
    // can: the per-token bytes concatenate to "abcd" but the text is "a b c d".
    let token_bytes: Vec<Vec<u8>> = (0..8u8).map(|byte| vec![b'a' + byte]).collect();
    let mut joining = |ids: &[u32]| {
        Some(
            ids.iter()
                .map(|id| char::from(b'a' + *id as u8).to_string())
                .collect::<Vec<_>>()
                .join(" "),
        )
    };
    let reason = super::decoding_composition_failure(&token_bytes, &mut joining)
        .expect("a joining decoder is refused");
    assert!(reason.contains("not compositional"), "{reason}");
}

#[test]
fn a_concatenating_decoder_is_compositional() {
    let token_bytes: Vec<Vec<u8>> = (0..8u8).map(|byte| vec![b'a' + byte]).collect();
    let mut concatenating = |ids: &[u32]| {
        Some(
            ids.iter()
                .map(|id| char::from(b'a' + *id as u8))
                .collect::<String>(),
        )
    };
    assert_eq!(
        super::decoding_composition_failure(&token_bytes, &mut concatenating),
        None
    );
    let mut failing = |_: &[u32]| None;
    assert!(super::decoding_composition_failure(&token_bytes, &mut failing).is_some());
}

#[test]
fn an_enum_or_const_with_a_type_union_is_unsupported() {
    for schema in [
        r#"{"type":["string","null"],"const":42}"#,
        r#"{"type":["string","null"],"enum":["a",null]}"#,
    ] {
        let error = schema_error(schema);
        assert!(
            matches!(&error, OutputConstraintError::Unsupported { feature } if feature.contains("type union")),
            "{error:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// The EBNF kind, wired through the shared `compile` entry (E10, 2.1).
// ---------------------------------------------------------------------------

fn compile_ebnf(text: &str) -> CompiledConstraint {
    compile(&OutputGrammar::Ebnf(text.into()), &BUDGETS)
        .unwrap_or_else(|error| panic!("{text:?} should compile: {error}"))
}

fn ebnf_error(text: &str, budgets: &ConstraintBudgets) -> OutputConstraintError {
    compile(&OutputGrammar::Ebnf(text.into()), budgets)
        .err()
        .unwrap_or_else(|| panic!("{text:?} should be refused"))
}

#[test]
fn ebnf_constructor_carries_the_default_budgets_and_no_vocabulary() {
    let constraint = OutputConstraint::ebnf("s = \"a\" ;");
    assert_eq!(
        constraint.grammar,
        OutputGrammar::Ebnf("s = \"a\" ;".into())
    );
    assert_eq!(constraint.budgets, ConstraintBudgets::default());
    assert!(constraint.vocabulary.is_none());
}

#[test]
fn ebnf_kind_compiles_through_the_shared_entry() {
    let automaton = compile_ebnf("s = \"a\" \"b\" | \"c\" ;");
    assert!(automaton.matches(b"ab"));
    assert!(automaton.matches(b"c"));
    assert!(!automaton.matches(b"a"));
    assert!(!automaton.matches(b"abc"));
}

#[test]
fn ebnf_tail_recursion_compiles_and_matches() {
    let automaton = compile_ebnf("s = \"x\" s | \"y\" ;");
    assert!(automaton.matches(b"y"));
    assert!(automaton.matches(b"xy"));
    assert!(automaton.matches(b"xxy"));
    assert!(!automaton.matches(b"x"));
}

#[test]
fn ebnf_kind_serves_the_runtime_semantics_of_the_equivalent_regex() {
    // `s = "a" "b" ;` over the small vocabulary must traverse the same
    // allowed-token states as the regex "ab" does in
    // `masks_follow_the_state_and_allow_eos_only_when_accepting`.
    let vocabulary = small_vocabulary();
    let mut runtime = ConstraintRuntime::new(
        Arc::new(compile_ebnf("s = \"a\" \"b\" ;")),
        Arc::clone(&vocabulary),
        &[4],
        8,
    )
    .expect("runtime");
    assert_eq!(allowed_tokens(&mut runtime, 5), vec![0, 2]);
    assert_eq!(runtime.advance(0), Ok(ConstraintStep::Continue));
    assert_eq!(allowed_tokens(&mut runtime, 5), vec![1]);
    assert_eq!(runtime.advance(1), Ok(ConstraintStep::Continue));
    assert!(runtime.is_accepting());
    assert_eq!(allowed_tokens(&mut runtime, 5), vec![4]);
    assert_eq!(runtime.advance(4), Ok(ConstraintStep::Finished));
}

#[test]
fn ebnf_eos_committed_before_acceptance_is_refused() {
    let mut runtime = ConstraintRuntime::new(
        Arc::new(compile_ebnf("s = \"a\" \"b\" ;")),
        small_vocabulary(),
        &[4],
        8,
    )
    .expect("runtime");
    assert_eq!(
        runtime.advance(4),
        Err(OutputConstraintError::EosNotAccepting {
            state: runtime.state()
        })
    );
}

#[test]
fn ebnf_left_recursion_is_refused_by_name() {
    assert_eq!(
        ebnf_error("s = s \"a\" | \"b\" ;", &BUDGETS),
        OutputConstraintError::Unsupported {
            feature: "left recursion in rule `s`".into()
        }
    );
}

#[test]
fn ebnf_non_tail_recursion_is_refused_by_name() {
    assert_eq!(
        ebnf_error("s = \"(\" s \")\" | \"x\" ;", &BUDGETS),
        OutputConstraintError::Unsupported {
            feature: "non-tail recursion: rule `s` refers to rule `s` inside a cycle".into()
        }
    );
}

#[test]
fn ebnf_undefined_rule_is_refused_by_name() {
    assert_eq!(
        ebnf_error("s = \"a\" t ;", &BUDGETS),
        OutputConstraintError::InvalidGrammar {
            reason: "rule `t` is referenced but never defined".into()
        }
    );
}

#[test]
fn ebnf_source_byte_budget_is_enforced_through_the_shared_entry() {
    let budgets = ConstraintBudgets {
        max_source_bytes: 8,
        ..BUDGETS
    };
    assert_eq!(
        ebnf_error("s = \"a\" \"b\" ;", &budgets),
        OutputConstraintError::BudgetExceeded {
            budget: "source bytes",
            limit: 8
        }
    );
}

#[test]
fn ebnf_default_rule_budget_is_enforced_through_the_shared_entry() {
    // 66 distinct rule names exceed the default GrammarBudgets::max_rules
    // (64), which the wired entry applies.
    let mut text = String::from("s = r0 ;\n");
    for index in 0..65 {
        text.push_str(&format!("r{index} = \"a\" ;\n"));
    }
    assert_eq!(
        ebnf_error(&text, &BUDGETS),
        OutputConstraintError::BudgetExceeded {
            budget: "grammar rules",
            limit: 64
        }
    );
}
