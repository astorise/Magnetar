use super::next_delta;

/// The delta of each token, and what the end of the generation has left.
fn deltas(texts: &[&str]) -> (Vec<Option<String>>, String) {
    let (mut delivered, mut held) = (String::new(), String::new());
    let deltas = texts
        .iter()
        .map(|text| next_delta(&mut delivered, &mut held, text))
        .collect();
    (deltas, held)
}

fn some(text: &str) -> Option<String> {
    Some(text.into())
}

#[test]
fn a_character_is_delivered_by_the_token_that_completes_it() {
    assert_eq!(
        deltas(&[
            "Hi",
            "Hi \u{fffd}",
            "Hi \u{fffd}\u{fffd}",
            "Hi 🎉",
            "Hi 🎉!"
        ]),
        (
            vec![some("Hi"), some(" "), None, some("🎉"), some("!")],
            String::new()
        )
    );
}

#[test]
fn a_token_can_complete_a_character_and_start_another() {
    assert_eq!(
        deltas(&["\u{fffd}", "é\u{fffd}", "éà"]),
        (vec![None, some("é"), some("à")], String::new())
    );
}

/// Bytes that never form a character decode to U+FFFD for good: the text
/// that follows them shows it.
#[test]
fn invalid_bytes_are_delivered_with_the_text_that_follows() {
    assert_eq!(
        deltas(&["a\u{fffd}", "a\u{fffd}b"]),
        (vec![some("a"), some("\u{fffd}b")], String::new())
    );
}

/// Nothing tells a last character left incomplete from a real U+FFFD: the end
/// of the generation gives what the text ends with, in both cases.
#[test]
fn the_end_gives_what_no_token_completed() {
    assert_eq!(
        deltas(&["a", "a\u{fffd}"]),
        (vec![some("a"), None], "\u{fffd}".into())
    );
}

/// A token that rewrites text already delivered (here the space before a full
/// stop is cleaned up) delivers the whole new text, rather than dropping it.
#[test]
fn a_rewrite_of_delivered_text_is_delivered_whole() {
    assert_eq!(
        deltas(&["Hi .", "Hi.", "Hi.!"]),
        (vec![some("Hi ."), some("Hi."), some("!")], String::new())
    );
}
