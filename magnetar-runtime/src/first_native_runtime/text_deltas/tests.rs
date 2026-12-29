use super::next_delta;

fn deltas(texts: &[&str]) -> Vec<Option<String>> {
    let mut delivered = String::new();
    texts
        .iter()
        .map(|text| next_delta(&mut delivered, text))
        .collect()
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
        [some("Hi"), some(" "), None, some("🎉"), some("!")]
    );
}

#[test]
fn a_token_can_complete_a_character_and_start_another() {
    assert_eq!(
        deltas(&["\u{fffd}", "é\u{fffd}", "éà"]),
        [None, some("é"), some("à")]
    );
}

/// Bytes that never form a character decode to U+FFFD for good: the text
/// that follows them shows it.
#[test]
fn invalid_bytes_are_delivered_with_the_text_that_follows() {
    assert_eq!(
        deltas(&["a\u{fffd}", "a\u{fffd}b"]),
        [some("a"), some("\u{fffd}b")]
    );
}
