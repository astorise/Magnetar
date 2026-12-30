//! The text each generated token adds to a stream.

use super::*;

#[cfg(test)]
mod tests;

/// Decodes the whole generation at each token and keeps what is new.
///
/// Not built on `Tokenizer::streaming_decode`: the Hugging Face tokenizer has
/// no incremental state, and decoding a token alone loses what its decoder
/// does between tokens, such as their joining. The cost is `O(n)` per token.
pub(super) struct TextDeltas<T> {
    tokenizer: T,
    tokens: Vec<TokenId>,
    delivered: String,
    /// What the last text ends with and no delta has yet.
    held: String,
}

impl<T: Tokenizer> TextDeltas<T> {
    pub(super) fn new(tokenizer: T) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            delivered: String::new(),
            held: String::new(),
        }
    }

    /// The stream event of the next generated token.
    pub(super) fn event(&mut self, token_id: TokenId) -> GenerationStreamEvent {
        self.tokens.push(token_id);
        let text = match decode_tokens_streaming(
            &self.tokenizer,
            StreamingDecodeRequest::new(self.tokens.clone()),
        ) {
            Ok(decoded) => Some(decoded.text),
            Err(error) => self.lossy_text(&error),
        };
        let text_delta =
            text.and_then(|text| next_delta(&mut self.delivered, &mut self.held, &text));
        GenerationStreamEvent::Token {
            token_id,
            text_delta,
        }
    }

    /// The whole generation decoded from its bytes, lossily, after `decode`
    /// failed. `None` when the tokenizer has no bytes: no text is delivered
    /// for the token, and the failure is reported on stderr.
    fn lossy_text(&self, error: &InferenceApiError) -> Option<String> {
        match self.tokenizer.decode_bytes(&self.tokens) {
            Some(bytes) => Some(String::from_utf8_lossy(&bytes).into_owned()),
            None => {
                eprintln!(
                    "[text deltas] warning: decode failed and the tokenizer has no bytes to decode lossily, no text delta for this token: {error:?}"
                );
                None
            }
        }
    }

    /// The text no delta carried, once no token follows: a character left
    /// incomplete, or one that really is U+FFFD.
    pub(super) fn rest(self) -> Option<String> {
        (!self.held.is_empty()).then_some(self.held)
    }
}

/// What `text` adds to `delivered`, up to a character its last tokens leave
/// incomplete. Such a character decodes to U+FFFD until the token that
/// completes it, which then delivers it whole. The decoded text does not tell
/// it from a real U+FFFD, so both are `held` until the next token or the end.
///
/// When `text` no longer starts with what was delivered (the tokenizer
/// rewrote earlier text, for instance by cleaning up spaces before
/// punctuation), the delta is the whole new text, so that the rewrite shows
/// in the deltas instead of being dropped. The deltas joined then repeat
/// the text that was rewritten; nothing reconciles them.
fn next_delta(delivered: &mut String, held: &mut String, text: &str) -> Option<String> {
    let complete = text.trim_end_matches(char::REPLACEMENT_CHARACTER);
    let delta = complete
        .strip_prefix(delivered.as_str())
        .unwrap_or(complete)
        .to_string();
    let delta = (!delta.is_empty()).then_some(delta);
    delivered.replace_range(.., complete);
    held.replace_range(.., &text[complete.len()..]);
    delta
}
