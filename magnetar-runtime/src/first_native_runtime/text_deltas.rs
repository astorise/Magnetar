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
}

impl<T: Tokenizer> TextDeltas<T> {
    pub(super) fn new(tokenizer: T) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            delivered: String::new(),
        }
    }

    /// The stream event of the next generated token.
    pub(super) fn event(&mut self, token_id: TokenId) -> GenerationStreamEvent {
        self.tokens.push(token_id);
        let text_delta = decode_tokens_streaming(
            &self.tokenizer,
            StreamingDecodeRequest::new(self.tokens.clone()),
        )
        .ok()
        .and_then(|decoded| next_delta(&mut self.delivered, &decoded.text));
        GenerationStreamEvent::Token {
            token_id,
            text_delta,
        }
    }
}

/// What `text` adds to `delivered`, up to a character its last tokens leave
/// incomplete. Such a character decodes to U+FFFD until the token that
/// completes it, which then delivers it whole.
fn next_delta(delivered: &mut String, text: &str) -> Option<String> {
    let complete = text.trim_end_matches(char::REPLACEMENT_CHARACTER);
    let delta = complete
        .strip_prefix(delivered.as_str())
        .filter(|delta| !delta.is_empty())
        .map(str::to_string);
    delivered.clear();
    delivered.push_str(complete);
    delta
}
