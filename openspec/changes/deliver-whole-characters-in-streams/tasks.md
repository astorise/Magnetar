## 1. Implementation
- [x] 1.1 Compute the text deltas of the three streaming paths (resident model, one-shot, step path) in one place, and hold back an incomplete character until the token that completes it.
- [x] 1.2 Give the end of the text that no token delivered in the `Finished` event, and forward it as a last frame in `invoke_payload_streaming_opaque`.

## 2. Verification
- [x] 2.1 Test a character that spans several tokens, a token that completes one character and starts another, and bytes that never form a character.
- [x] 2.2 Stream a character that spans several tokens from a real checkpoint. Done with `Qwen2.5-0.5B-Instruct` on the Reference CPU Provider, through `Magnetar-server`: the same request with the same seed gave `你好`, ` �`, ` (` before, and gives `你好`, ` `, `🎉`, ` (` now. No automated test covers a real tokenizer here.
- [x] 2.3 Test a generation whose text ends with U+FFFD, and that all the deltas joined are the final text on the one-shot path.
