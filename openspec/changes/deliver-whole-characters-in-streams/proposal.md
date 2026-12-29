# Proposal: Deliver whole characters in generation streams

## Why
A character can span several tokens: many emoji take two or three. Until its
last token, the decoded text ends with U+FFFD. The stream sent that U+FFFD, then
found that the completed text no longer started with what it had sent, and sent
nothing for the real character. A streamed answer therefore showed `�` where the
final text had an emoji, against the requirement that the deltas have "no
duplicated or missing text". `Magnetar-server` found it with
`Qwen2.5-0.5B-Instruct`, whose reply to a prompt with an emoji was damaged.

## What Changes
- A character that the last tokens leave incomplete is held back, and delivered
  whole with the token that completes it.
- The three copies of the code that computes the deltas become one.
- `Finished` gains `text_delta`, the end of the text that no token delivered. A
  generation can end in the middle of a character, or with a real U+FFFD, and
  the decoded text does not tell one from the other. The deltas joined are then
  always the final text.

## Impact
- Every host that streams: the events keep their order. A host that names every
  field of `Finished` must add `text_delta`, and a host that forwards the text
  must forward this one too.
- Code: `magnetar-runtime/src/first_native_runtime/text_deltas.rs`.
