## Why

A session whose output follows a JSON schema, a regular expression or a grammar may only take the tokens that keep its output valid. The Runtime knows which ones before each step, but it applied them to the logits on the host. So a constrained session read its whole row of logits at each step, 0.6 MB for a vocabulary of 151,936 tokens. In a shared pass it was worse: one constrained session brought the rows of all the others to the host, and their tokens were selected there too.

## What Changes

- What a Provider is asked for in a row can name the columns it allows, one bit each. The kernels that skip the excluded columns skip the others too.
- A session under an output constraint asks for its token, or its candidates, on the Device like any other, with the tokens that its constraint allows. So does a request with a mask or a list of allowed tokens.
- When few tokens are allowed, the Provider returns the score of each. The host then settles any rule on them, also a draw that no top-k or top-p bounds.

## Capabilities

### Modified Capabilities

- `device-resident-sampling`: what a row may name.
- `continuous-batching`: a constrained session no longer keeps a shared pass on the host.

## Impact

- `magnetar-provider-api`: `RowSelectionRequest` carries the allowed columns. The type is new with `select-tokens-in-one-ask`, so no published implementation breaks.
- `magnetar-runtime`: `SamplingRequest::allowed_token_mask` becomes an `AllowedTokens`, a shared list of bits, instead of a list of `bool`. `mask.into_iter().collect()` makes one from the old value.
- `magnetar-provider-cuda`: one more list in a row's request.

## Dependencies

- `select-tokens-in-one-ask`: the call that this extends.
- `enforce-precompiled-output-constraints`: where the allowed tokens come from. This change is the masking on the Device that its task 2.1 asks for.

## Non-goals

- Computing the allowed tokens on the Device. They are computed once for each state of a constraint, on the host, and kept.
- Constrained sessions that guess their next tokens.
- Sampling plans, which keep reading their logits.
