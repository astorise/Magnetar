## Context

The serving loop plans steps. In each one, a session that decodes gives one token. A verification pass runs one session's pending token and up to 7 guesses, and gives from 1 to 8 tokens.

## Decisions

### D1. One token per step, whatever the pass verified

The executor keeps the tokens a pass verified beyond the first, and gives one at each of the session's next steps without running the model. The loop, its bounded streams, its token budget and its fairness between sessions then need no notion of a step that gives several tokens.

The other way is an outcome with several tokens. It would change a public type, and each rule that counts one token per session and step.

The tokens are committed when their pass is. The session's stores already hold room for its whole answer, so being ahead needs no memory.

### D2. Sharing a pass comes first

A step of several sessions that share a pass is worth more than guesses: on the RTX 3060, two sessions give 305 pieces of text per second together and four 463, on any text, where guesses gain only on text that repeats itself.

A session may therefore guess when it is the only one that decodes at the step, or when the model's sessions cannot share a pass. Waiting tokens count as decoding: while one session gives the tokens it has ahead, another runs ordinary steps. If it guessed too, the two would keep missing each other and never share a pass again.

A pass over 8 rows takes about three times an ordinary step there. A session that arrives waits longer for its first token: 165 to 171 ms instead of 33 in the measurement of task 2.1, more than one such pass. The likely cause is the capture of the passes, which each request repeats.

### D3. The request's own selector reads every row

The rows of the pass go through the `StepSelector` of the session, one after the other, up to the first that is not the guess or that ends the answer. Penalties, seeded sampling, stop tokens and stop sequences therefore behave as they do step by step, and the random stream advances once per token given.

A row that ends the answer is the last one selected. The tokens before it are given first, one per step.

### D4. A session never pays for a guess with its answer

- A model that cannot verify guesses answers without them and says so (`SpeculationUnsupported`), as for a request run on its own. So does a recurrent model. A request run on its own is refused there, but its model is only known to be recurrent once its prompt ran, and by then a served session has begun its answer.
- A pass that fails costs the session its guesses. It goes on with ordinary steps, and its result says why. That is the run of the pass alone: nothing is selected or committed yet. Selecting a token or committing it can fail too, and ends the session, as it ends one that does not guess.
- A Kernel revoked while tokens wait refuses them under the revocation policy, as it refuses a token between its step and its commit.
- A session cancelled with tokens ahead returns those it gave. The others are neither returned nor counted.
