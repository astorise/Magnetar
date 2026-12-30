## 1. Runtime

- [x] 1.1 Verify the guesses of a served session that is the only one to decode, and give the verified tokens one per step. Tests: the answer, the stream and the counts of the same request run on its own, greedy and seeded, with penalties, at every length, with an EOS token anywhere.
- [x] 1.2 Let sessions share a pass before they guess. Tests: no guess while several decode, guesses again for the one that is left, guesses of each where the model shares no pass.
- [x] 1.3 End an answer on a stop token or a stop sequence at any token of a pass.
- [x] 1.4 Keep the answer when a pass fails, when the model verifies no guess, when the session is cancelled and when a Kernel is revoked with tokens ahead.

## 2. Measurement

- [x] 2.1 Measure a service on a GPU with one client and with several, with and without guesses, on text that repeats itself and on text that does not.

  2026-12-30, GPU run [52812370340](https://github.com/astorise/Magnetar/actions/runs/52812370340): RTX 3060, `Qwen2.5-0.5B-Instruct`, Magnetar-server at `a598e89` over HTTP, answers up to 300 tokens, medians of 5 (lowest and highest). Every answer is the one given without guesses.

  | Tokens per second | No guess | Up to 4 | Up to 7 |
  |---|---|---|---|
  | A Python class rewritten | 226.6 (225.5-228.2) | 285.9 (282.0-292.1) | 325.1 (307.5-341.7) |
  | A list turned into JSON | 229.6 (227.6-230.3) | 197.4 (193.1-199.3) | 201.3 (199.8-205.8) |
  | A story | 235.0 (234.8-235.6) | 221.8 (221.1-222.2) | 215.1 (214.1-216.5) |
  | Four requests at once, prompts included | 354.5 (316.8-358.5) | 314.8 (298.0-339.4) | 287.7 (275.1-307.6) |

  The first token of a client that arrives while the class is being rewritten: 33 ms (30-149), 165 ms (162-186), 171 ms (164-187).

  The losses are larger than those of a request run on its own (JSON 235.2 to 228.1, story 235.0 to 231.3): in a service, each request records its passes again. A trace of the same server on a CPU, with up to 7 guesses, counts 2 to 4 captures of verification passes in each request. A recording is tied to the KV stores it was captured with, a prompt over 128 tokens has stores of its own, and only four recordings of lone sessions are kept. So guesses stay off by default in the service until a recording serves other stores.

## 3. Service (its own repository)

- [ ] 3.1 Let an operator turn it on, and report the tokens guessed and accepted.
