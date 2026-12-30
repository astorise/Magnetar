## 1. Runtime

- [x] 1.1 Verify the guesses of a served session that is the only one to decode, and give the verified tokens one per step. Tests: the answer, the stream and the counts of the same request run on its own, greedy and seeded, with penalties, at every length, with an EOS token anywhere.
- [x] 1.2 Let sessions share a pass before they guess. Tests: no guess while several decode, guesses again for the one that is left, guesses of each where the model shares no pass.
- [x] 1.3 End an answer on a stop token or a stop sequence at any token of a pass.
- [x] 1.4 Keep the answer when a pass fails, when the model verifies no guess, when the session is cancelled and when a Kernel is revoked with tokens ahead.

## 2. Measurement

- [ ] 2.1 Measure a service on a GPU with one client and with several, with and without guesses, on text that repeats itself and on text that does not.

## 3. Service (its own repository)

- [ ] 3.1 Let an operator turn it on, and report the tokens guessed and accepted.
