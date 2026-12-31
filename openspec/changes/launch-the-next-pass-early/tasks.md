## 1. Runtime

- [x] 1.1 Let a Provider say that its replays run behind the caller, `false` by default.
- [x] 1.2 Begin the next pass of the same sessions once their tokens are known, before they are committed and reported. Test: with a Provider that fails when it is touched before the pass has ended, each session gets the answer it gets alone, whether its tokens are selected on the Device or drawn on the host.
- [x] 1.3 Wait for a pass that was begun before a prompt, an end, a cancellation, the end of the serving, or another pass. Test: each of them, with the same Provider.
- [x] 1.4 Decode a session alone in passes of one row where they begin early. Test: one recording serves two sessions one after the other.
- [x] 1.5 Turn it off with `MAGNETAR_LAUNCH_AHEAD=0` or by a call. Test: no pass begins early.

## 2. Provider

- [ ] 2.1 Say it in the CUDA Provider. Test on a GPU: a selection right after a replay gives the token of that replay.

  Written, with its test, on the Provider's branch `claude/begin-replays-early`. The box is ticked when it is merged and pinned: until then, no pass begins early with the pinned Provider.
- [ ] 2.2 Pin it.

## 3. Measurement

- [x] 3.1 Measure a service on a GPU with 1 to 8 clients, passes begun early and in their turn: throughput, and the same greedy answers.
