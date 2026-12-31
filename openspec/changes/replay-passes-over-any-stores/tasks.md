## 1. Provider API

- [x] 1.1 Let a Provider replay a captured pass over other stores: `replays_on_other_stores` and `replay_step_on`, each with a default.
- [x] 1.2 Write the check of the stores once, for every Provider. Tests: each store that does not fit is refused.

  The check is `CapturedRowStores`, for Providers to call. The Runtime cannot tell whether one does, and does not rely on it (`design.md`, D6).

## 2. Runtime

- [x] 2.1 Serve any group of as many sessions with one recording. Tests, on a Provider that refuses a replay whose storage moved: other sessions, other positions, a session replaced, stores that are smaller, larger, or released; every logits row compared with the same session alone.
- [x] 2.2 Capture the pass again when a store is larger, and try again after a capture that failed.
- [x] 2.3 Sort the sessions by the size of their stores, in a pass and before a split into several passes.
- [x] 2.4 Bound the recordings, and release them when a prompt lacks memory.
- [x] 2.5 Run the pass node by node on a Provider that keeps to the captured stores.

## 3. Providers (their own repositories)

- [ ] 3.1 Optimized CPU Provider: implement and pin it.
- [ ] 3.2 CUDA Provider: implement and pin it.

## 4. Measurement

- [x] 4.1 Measure a service on a GPU with 1, 2 and 4 clients before and after.
