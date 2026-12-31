## Decisions

### D1. The pass begins between the choice of the tokens and their commit

A shared pass now also selects its sessions' tokens. Then, before anything else, the next pass is given to the Device when:

- the pass was a replay, so its recording serves those stores;
- no session just ended with its token;
- the step had no prompt to read and held every open session, so the next step is likely to decode the same ones.

The Runtime writes the tokens and the positions, one further than the last, and asks for the replay. Then it commits, reports and plans as before. When the next step asks for its pass, the Runtime compares recording, stores, tokens and positions with what it launched. If they are the same, it reads the results, which waits for the Device. If not, it waits for the Device, then runs the pass that was asked for.

The commit still checks each session as before. What a session cannot commit ends that session, and the pass begun for it is waited for and not read.

### D2. Nothing touches the Device before the pass has ended

What runs early reads the stores of all its sessions and writes one row in each, at a position that no committed history holds. A row that is not used is written again by the pass that comes in its place.

Before the pass has ended, nothing is released and nothing else runs on the model:

- a prompt that arrived meanwhile begins after the decode step, not before it;
- a session that ends, is cancelled or goes back to waiting, waits for the pass before its stores go;
- so do the end of the serving and a pass that differs from the one begun.

Dropping the pass is what waits, so no way out skips it.

### D3. The Provider says whether it is worth it

A Provider whose replay returns once it has run, like the Reference CPU, gains nothing: the pass would only take place earlier. `replays_in_background` says that the replay returns first, and that reading a tensor it writes, or selecting a token from one, waits for it. The default is `false`.

A replay that the Provider refuses early, for lack of room in a store for example, is asked for again in its turn, where the refusal is dealt with. A refused replay has run nothing.

### D4. A session alone decodes in passes of one row

A session alone used the recording of a lone decode step, which is made for its own stores and has no early replay. Where passes begin early, it now takes the shared pass with one row. One recording then serves every session that comes alone. A session that guesses its next tokens keeps its own passes.

## Alternatives

- **A thread for the host's part.** The model, its registry and its evidence are behind one owner. The work would need a second state for each of them, to save what D1 saves without one.
- **Plan the next step while the pass runs, with the serving loop's depth of two.** The loop then plans a step whose tokens it does not know. It still has to wait for them to prepare the pass, and it reports a step later.
- **Begin the pass with the tokens left on the Device.** The selection would feed the next pass without the host. It needs the stop rules on the Device, or a pass thrown away at each end. It could come after this change.

## Measurement

[Run 52911972176](https://github.com/astorise/Magnetar/actions/runs/52911972176), one RTX 3060, `Qwen2.5-0.5B-Instruct` in f32, one binary of the server with `MAGNETAR_LAUNCH_AHEAD` at 0 and at 1, each client asking one question after the other for 25 s. Each ran twice, in the order 0, 1, 1, 0. Tokens per second:

| Clients | In their turn | Begun early | Change |
|---|---|---|---|
| 1 | 211.1, 211.2 | 226.8, 226.7 | +7.4 % |
| 2 | 335.0, 334.6 | 372.8, 372.1 | +11.2 % |
| 4 | 543.2, 541.9 | 595.7, 595.2 | +9.8 % |
| 8 | 602.9, 603.9 | 653.1, 655.9 | +8.5 % |

With one client, 5,680 of the 5,761 passes were begun early. With 8, 1,865 of 2,299: a prompt, an end or a pass that is not recorded comes before the others.

The 24 greedy answers are the same in both, both times. The CUDA Provider's tests of its by-row operators passed on the same GPU, with a selection right after each replay.

## Risks

- A pass is wasted when a session is cancelled or a caller stops, at most one each time. When a prompt arrives, the pass is used.
- Between a pass begun and the next step, the Device is busy for a caller that uses the same GPU for something else.
