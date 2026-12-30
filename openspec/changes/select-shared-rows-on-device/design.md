## Context

`step_decode_together` runs one row for each session. Since `decode-sessions-in-one-pass` the pass is replayed from its third time on. The replay ended by downloading the logits of all rows, 2.4 MB for four sessions of `Qwen2.5-0.5B-Instruct`.

`StepSelector::for_device` says whether a session's token can be selected without its logits. It cannot under a constraint, or for a draw that no top-k or top-p bounds.

## Decisions

### D1. All rows or none

If one session of the pass needs its logits, the host reads those of every row, and no row is asked for. Asking for the others would add a wait on the Device to a download that happens anyway.

### D2. Rows are asked in order, up to the first that is not settled

A Provider may not settle a row: its candidates can leave a doubt. The rows before it keep their selection, and the others are selected from the logits. The rows after it are not asked for: the download is due already.

### D3. The plan is prepared where it is used

The plan of a pass was prepared before the choice between running and replaying. Only a run and a capture read it. What it also checked is still checked for a replay:

- a revocation: the session's step refuses it or not under the policy, and every recording made before it is dropped;
- the model: `run_recorded_pass` asks whether the instance is ready, at every pass. The shared step asked already; a verification pass relied on the plan.

A replay did not follow the plan before either: it launched what was recorded.

## Measurement

`Qwen2.5-0.5B-Instruct` through Magnetar-server on one RTX 3060, for 40 s with each number of clients, with the load of `serve-prompts-with-shared-graphs`. Before: [run 52825732384](https://github.com/astorise/Magnetar/actions/runs/52825732384). After: [run 52832622802](https://github.com/astorise/Magnetar/actions/runs/52832622802).

| Clients | Tokens per second | Answers |
| --- | --- | --- |
| 1 | 205.3, then 205.0 | 83, then 83 |
| 2 | 235.7, then 282.2 (+20 %) | 102, then 119 |
| 4 | 312.6, then 370.8 (+19 %) | 130, then 155 |

There is one run of each. One client shares no pass, so its rate should not move, and it does not.

With four clients, the host part of the shared step takes 0.33 ms a pass at the median, where it took 1.42 ms, and a session's selection 0.002 ms, where it took 0.230 ms.

The second run was made just before the readiness of the model was asked at every pass (D3). That is one lookup in a map.

What costs the most after this is the passes that are not replayed: 7.6 s of 41.2 s with four clients.

## Risks

- A session that needs its logits slows the others of its pass down to the rate they had before.
