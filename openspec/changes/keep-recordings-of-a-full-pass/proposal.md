## Why

A recording is worth its capture only if it is replayed. Eight clients on an RTX 3060, `Qwen2.5-0.5B-Instruct`, each asking one question after the other, lose 5.9 to 6.6 % of the time to passes that run node by node or are captured, against 3.1 % for one client ([run 52904624154](https://github.com/astorise/Magnetar/actions/runs/52904624154)). In 31.4 s, passes of 7 or 8 sessions were captured 64 times, and prompts of 64 rows replayed 6 times out of 72.

Two causes, both in the Runtime:

- The pool keeps four store sets for each capacity. A session that ends beside seven others takes its stores along, with its prompt's recordings and those of the passes captured over them.
- The recorded prompts of one length read the same two inputs, whatever their stores. The capture of one writes them anew, which replaces their buffers, so the recordings over the other sets no longer replay.

## What Changes

- The pool keeps as many sets for each capacity as a pass takes sessions: 16. Its budget in bytes does not change.
- Each recorded prompt reads inputs of its own.

## Capabilities

### Modified Capabilities

- `bucketed-prefill-replay`: how many sets the pool keeps, and what a recording shares with those of other sets.

## Impact

`magnetar-runtime` only. No public API changes.

## Non-goals

- One recording of a prompt for all stores, as `replay-passes-over-any-stores` has for shared passes. It needs Providers that replay a prompt over other stores.
- Recording the parts of a prompt that is read in chunks. They run node by node, as before.
