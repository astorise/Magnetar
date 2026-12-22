## 1. The builder tool

- [ ] 1.1 `tools/build_expert_ranking.py`: read one or more `MAGNETAR_CUDA_EXPERT_TRACE` traces (the format `tools/expert_policy_replay.py` parses) and a prompts manifest (questions, template, lengths, checkpoint identity: Component digest and model revision); count lookups per `(layer, expert)` pair under the declared decode/prompt weighting (design D1); emit an STRP v1 file (the format `--profile` reads) and a provenance sidecar carrying the manifest identity and the trace digests.
- [ ] 1.2 Tests: a synthetic trace with known counts ranks exactly as counted; the weighting of design D1 changes the order as declared; a pair outside the declared shape is refused; the emitted STRP round-trips through `tools/expert_policy_replay.py --profile`; the sidecar's digests match the inputs.
- [ ] 1.3 Record the default weighting of design D1, chosen from the replay on the recorded trace (run 48495499785's `expert-trace.txt`), in the design.

## 2. The prompts manifest and representativeness

- [ ] 2.1 Define the prompts manifest format: the questions, their template, their lengths, the checkpoint identity, and how a prompt set is declared representative of a distribution (design D2).
- [ ] 2.2 Build the first manifest from a prompt set larger than the recorded trace's two questions, and record why that set is declared representative.

## 3. The Component serves the built ranking

- [ ] 3.1 Bundle the built STRP in `Magnetar-component-Qwen` beside Strata's files, selected by the shape `model-config` declares, with the provenance sidecar; the Component's tests parse it, check it against its own rank table and pin its SHA-256, as they do for Strata's files.
- [ ] 3.2 Repin the Component in `repositories.lock` once 3.1 holds; the `source` string the export serves declares the builder, the manifest identity and the trace digests (the spec delta of this change).
- [ ] 3.3 No WIT change: confirm the export of contract 1.20.0 serves the built ranking unchanged, and record the confirmation.

## 4. The measurement

- [ ] 4.1 Replay plain LRU against LRU seeded with the built ranking (`lru-profile`) on prompts held out from the builder's manifest, at the recorded arena size and larger, with `tools/expert_policy_replay.py`.
- [ ] 4.2 One GPU run comparing the first appearance of each question with and without the seeding at the same capacity, as task 4.2 of `serve-expert-popularity-from-components` did; record the readout, the run and the limits in this design.
- [ ] 4.3 Apply the decision rule of design D4: a built ranking replaces nothing until both arms measure at least as well as the Strata ranking beside it.

## 5. Documentation

- [ ] 5.1 `docs/architecture/` (or the Component repository's docs): how a ranking is built, what its provenance declares, and what representativeness means and does not mean.
