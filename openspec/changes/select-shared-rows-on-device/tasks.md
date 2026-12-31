## 1. Runtime

- [x] 1.1 Select each session's token on the Device in a replayed pass. Tests: greedy and drawn sessions together against the generation loop, and the rows read by the host.
- [x] 1.2 Select from the logits the rows that the Provider does not settle. Tests: a Provider that settles none, the first, or all of the rows.
- [x] 1.3 Leave a pass on the host when one of its sessions needs its logits, or when selection on the Device is off.
- [x] 1.4 Prepare no plan for a replayed pass, and ask at every pass whether the model is ready. Tests: a shared pass and a verification pass, both recorded, on a model that is gone.

## 2. Measurement

- [x] 2.1 Measure a service on a GPU with 1, 2 and 4 clients before and after. The table is in `design.md`: +20 % and +19 % tokens per second with 2 and 4 clients.
