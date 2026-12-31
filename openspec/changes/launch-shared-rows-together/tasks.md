## 1. CUDA Provider (its own repository)

- [ ] 1.1 Launch the rotation of all rows once. Test on a GPU: each row against its own rotation, more rows than a launch takes, and a rotation that leaves columns as they are.
- [ ] 1.2 Launch the cache writes, the split and the merge of all rows once each. Test on a GPU: each row and each store, bit for bit, against the session's own write and attention, for every decode Kernel over f32 stores.
- [ ] 1.3 Replay a captured pass over other stores and at other positions. Tests on a GPU: those of `replay-passes-over-any-stores`.
- [ ] 1.4 Pin it.

## 2. Measurement

- [ ] 2.1 Time these operators in a captured pass of 1 to 16 sessions, launched together and each alone.
- [ ] 2.2 Measure a service with 1 to 8 clients before and after.
