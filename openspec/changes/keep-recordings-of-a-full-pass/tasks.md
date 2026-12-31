## 1. Runtime

- [x] 1.1 Keep as many store sets for each capacity as a pass takes sessions. Test: the sets kept, and those dropped first.
- [x] 1.2 Give each recorded prompt its own inputs, released with its store set. Test: 16 sessions, served four times over, are captured in the first two rounds only, and nothing named after a set stays admitted once it is released.

## 2. Measurement

- [ ] 2.1 Measure a service on a GPU with 1 to 8 clients before and after: throughput, and the time lost to passes that were not replayed.
