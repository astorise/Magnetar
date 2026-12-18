## 1. Read, decide and inventory (no code)

- [x] 1.1 Read `ProviderExecutionApi` (`magnetar-provider-api/src/provider_api.rs`), `apply_layer_placement` and the Runtime's `production.rs`, and fix in the design the name and signature of the additive hand-off method, the quota type, and where it is called relative to the first pinned allocation.
- [x] 1.2 Decide design P3 (the Provider allocates, enforces and reports, or the manager allocates for it): read how the manager builds its pinned placements, and grep every Provider and the loaders for page-locking calls other than the three of the CUDA Provider (`alloc_pinned` in `expert_arena.rs` and `host_tier.rs`, `cuMemHostAlloc` in `host_signal.rs`).
- [ ] 1.3 Inventory the CUDA Provider's 22 tuning values and 6 diagnostics, and the Runtime's 13 names: type, unit, default, bounds, the code that reads each, and whether it sizes memory. Record the table in the design. Decide for each Runtime name whether it belongs to the policy. Done in part (design, Inventory): classes, the sizes and counts, and the findings; left: the bounds of each value, the table of the switches and modes, whether the KV pool and the prefill replay bytes are host or Device, and the Runtime decisions.
  - Raison: Reste ouvert: la table des 28 noms du Provider CUDA manque (sources CUDA absentes de ce checkout) ; les bornes de chaque valeur ne sont pas écrites. La table des noms Runtime est faite (`tuning-inventory.md`, section 1.3).
- [x] 1.4 Decide where the explicit configuration is declared (design open question 3) and record it.

## 2. Runtime side

- [x] 2.1 Compute the node bound from the container's `memory.max` and the host's `MemTotal` and a declared share, with the present 60 % as the value when nothing is declared (design P5).
  - Done: `node_pinned_host_bound` (`magnetar-runtime/src/tuning_policy.rs`), a pure function of an injected `HostMemoryFiles` (no file read in tests; `SystemHostMemoryFiles` is cfg'd out on wasm32). Container limit: cgroup v2 `memory.max` (`max` = unlimited), else cgroup v1; host: `MemTotal`; bound = declared percent (default 60, 1 to 100 only) of the smaller. No figure readable gives `None` (unbounded, as before). Tests: `node_bound_is_sixty_percent...`, `missing_files_give_no_bound...`, `a_share_outside_one_to_one_hundred_percent...`, `an_unreadable_memory_limit...`, `the_cgroup_v1_limit...`.
  - Not wired into production: `RuntimeConfig` still passes `memory.max_pinned_host_bytes` (0 = unbounded) to the quota, so no default changes. The wiring waits for a Provider that pins (CUDA, other repository).
- [x] 2.2 Split it into a share for each Device and validate at load: each share within the bound, the sum within the bound, a share large enough for a Device's signal words.
  - Done: `TuningPolicy::host_memory_quota` splits the bound equally and refuses a share above the bound (`ShareExceedsBound`), a sum above it (`SharesExceedBound`), and any share below `MIN_DEVICE_SHARE_BYTES` (`ShareBelowMinimum`, rule "one page", naming the Device and the Provider). The minimum is the one-page floor of design P2; the number of signal words a Device needs is a CUDA routed-server fact not signalled by the Provider API, so the floor is a constant, not a per-Device declaration.
- [x] 2.3 Hand the quota to the Provider before its first pinned allocation, through the method of 1.1, and keep the default method for a Provider that pins nothing.
  - Done: `apply_production_host_memory_quota` (called before the layer placement) is covered by `the_pinned_host_quota_reaches_the_provider_before_it_pins_and_a_bad_one_never_does` (`magnetar-runtime/src/first_native_runtime/tests.rs`): the bound reaches `apply_host_memory_quota`, a share for an unknown Device stops the load before the Provider sees a quota, and a Provider with no execution API is unaffected. Verified by that test and by mutation M8 (see the report).
- [x] 2.4 Count the Provider's reported pinned bytes in the Runtime's own accounting (per 1.2).
  - Done, Runtime side: `ProviderExecutionApi::reported_pinned_host_bytes` (additive, default 0) is the Provider's own ledger total; `MemoryManager::set_reported_pinned_bytes` replaces the figure (never adds it to its own totals, so a repeated report is not double-counted) and `pinned_bytes()` includes it in the pinned-limit check; `mirror_reported_pinned_bytes` copies it. Tests in `magnetar-graph/src/memory/tests.rs` and `tuning_policy/tests.rs`.
  - Not yet called in production: no Provider in this checkout pins memory, so nothing reports a non-zero figure. The CUDA Provider must call its ledger on each pinned allocation (other repository).
- [x] 2.5 Tests without a GPU: a quota whose shares exceed the bound is rejected before any allocation and names the exhausted class; a Provider that pins nothing is unaffected; one Device gets the same limit as today.
  - Done: the refusal names the class (`provider bound` for the quota, `device share` and the class string such as `host signal` for `HostMemoryLedger::reserve`, tested in `provider-api/src/host_memory/tests.rs`); a share below the floor and a sum above the bound are refused in `tuning_policy/tests.rs`; one Device gets the whole bound (`one_device_gets_the_whole_bound_as_before_the_policy`); a Provider with no execution API is unaffected (hand-off test above); a Provider that keeps the default `apply_host_memory_quota` is unaffected by the default `Ok(())`, which no test exercises separately.

## 3. Provider side (CUDA first)

- [ ] 3.1 Draw the arena's ring slots, the host tier and the host signal words from the Device's share. Reserve the signal words first; refuse the tier before the ring slots.
  - Raison: Reste ouvert: décision de dépôt, les trois allocations sont dans le Provider CUDA (autre dépôt, absent de ce checkout).
- [ ] 3.2 Refuse a request beyond the share with an explicit error naming the class, and let the tier shrink instead of failing the load where it can.
  - Raison: Reste ouvert: même raison que 3.1.
- [ ] 3.3 Print one line at load with the effective values and the quota received.
  - Raison: Reste ouvert: même raison que 3.1 (la ligne de chargement est dans le Provider).
- [ ] 3.4 Move the tuning values to the declared policy one group at a time (sizes first, then counts, then switches), each step with the same effective value before and after, and the environment variable kept as an override with its present name and meaning.
  - Raison: Reste ouvert: migration des valeurs, décision de F10 faite (`tuning-inventory.md`), aucune valeur migrée ici (règle du changement : pas de migration de code dans cette étape).
- [ ] 3.5 Tests without a GPU: the two-tier case of round 32 (two Devices asking 12 GiB each in a 24 GiB container) is cut to shares that sum within the bound; a value outside its bounds is rejected naming the value and its source; with nothing configured the effective values equal today's.
  - Raison: Reste ouvert: les tests de Provider CUDA ; le cas de round 32 au niveau quota est couvert par `two_devices_asking_for_the_round_32_tiers...`.

## 4. Evidence

- [ ] 4.1 `fmt`, `clippy -D warnings` and the tests of each touched crate pass; OpenSpec validates strictly.
  - Raison: Reste ouvert: fmt, clippy et tests des crates touchés passent ; OpenSpec n'est pas validé ici (outil non lancé dans ce tour).
- [ ] 4.2 One two-GPU run of the protocol on the implementation branch, with the defaults, run once and compared with a run of the same protocol on `main`: decode, first token, the arena and tier lines and the new line must match within the noise of a single run. It checks that nothing moved and is not a performance claim. A GPU job, one at a time on the node, after 3.x is done.
  - Raison: Reste ouvert: exige une exécution GPU sur le runner.
- [ ] 4.3 Record the result and its limits (one run, one pod) in the design, and list the variables that moved to the policy.
  - Raison: Reste ouvert: dépend de 4.2.
