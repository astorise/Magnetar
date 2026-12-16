## 1. Read, decide and inventory (no code)

- [x] 1.1 Read `ProviderExecutionApi` (`magnetar-provider-api/src/provider_api.rs`), `apply_layer_placement` and the Runtime's `production.rs`, and fix in the design the name and signature of the additive hand-off method, the quota type, and where it is called relative to the first pinned allocation.
- [x] 1.2 Decide design P3 (the Provider allocates, enforces and reports, or the manager allocates for it): read how the manager builds its pinned placements, and grep every Provider and the loaders for page-locking calls other than the three of the CUDA Provider (`alloc_pinned` in `expert_arena.rs` and `host_tier.rs`, `cuMemHostAlloc` in `host_signal.rs`).
- [ ] 1.3 Inventory the CUDA Provider's 22 tuning values and 6 diagnostics, and the Runtime's 13 names: type, unit, default, bounds, the code that reads each, and whether it sizes memory. Record the table in the design. Decide for each Runtime name whether it belongs to the policy. Done in part (design, Inventory): classes, the sizes and counts, and the findings; left: the bounds of each value, the table of the switches and modes, whether the KV pool and the prefill replay bytes are host or Device, and the Runtime decisions.
  - Raison: Reste ouvert: la table des 28 noms du Provider CUDA manque (sources CUDA absentes de ce checkout) ; les bornes de chaque valeur ne sont pas écrites. La table des noms Runtime est faite (`tuning-inventory.md`, section 1.3).
- [x] 1.4 Decide where the explicit configuration is declared (design open question 3) and record it.

## 2. Runtime side

- [ ] 2.1 Compute the node bound from the container's `memory.max` and the host's `MemTotal` and a declared share, with the present 60 % as the value when nothing is declared (design P5).
  - Raison: Reste ouvert: le calcul de la borne du nœud depuis `memory.max` du conteneur et `MemTotal` n'est pas écrit ; la borne vient aujourd'hui de `memory.max_pinned_host_bytes`, 0 = illimité.
- [ ] 2.2 Split it into a share for each Device and validate at load: each share within the bound, the sum within the bound, a share large enough for a Device's signal words.
  - Raison: Reste ouvert: la répartition et la validation (part ≤ borne, somme ≤ borne) sont faites (`TuningPolicy::host_memory_quota`) ; la condition sur la taille des mots de signal dépend du serveur routé CUDA.
- [ ] 2.3 Hand the quota to the Provider before its first pinned allocation, through the method of 1.1, and keep the default method for a Provider that pins nothing.
  - Raison: Reste ouvert: le point d'appel `apply_production_host_memory_quota` est écrit, mais aucun test ne le parcourt (chemin production, feature `wasmtime-component-engine`) ; vérifié par compilation seulement.
- [ ] 2.4 Count the Provider's reported pinned bytes in the Runtime's own accounting (per 1.2).
  - Raison: Reste ouvert: le compte des octets épinglés par le Provider dans la comptabilité du Runtime exige un Provider qui épingle (CUDA, autre dépôt).
- [ ] 2.5 Tests without a GPU: a quota whose shares exceed the bound is rejected before any allocation and names the exhausted class; a Provider that pins nothing is unaffected; one Device gets the same limit as today.
  - Raison: Reste ouvert en partie: le refus à la borne et à la part, la somme, et l'absence de quota sont testés ; manquent le nom de la classe épuisée côté Provider (le `HostMemoryLedger` le nomme, sans Provider qui l'utilise) et le cas d'un seul Device.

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
