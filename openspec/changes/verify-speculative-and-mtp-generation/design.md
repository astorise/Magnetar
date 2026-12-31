## Context

Today a decode step runs the Component's decode graph for one token (`build-decode-graph(cached-token-count)`), then commits its KV rows. With in-place KV history (`append-kv-history-in-place`), a step writes its rows beyond the committed count, and commit only advances that count. A captured decode step replays with the position as an advancing attribute (`capture-and-replay-cuda-graphs`).

The CUDA decode Kernels already take several rows per weight read: `q8_matmul_rows_kernel`, `q4k_matmul_rows_kernel` and their gated forms serve up to `Q8_MATMUL_ROWS` = 8 rows per block and stay on the packed path up to 64 rows. Verifying `k` drafts therefore reads the weights once, like a single decode step, as long as `k + 1 <= 8`.

Components already build graphs for several new tokens over a history: `components/qwen` builds every graph through `build_graph(phase, sequence_length, position_offset, kv_append)`; the WIT world only exports the one-token decode case.

## Goals / Non-Goals

**Goals:** exact (greedy-identical, distribution-preserving) speculative decoding; three draft sources in order (n-gram, draft model, MTP); measured gains on real checkpoints; a disable control; no new authority.

**Non-Goals:** see proposal (no prefill speculation, no tree drafts, no sampling change, no Component-owned acceptance).

## Decisions

### 1. One verification step, any draft source

```
committed: t0 .. tn          drafts d1..dk (from a draft source)
verify graph: tokens [tn, d1, ..., dk] at positions n .. n+k   (extend graph, k+1 rows)
target selections:  s1 .. s(k+1)   (s_i = target's choice after position n+i-1)
accept d1..dj while d_i == s_i; generated = d1..dj, s(j+1)
commit KV rows n .. n+j (the pending token tn and d1..dj: j + 1 rows)
s(j+1) is the new pending token; its row is written and committed by the next step
```

The extend graph writes KV for all `k + 1` positions in place; committing `j + 1` advances the committed count past the pending token and the accepted drafts only, so rows of rejected drafts are overwritten by the next step, never read (attention reads committed plus current rows). The correction `s(j+1)` has no KV row yet: it was never fed through the model, so it cannot be committed in the step that selects it. No copy or rollback is needed.

Commit rule (decided): the pending-token rule above is kept. The alternative, committing the correction in the step that produces it, is not realizable without an extra one-row pass per step, and it would commit a row the model has not computed, which breaks greedy identity. Measured on the toy target in `speculative_generation/tests.rs` (64 generated tokens, prompt of 6, `k` from 1 to 7): verify passes per generated token range from 0.266 to 0.531 depending on acceptance and draft length; the commit rule does not change the pass count, since each step is one pass whatever the committed bookkeeping.

Acceptance compares token ids, whatever the selection (decided 2026-12-30). The Runtime selects from the rows of a verification pass in order, with the request's own selector and random stream, and stops at the first token that differs from its draft. It never draws from a later row.

- **Why it is exact.** Row `i` holds the target's logits after the committed tokens and the first `i` drafts. It is only read when those drafts were the selected tokens, so each token is drawn from the logits, the history and the stream position of target-only decoding. The tokens are the same for the same seed, which is more than the same distribution.
- **How it relates to rejection sampling.** A draft that does not depend on the stream has `p_draft = 1` on its token. The standard rule accepts it with probability `p_target(d_i)`, and otherwise samples from the target without `d_i`. Drawing once from the target and comparing does both.
- **What it does not need.** Neither a distribution per row on the Device nor `keep-sampling-on-device`: the rows are already on the host, where the request's selector reads them. This replaces the earlier rule, which kept sampled requests target-only until the Device gave those distributions.
- **What stays apart.** A draft model that samples its own drafts has `p_draft < 1`. `accept_stochastic` (accept with `min(1, p_target / p_draft)`, otherwise sample from the normalized `max(0, p_target - p_draft)`) is kept for that source and has no caller yet. Its tokens would follow the target's distribution without being those of target-only decoding.
- **Limit.** The proof takes a row of a pass to equal the logits of the decode step it replaces. Where a Provider computes them by two kernels that round differently, a draw that falls between the two results gives another token, as a near-tie does under greedy selection.

### 2. Graph contract: `build-extend-graph`

`model-component-graph@1.21.0` adds:

```wit
/// A graph for `sequence-length` new tokens appended to
/// `cached-token-count` committed ones: positions start at
/// `cached-token-count`, KV is appended in place, attention is causal
/// over the committed history and the new tokens.
export build-extend-graph: func(cached-token-count: u64, sequence-length: u64) -> string;
```

`build-decode-graph(c)` equals `build-extend-graph(c, 1)` for Components that export both. The Runtime checks the root export in the executable contract inspected by the Component Engine at registration/load, not in manifest imports or declarations; absent, speculation is reported Unsupported for that instance and ordinary generation continues target-only with a diagnostic. `components/qwen` and `components/llama` export it from their existing `build_graph`. Operator requirement: `attention` with `T` queries over `cached + T` keys, causal aligned to the last key; Reference CPU, `providers/cpu` and `providers/cuda` are checked (and extended if needed) against the reference before stage 1 lands.

The Runtime invokes the export as `build-extend-graph(cached-token-count, sequence-length)` and requires a Decode graph with `T` token rows, `T` logits rows and in-place KV appends of `T` rows. Graphs and prepared plans are keyed by `sequence-length`, like ordinary in-place decode graphs: the absolute position is an execution input, supplied as the advancing RoPE/position-range override, while causal attention derives query alignment from the KV and query shapes. On each length-cache miss the Runtime also builds an adjacent position and refuses verification unless operator nodes and tensor/KV edges are identical (graph identity excepted), so a position-baked Component cannot silently reuse the wrong graph. That qualification is recorded once per length and Component, over one adjacent pair (`cached-token-count - 1`, or `1` when the count is 0); a cache hit at a later position is never re-qualified. The limit stays documented rather than checked on hits: re-qualifying would build two extend graphs per pass, which the length cache exists to avoid, or would need a position-keyed record that this design rejects. A Component whose graph changes with position beyond that pair is therefore not caught at later positions. Every pass checks that the committed physical KV rows equal its requested start before writing. An absent export, invocation trap or malformed graph fails closed rather than silently substituting a history-prefill graph.

A verification pass writes the K/V rows of all its `length` rows in place, but commits only the accepted ones (`commit_verified_rows` appends the accepted count). The rows past the committed count are not observable through the shared prefix cache or by any later step, by construction, not by a test of the leak itself: a registered prefix is a separate committed session, and a source must be `Committed` over exactly its boundary (`session_steps/prefix.rs`, the gate before `copy_prefix_store`) and is copied for `boundary` rows only, so a session in `VerifyPending` is a miss; the pending state is stored only after the pass validates, and a failed pass returns the session to `Committed`; export and restore read only `current_token_length` rows and require `Committed`; and the next verify pass requires every layer's rows to equal its start row, while decode requires the current token length to equal the position. What is not proved by the Runtime's code is the causal mask inside one pass (a row must not attend to the stale rows after it): it is the Component's, shown by execution, since the full-sequence extend comparison matches the Reference CPU within `1e-2` on every logit row on Reference CPU, `providers/cpu` and CUDA, and `verify_pass_commits_as_a_whole_and_refuses_out_of_order_calls` continues after accepting 0 of 2 drafts and matches uncached tokens. Two tests are still missing and are the first to add if this path changes: a prefix registration or bind attempted while the source is `VerifyPending` must be a safe miss, and an export and import after a partial commit must equal a fresh decode.

### 3. Draft sources

- **n-gram (stage 1)**: find the longest suffix (from 3 to `n` tokens, default 3; `n` tokens exactly when `n` is below 3) of the request's tokens that also occurs earlier in the prompt or output; propose the `k` tokens that followed its most recent earlier occurrence. Host-side, O(length) per step with a rolling index; no model. A source that may match 3 tokens or more does not try one or two: the token that followed them before is too often not the next one, and a verification pass costs more than a decode step. A caller that sets `n` to 1 or 2 asks for that, and gets it.
- **Draft model (stage 2)**: a second Model Instance, loaded and trust-verified like any other, with the same tokenizer (checked by tokenizer identity). It decodes `k` tokens with its own KV, then, after verification, its KV is advanced or trimmed to the accepted prefix (same in-place rule) and fed the target's correction. It may live on another Device; resolution and affinity apply as for any instance.
- **MTP (stage 3)**: a Component declares heads (count, output edges); the decode graph also emits their logits; the Runtime takes their argmax (greedy) as the next step's drafts. Needs a Component for a model family that ships MTP heads, which is part of the DeepSeek/Qwen3-Next Component work.

### 4. Capture and scheduling

A verify step with a fixed `k` has fixed shapes, so it is captured and replayed like a decode step (position and key count advancing). The draft length is adapted only among a few captured lengths (for example 1, 2, 4), each captured once. If acceptance makes speculation slower than target-only decode (measured per request over a window), the request falls back to target-only steps.

The recorded passes are those that several sessions share (`decode-sessions-in-one-pass`), here with the rows of one session: the first pass of a length runs per node, the second is captured and the next ones are replayed. The lengths are 1, 2, 4 and 7 drafts (the hard cap). A pass with another number of drafts runs as the next length up: it repeats its last token in the rows it has no draft for, their logits are dropped, and the rows they write are past the committed ones, where the next step writes. When the stores have no room for these rows, the pass runs its own rows and is not recorded. A graph with recurrent state is never recorded, since its state is another tensor after each step. A recording is over one store set and goes with it, or with the request when the stores are its own. A recording that the Provider does not replay even once is not made again: capturing each pass would cost more than running it per node.

A step without drafts selects its token as the generation loop does, on the Device when the request allows it. The tokens of a pass are selected on the host, from the rows it returns.

A step that has no draft is the request's ordinary decode step, with its recording or its program, and not a verification pass of one row. A request whose text repeats nothing then costs what it costs without speculation. Such a step can follow a verification pass, so a request's step is captured once one ran per node, and no longer from its second token on.

### 5. Controls and reporting

`GenerationParameters` gains an optional speculation setting (source, maximum `k`); a Model Instance setting gives the default; an environment variable mirrors the disable control for CI. Usage reports drafted and accepted counts; campaigns report acceptance rate per prompt class, TPOT, and tokens per verification step.

## Risks / Trade-offs

- [Gains depend on acceptance: about 80 % on code, about 58 % on prose in the public measurement] -> report per prompt class; adaptive length and automatic fallback bound the loss.
- [Verification costs more than one decode when `k + 1` exceeds the Kernels' row tile, or for attention over long histories] -> cap `k` at 7 by default; measure verify-step time against decode-step time on each profile.
- [Numerical differences between the one-row and multi-row Kernel paths could change greedy ties] -> the greedy-identity tests compare against target-only runs on the same Provider; a mismatch blocks the profile.
- [A draft model costs memory and its own decode time] -> stage 2 is opt-in and qualified on pairs where the draft is at least 10x smaller.

## Migration Plan

Stage 1 (extend graph, verification, n-gram) lands behind the disabled-by-default control; stages 2 and 3 follow independently. Rollback is disabling speculation; no persisted state changes.

## Open Questions

- Default `k` and n-gram length per profile, from the first campaign.
- Whether the draft model shares the target's Provider stream (simplest) or runs concurrently on another Device.
- The exact MTP head declaration, once a Component for an MTP model family exists.

## Engine design: prefix reuse, variable commit, multi-row verify (Reference CPU slice)

This section records the runtime decisions for the first engine slice (`first_native_runtime`, `speculative_generation`). Graph export (`build-extend-graph`) is out of scope: the verify pass uses the Component's existing history-prefill graph at each draft length, so no WIT change is made.

**(A) Prefill from a validated prefix boundary: copy-on-bind.** A prefix's committed KV rows are in-place stores (`append-kv-history-in-place`). Sharing them would let the new session's appends write rows the prefix session still owns, so the new session copies the prefix's first `boundary` rows, per layer and role, into stores it admits itself (host read of the committed store, then `write_tensor_value_admitted`). Cost: one copy of the prefix rows; the prefix compute is still saved. Scope: f32 stores only. A bf16, TurboQuant or block-quantized store cannot be row-copied by this path, so those requests get a safe `Miss`, not a partial copy. After the copy, the suffix runs as ordinary span prefill from `start = boundary`, which reads the copied rows as history.

**(B) Variable commit of accepted rows.** A verify step over `[pending, d1..dk]` writes `k+1` rows in place at `start = committed rows`, without adopting them. Commit takes the pending token's row and the `j` accepted drafts (`j+1` rows): the engine sets each layer's valid rows to `start + j + 1`, promotes through `KvUpdateTransaction` and advances the cache count by `j+1` (`append_decode_kv_cache`). The correction `s(j+1)` becomes the new pending token and has no row yet, as in a decode step. Admission is checked once for the worst case (`kv_cache_can_append(k+1)`) before the pass.

Rejected rows need no rollback. Attention is causal over absolute positions, and the cache count and the layer row count bound what is committed, so rejected rows are never adopted and the next pass overwrites them. `KvCacheManager::truncate` is a page-based operation (copy of partial tails, read fences) that the in-place path does not use, so this slice does not call it. Discard of an uncommitted verify state never releases the committed in-place stores (the existing rule for `rows.is_some()` with a committed cache).

**(C) Host-side multi-row verify (Reference CPU).** The verify pass runs the history-prefill graph at length `k+1`, built without the last-row logits gather (`prepare` adds the gather, so verify uses a separate prepare path), and materializes the whole `logits` tensor on the host; each row's greedy choice is the row's argmax. Prepared plans are keyed by pass length, never reused across lengths (stale-plan rule). The in-place capacity check uses the store's physical rows, and the precision check requires f32 stores.

**Limite recurrente.** Pour un modèle à état récurrent (`graphs.recurrent`), deux cas étaient refusés; ils sont traités ainsi.

- *Prefix reuse (A), levé.* L'état récurrent du préfixe est copié (`fork_recurrent_state`) dans l'état en attente de la nouvelle session, sous des ressources propres, avec retour arrière atomique. Il n'est valide qu'à la frontière exacte où il a été capturé: le préfixe doit être engagé sur exactement `boundary` lignes (vérifié comme avant), et `recurrent_frontier_miss` exige un état engagé pour chaque liaison récurrente, au même format, sinon `Miss`. Les tranches doivent diviser le suffixe: une dernière tranche complétée par du remplissage ferait avancer l'état au-delà du prompt, donc `Miss` dans ce cas.
- *Commit vérifié partiel (B), levé par rejeu.* Les graphes ne publient que l'état récurrent final de la passe, pas l'état de chaque ligne. Capturer les états intermédiaires exigerait un changement de graphe (une sortie par ligne), exclu ici. Le commit partiel rejoue donc la passe sur `[jeton en attente, brouillons acceptés]` depuis l'état engagé: le KV et l'état en attente de la passe sont abandonnés (`discard_pending_kv_state`), la passe plus courte devient l'état en attente, puis le commit adopte `accepted + 1` lignes. Coût: une passe supplémentaire par acceptation partielle sur ces modèles. Si le rejeu échoue, la session revient à `Committed` aux lignes engagées, dont l'état est celui d'avant la passe. `refuse_partial_recurrent_commit` reste le garde du moteur pour un appelant direct de `commit_verified_rows`.
- *Non couvert.* Le cas où le préfixe n'a aucun état capturé (`recurrent_frontier_miss` renvoie `Miss`) n'est pas atteignable par l'API pas à pas: tout préfixe engagé sur sa frontière en a un. Ce garde n'est donc pas exercé par les tests. Un appel direct à `step_prefill_span` avec une dernière tranche courte sur un graphe récurrent avance aussi l'état sur le remplissage; ce chemin n'est pas modifié ici et n'est pas couvert par un test.

Tests: `integration-tests/production-loading/src/tests_recurrent_step_session.rs` exécute ces chemins sur le petit checkpoint Qwen3.5 hybride (`fixtures/qwen3_5/hybrid`, Reference CPU) et compare logits et jetons à une session de préfill complet. Le fork et le rejeu ont été mutés (fork sauté, rejeu sauté, état en attente conservé): chaque mutation fait échouer au moins un test.

**Trait change.** `VerifyTarget` gains `prefill` (commits the prompt's rows, returns the first pending token) and `commit_verified(accepted, next)`; `verify` stays non-committing. The speculative session commits through `commit_verified` after acceptance, so a failed verification changes no state. The two methods that select were named `prefill_greedy` and `verify_greedy` until sampled requests could speculate.

**Tests.** Uncached equality for (A) on the real Qwen Component (Reference CPU); speculative greedy identity against the non-speculative generation for `k` in {1, 2, 4}; all-rejected and all-accepted steps with a scripted draft source; bf16 and non-f32 prefix requests give a safe miss.

## Engine design: executable extend graphs (contract 1.21)

For a Component that exports `build-extend-graph`, the production verify path now uses that export instead of the history-prefill recipe described in the historical slice above. `step_verify` builds a Decode graph over `[pending, d1..dk]` on a length-cache miss, prepares a multi-row Decode plan, and executes it at the session's committed physical KV boundary with that boundary as the absolute-position override. `step_commit_verified` keeps the existing accepted-rows-only rule: the pending row and accepted drafts are adopted, rejected rows are overwritten, and the correction becomes the next pending token.

A dedicated `CachedExtendGraph` holds one graph, its execution memo and one multi-row Decode plan per row count. Equal-length passes at advancing positions share the graph and plan; every plan reuse revalidates its bindings and live guards, so no per-session position-keyed plan map is needed. Fusion and validated graph passes use the same gated single-graph path as ordinary graphs; no prefill logits-row gather is inserted because every row selects a target choice.

For an older Component, direct verification returns structured `Unsupported`. A production request that asked for speculation continues through ordinary target-only steps and reports `GenerationDiagnosticKind::SpeculationUnsupported`; its draft proposer is not called. Export presence never hides an invocation or execution failure: those remain errors, not a fallback to another graph recipe. Every pass also requires the execution-reported KV layer set to equal the committed set and every layer's count to equal `start + length`; a divergent, copy-based or omitted layer is an error and is never overwritten with the expected value.

Task 1.2's Reference CPU, `providers/cpu` and CUDA operator qualification is complete, but stage-1 Provider admission remains deliberately partial. There is no hardcoded Provider allowlist and no per-Provider qualification flag yet: a Provider that cannot execute the qualified multi-row in-place path fails the request closed rather than falling back after a pass may have written pending rows. Draft length is not yet clamped to the remaining context positions, and adjacent-position qualification refuses the boundary case `cached == 0 && length == max_positions` because no distinct valid adjacent graph exists. These limits fail closed and remain visible here rather than being hidden by a target-only fallback.
