# Kernel Artifact Sources: envelopes, kinds, compiled graphs and substitution

Status: **contract and fixture level.** The types, parsing and matching are
implemented in `magnetar-kernel` (`accelerator_package`, `compiled_graph`) and
are off by default. No Provider prepares a compiled graph yet, no plan is
dispatched to one, and no cell of the support matrix is hardware-qualified by
this document. Its source change is
`openspec/changes/prepare-compiled-graph-artifacts`.

## 1. Two units of replacement

A Kernel Exchange Bundle (manifest v1) describes one artifact. An **Accelerator
Package envelope** (`magnetar:accelerator-package@1`) groups the variants of one
semantic Operator across Providers and kinds. Manifest v1 does not change: an
envelope only refers to bundles or blobs by digest.

```json
{
  "schema": "magnetar:accelerator-package@1",
  "name": "optimized-attention",
  "version": "1.0.0",
  "semantic_binding": { "operator": "magnetar:operator/attention", "version": 1 },
  "variants": [
    { "id": "cpu-avx512", "kind": "operator-kernel", "provider": "cpu-native",
      "format": "magnetar:cpu-elf@1", "requirements": { "features": ["avx512f"] },
      "bundle": "sha256:<manifest-digest>" },
    { "id": "npu-graph", "kind": "compiled-graph", "provider": "intel-npu",
      "format": "openvino:compiled-model", "blob": "sha256:<blob-digest>",
      "binding": { "...": "see section 4" } }
  ]
}
```

Parsing follows manifest v1's order: byte-size limit, then the duplicate-key
and nesting scan, then the JSON value, then the fields. A duplicate key, an
unknown field or an unknown kind is refused before any reference is resolved.
The digest is taken over the canonical bytes (sorted keys, compact form), so
key order and whitespace do not change it.

## 2. Kinds are not interchangeable

| Kind | Reference | Eligible for |
| --- | --- | --- |
| `operator-kernel` | `bundle` (manifest digest) | kernel selection, for one Operator |
| `fused-kernel` | `bundle` (manifest digest) | kernel selection, for a fused Operator list |
| `compiled-graph` | `blob` plus `binding` | segment or instance substitution only |

- A `compiled-graph` variant is never registered as an operator candidate:
  resolution refuses it with `NotAnOperatorKernel`.
- An operator variant is never substituted for a graph segment.
- A reference that does not match its kind (a `bundle` on a compiled graph, a
  `blob` or `binding` on an operator) is refused.

## 3. The envelope grants nothing

Each operator variant resolves to its bundle by manifest digest. The bundle must
already have passed the lot 0 to 2 pipeline. The variant then takes **that
bundle's own trust decision**, unchanged, under the production policy: trusted
only when the bundle's own signature verifies. Consequences:

- A verified envelope signature over an unsigned bundle yields an untrusted
  variant.
- Other variants of the same envelope are evaluated independently.
- A variant whose bundle is absent is refused (`BundleNotResolved`), never
  guessed.
- A variant whose bundle does not declare the envelope's Operator as its
  primary Operator is refused (`SemanticBindingMismatch`). A `fused-kernel` must
  bind more than one Operator; an `operator-kernel` exactly one.

`requirements` and `provider` feed eligibility in the registry. They never
decide trust, qualification or selection.

## 4. Compiled graph binding

A compiled graph variant declares everything below. A variant missing any part
of it is ineligible for every Model Instance.

| Field | Meaning |
| --- | --- |
| `granularity` | `segment`: replaces a contiguous region of a prepared graph. `instance`: replaces every graph of one Model Instance. |
| `segment` | Required for `segment` and forbidden for `instance`. See below. |
| `model` | `artifact` (a Model Artifact digest) or `weights` (digest per tensor name). |
| `toolchain` | Exact `sdk`, `compiler`, `driver`, `runtime`. Empty values are refused. |
| `accelerator` | `vendor` and `generation`. |
| `memory` | `device_bytes` and `host_bytes`, admitted before preparation. |

A **segment signature** holds its format version, the fusion-pass version, the
operators in graph order (namespace, name, version, `fused` flag, attributes
and ordered operands), and the input and output boundary tensors (shape and
dtype, contiguous). Each operand is a segment input by index or an output port
of an earlier node, and the output ports are listed in output order, so the
internal wiring is part of the match: `sub(h, x)` and `sub(x, h)` differ, and a
signature of another format version is refused whole.

- **Fusion passes (C6).** The signature records `FUSION_PASSES_VERSION` from
  `magnetar-graph`. A different version makes the graph ineligible. A change to
  what a fusion pass emits must bump that constant.
- **Closed fused names (C10).** A fused node name is accepted only from the
  Runtime's list, `FUSED_NODE_NAMES`. A name on that list must be marked
  `fused`, and a `fused` name must be on it.

## 5. Substitution is exact

**Segment.** The Runtime walks the prepared graph in topological order. A
window substitutes only if its operators and attributes equal the signature in
sequence, and its boundary tensors equal the signature's inputs and outputs in
order. Model binding is checked against the Model Instance, and the Provider's
report of toolchain and accelerator must equal the declared values field by
field.

**Instance.** The Model Artifact digest must equal the instance's, or each bound
weight digest must equal the instance's weight digest of the same name.

**Memory.** Declared memory is admitted with the Memory Manager before the
Provider prepares the graph. After preparation the Provider's reported usage is
reconciled with the declaration. Reporting more than was declared fails the
preparation, and the plan keeps its operator kernels.

Every mismatch is a structured incompatibility:

| Situation | Result |
| --- | --- |
| Weight digest differs | `WeightDigestMismatch`; the plan keeps its operator kernels |
| Driver or other toolchain field differs | `ToolchainMismatch`; ineligible on that Device |
| Accelerator generation differs | `AcceleratorMismatch` |
| Fusion-pass version differs | `FusionPassesVersion` |
| Region differs in operator, attribute or boundary | `NoMatchingSegment`; never a partial match |
| Reported memory above declaration | `UnderDeclaredMemory`; preparation fails |
| Device or host admission fails | `AdmissionRefused` |
| Unknown fused name, or missing field | refused at parse or validation |

No approximate or fuzzy substitution exists. A compiled graph that does not
match runs nowhere.

## 6. Still open

- Generation leases (tasks 2.1 to 2.5 of `serve-kernel-bundles-and-swap-generations`)
  were modelled and the model was removed on 2026-12-28 (design D3); nothing live
  went through it. Live, a delivered kernel is held for running plans by their
  pin sets, and a swap or a rollback changes the pin of an operator's bundle.
  Swap through new instances and plan revisions is not implemented, and nothing
  holds a compiled graph that way yet.
- Provider preparation of real compiled graphs is gated on each Provider's own
  change: WGPU, ROCm, Metal, Intel NPU and QNN, and IREE as a producer. See
  `openspec/changes/prepare-compiled-graph-artifacts/tasks.md`.
- Cross-platform checks (Windows, macOS) and the evidence-backed support matrix
  (`docs/architecture/accelerator-support-matrix.md`) need recorded runs.
