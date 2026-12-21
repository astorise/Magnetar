# Geodesic hybrid configuration probe

This synthetic Component tests the 1.18 model-config ABI and the Runtime's
required-read checks. It builds only an embedding, normalization and head;
it is not a complete geodesic model and does not qualify checkpoint execution.

From this directory, with Rust 1.100.0, `wasm32-unknown-unknown`, and
`wasm-tools` installed:

```sh
cargo +1.100.0 build --locked --release --target wasm32-unknown-unknown
wasm-tools component new target/wasm32-unknown-unknown/release/magnetar_geodesic_hybrid_probe.wasm \
  -o ../../../magnetar-runtime/fixtures/components/geodesic-hybrid-graph-probe.component.wasm
wasm-tools validate ../../../magnetar-runtime/fixtures/components/geodesic-hybrid-graph-probe.component.wasm --features component-model
```

With Rust 1.100.0 and wasm-tools 1.245.1, the Component SHA-256 is
`5f674cb22f8fd37ae9f96dc111291fef1a2d588d73577330cb694075586274bc`.
