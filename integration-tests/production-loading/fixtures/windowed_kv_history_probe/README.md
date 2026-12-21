# Windowed KV history Component probe

This synthetic decoder exercises graph-builder 1.17's bounded copy-based KV
history contract through Wasmtime. Its three-row window is deliberately small
so generation tests cross the eviction boundary. It is not an Olala model or
an independent numerical reference.

From this directory, with Rust 1.100.0, `wasm32-unknown-unknown`, and
`wasm-tools` installed, regenerate the checked-in Component with:

```sh
cargo +1.100.0 build --locked --release --target wasm32-unknown-unknown
wasm-tools component new target/wasm32-unknown-unknown/release/magnetar_windowed_kv_history_probe.wasm \
  -o ../../../../magnetar-runtime/fixtures/components/windowed-kv-history-probe.component.wasm
wasm-tools validate ../../../../magnetar-runtime/fixtures/components/windowed-kv-history-probe.component.wasm --features component-model
```

The Component imports `graph-builder@1.17.0` and `model-config@1.17.0`,
with no WASI capabilities. With rustc 1.100.0 and wasm-tools 1.245.1, its
SHA-256 is `8a0b5960fa3cb94075c7bd7c93540f625b37e3da283cbfca1f33e10a657882fa`.
