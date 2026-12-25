# Kernel package fixture

This test-only Component exports `magnetar:kernel-source@0.1.0` and imports
nothing. It embeds one signed test bundle (`src/bundle.tar`, the archive of
`delivery("kernel-package")` in the `kernel_delivery` tests), lists one
resolvable bundle, and serves adversarial reads for the other digests it lists.
It does not embed real CUDA kernels.

From this directory, with `wasm32-unknown-unknown` and `wasm-tools`:

```sh
cargo build --locked --release --target wasm32-unknown-unknown
wasm-tools component new target/wasm32-unknown-unknown/release/magnetar_kernel_package_fixture.wasm \
  -o ../../../magnetar-runtime/fixtures/components/kernel-package.component.wasm
wasm-tools validate ../../../magnetar-runtime/fixtures/components/kernel-package.component.wasm --features component-model
```

With Rust 1.100.1 and wasm-tools 1.264.0, the Component SHA-256 is
`e317eae73c80c395c1fe69aa8f84147d18d3be61e60d09d2821e4c5f517a1eed`.
Update the digest in the `.magnetar-component.yaml` beside it after a rebuild.
