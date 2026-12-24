#!/usr/bin/env bash
# Installs one rustup release, checked against its SHA-256, on a runner or in a
# container that has none, and puts Cargo on the PATH of a workflow's later
# steps. It installs no toolchain: `rustup show` then installs the one
# rust-toolchain.toml pins.
#
# A script and not a local action: with the GPU runner's container hook the
# checkout exists in the job's container alone, where the runner does not look
# for actions.
set -euo pipefail

version=1.29.4
# As published beside each file, for example
# https://static.rust-lang.org/rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init.sha256
case "$(uname -m)" in
  x86_64) sha256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13 ;;
  aarch64) sha256=62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125 ;;
  *)
    echo "no rustup is pinned for $(uname -sm): install it on the runner, or add its SHA-256 here" >&2
    exit 1
    ;;
esac

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
curl --proto '=https' --tlsv1.2 -sSf --retry 3 -o "$dir/rustup-init" \
  "https://static.rust-lang.org/rustup/archive/$version/$(uname -m)-unknown-linux-gnu/rustup-init"
echo "$sha256  $dir/rustup-init" | sha256sum --check --strict
chmod +x "$dir/rustup-init"
"$dir/rustup-init" -y --profile minimal --default-toolchain none
echo "${CARGO_HOME:-$HOME/.cargo}/bin" >> "${GITHUB_PATH:-/dev/null}"
