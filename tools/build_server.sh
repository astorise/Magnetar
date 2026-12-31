#!/bin/bash
# build_server.sh DIRECTORY SOURCE MAGNETAR CPU CUDA [cargo arguments]
# Magnetar-server at SOURCE over the given commits of the Runtime and of the
# two Providers. Nothing else of it changes.
set -euo pipefail
directory=$1 source=$2 magnetar=$3 cpu=$4 cuda=$5
shift 5
[ -d "$directory/.git" ] || git clone -q https://github.com/astorise/Magnetar-server "$directory"
cd "$directory"
git checkout -q --force "$source"
revision() { sed -n "s|^$1 = { git = \"https://github.com/astorise/$2\", rev = \"\([0-9a-f]*\)\".*|\1|p" Cargo.toml | head -1; }
sed -i -e "s/$(revision magnetar-runtime Magnetar)/$magnetar/g" \
  -e "s/$(revision magnetar-provider-cpu Magnetar-provider-CPU)/$cpu/g" \
  -e "s/$(revision magnetar-provider-cuda Magnetar-provider-CUDA)/$cuda/g" Cargo.toml
git --no-pager diff --stat
grep -E '^magnetar-(runtime|provider-c)' Cargo.toml
cargo "${@:-build}" --features cuda
grep -E '^source = "git' Cargo.lock | sort | uniq -c
