#!/usr/bin/env bash
# Compile the committed CPU source plus a private test, with no runtime hook.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
out="${1:?new evidence directory}"
if [[ $# -ge 2 ]]; then py=("$2"); else py=(bash "$here/../quri-proof/python"); fi
mkdir "$out"
out=$(cd -- "$out" && pwd)
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
mkdir "$out/tree"
git -C "$root" archive HEAD | tar -xf - -C "$out/tree"

src=crates/qulomb-core/src/simulator
(
  cd "$out/tree"
  sha256sum "$src/"{trajectory,density,cpu/sampling}.rs > "$out/production-source.sha256"
  cp verification/noise-source/conditional_path_probe.rs "$src/"
  printf '\n#[cfg(test)]\n#[path = "conditional_path_probe.rs"]\nmod conditional_path_probe;\n' \
      >> "$src/trajectory.rs"
  export CARGO_NET_OFFLINE=true
  cargo test --locked --offline -p qulomb-core --lib \
      conditional_paths_replay_real_cpu_ops -- --nocapture
) 2>&1 | tee "$out/native.log"
lean -DwarningAsError=true "$out/tree/verification/noise-source/ConditionalPath.lean" \
    | tee "$out/lean.log"
QULOMB_FORCE_METAL_UNAVAILABLE=1 "${py[@]}" -B "$out/tree/verification/noise-source/conditional_path_quri.py" \
    | tee "$out/quri.log"
