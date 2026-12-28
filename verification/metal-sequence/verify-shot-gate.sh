#!/usr/bin/env bash
# Reuse the checked Metal and measurement builds without rebuilding either.
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: $0 NEW_OUT METAL_BUILD HISTORY_BUILD" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
metal=$(realpath "$2/origin-stock")
history=$(realpath "$3")
for name in MetalDomain MetalNumeric; do
  cmp "$here/$name.lean" "$metal/$name.lean"
done
cmp "$here/../measurement-source/GpuCall.lean" "$history/GpuCall.lean"
mkdir "$1"
cd "$1"
export LEAN_PATH="$PWD:$metal:$history:$history/compact:$history/rank:${LEAN_PATH:?}"
cp "$here/ShotGate.lean" .
lean -j1 -DwarningAsError=true -o ShotGate.olean ShotGate.lean | tee positive.log
if grep -q sorryAx positive.log; then exit 1; fi

reject() {
  local name=$1 edit=$2
  sed "$edit" ShotGate.lean > "$name.lean"
  if lean -j1 "$name.lean" > "$name.log" 2>&1; then
    echo "unexpected acceptance: $name" >&2
    exit 1
  fi
  grep -F "'ShotGate.written' depends on axioms:" "$name.log" | grep -F sorryAx
}
reject Shifted 's/(addr - (position l).base)/(addr - (position l).base + 1)/'
reject Crossed 's/(plane false,plane true)/(plane false,plane false)/'
