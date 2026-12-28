#!/usr/bin/env bash
# Reuse only already checked dependencies, including ShotGate.
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: $0 NEW_OUT SHOT_BUILD METAL_BUILD HISTORY_BUILD" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
shot=$(realpath "$2")
metal=$(realpath "$3/origin-stock")
history=$(realpath "$4")
cmp "$here/ShotGate.lean" "$shot/ShotGate.lean"
cmp "$here/MetalDomain.lean" "$metal/MetalDomain.lean"
cmp "$here/../measurement-source/GpuCall.lean" "$history/GpuCall.lean"
mkdir "$1"
cd "$1"
export LEAN_PATH="$PWD:$shot:$metal:$history:$history/compact:$history/rank:${LEAN_PATH:?}"
cp "$here/ShotSequence.lean" .
lean -j1 -DwarningAsError=true -o ShotSequence.olean ShotSequence.lean | tee positive.log
if grep -q sorryAx positive.log; then exit 1; fi

reject() {
  local name=$1 proof=$2 edit=$3
  sed "$edit" ShotSequence.lean > "$name.lean"
  if lean -j1 "$name.lean" > "$name.log" 2>&1; then
    echo "unexpected acceptance: $name" >&2
    exit 1
  fi
  grep -F "'ShotGate.$proof' depends on axioms:" "$name.log" | grep -F sorryAx
}
reject FirstShot segment 's/latest a op b (layout r b s) gs p/latest a op b (layout r b 0) gs p/'
reject StaleGate segment 's/(batch a b gs).foldl (store op l) p/(batch a b gs).foldl (fun _ cmd => store op l p cmd) p/'
reject BeforeCollapse resume 's/(latest a op b l gs (projected l p m basis scale))/(latest a op b l gs p)/'
