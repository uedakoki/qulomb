#!/usr/bin/env bash
# Consume the same checked imports as ShotGate; do not run device probes.
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: $0 NEW_OUT SHOT_BUILD METAL_BUILD HISTORY_BUILD" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
shot=$(realpath "$2")
metal=$(realpath "$3/origin-stock")
history=$(realpath "$4")
cmp "$here/ShotGate.lean" "$shot/ShotGate.lean"
for module in MetalEntry MetalExecution MetalDomain; do
  cmp "$here/$module.lean" "$metal/$module.lean"
done
cmp "$here/../measurement-source/GpuCall.lean" "$history/GpuCall.lean"
PYTHONPATH="$here/../noise-source" python3 -B "$here/check_shot_admission.py" "$metal"
PYTHONPATH="$here/../noise-source" python3 -B "$here/check_shot_resources.py"
mkdir "$1"
cd "$1"
export LEAN_PATH="$PWD:$shot:$metal:$history:$history/compact:$history/rank:${LEAN_PATH:?}"
# Import the same ⑦ acquisition lemmas used by the distribution build.
# Isolate the projection so both compiled modules can be imported together.
{
  echo 'namespace ShotAcquire'
  sed -n '/^def acquire (/,/^#print axioms allocation_failure/{ /^#print/!p; }' "$here/../device-admission/Resources.lean"
  echo 'end ShotAcquire'
} > ShotAcquire.lean
lean -j1 -DwarningAsError=true -o ShotAcquire.olean ShotAcquire.lean
cp "$here/ShotAdmission.lean" .
lean -j1 -DwarningAsError=true -o ShotAdmission.olean ShotAdmission.lean | tee positive.log
if grep -q sorryAx positive.log; then exit 1; fi

reject() {
  local name=$1 proof=$2 edit=$3
  sed "$edit" ShotAdmission.lean > "$name.lean"
  if lean -j1 "$name.lean" > "$name.log" 2>&1; then
    echo "unexpected acceptance: $name" >&2
    exit 1
  fi
  grep -F "'ShotGate.$proof' depends on axioms:" "$name.log" | grep -F sorryAx
}
reject Duplicate accepted 's/decide (wires g).Nodup/true/'
reject Swapped routed 's/=> \[.toggle \[c,d\] q\]/=> [.toggle [d,c] q]/'
reject RealOnly narrowed 's/\[m.re,m.im\].all/[m.re].all/'
# A local mask byte count must not replace the enclosing CUDA stage request.
reject LocalBytes cuda_mask_failure 's/Claim.mk site n (.allocation (cudaBytes k))/Claim.mk site n (.allocation n)/'
