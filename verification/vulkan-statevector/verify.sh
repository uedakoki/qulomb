#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
stage="$root/verification/vulkan-statevector"
if [ "$#" -ne 1 ]; then
    echo "usage: bash verification/vulkan-statevector/verify.sh SPIRV_OUTPUT" >&2
    exit 2
fi
compiled=$(cd "$1" && pwd -P)
cd "$root"
export PYTHONPATH="$root/verification/noise-source"
python3 "$stage/check_host.py"
{ cat "$stage/Selection.lean" && python3 "$stage/check_host.py" --emit-selection; } |
  lean -DwarningAsError=true --stdin
{ cat "$stage/../device-admission/Admission.lean" && python3 "$stage/check_host.py" --emit-precision && cat "$stage/Precision.lean"; } |
  lean -DwarningAsError=true --stdin
python3 -B "$stage/check_mutations.py"
python3 -B "$stage/check_dynamic.py"
lean "$stage/Reduction.lean"
python3 "$stage/check_spirv.py" "$compiled"
(cd "$compiled"; sha256sum -c "$stage/offline.sha256")
