#!/usr/bin/env bash
set -euo pipefail
umask 077
if (($# != 1 && $# != 2)); then
    echo "usage: $0 NEW_OUTPUT_DIRECTORY [OFFLINE_EMIT_DIRECTORY]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
python3 -B "$here/lower_gpu_shot_handoff.py" "$root" --check-active-routes
python3 -B "$here/check_cpu_shot_abi.py"
"$here/check_mid_measurement.sh" "$@"
out=$(cd -- "$1" && pwd)
cd "$out"
D=crates/qulomb-core/src/simulator
python3 -B "$here/lower_gpu_shot_handoff.py" "$root" > ActualGpuShotHandoff.lean
cp "$here/GpuShotHandoff.lean" .
export LEAN_PATH="$out"
lean -DwarningAsError=true -o ActualGpuShotHandoff.olean ActualGpuShotHandoff.lean
lean -DwarningAsError=true -o GpuShotHandoff.olean GpuShotHandoff.lean | tee gpu-shot-handoff.log
if grep -q sorryAx gpu-shot-handoff.log; then exit 1; fi

# The trajectory extractor also checks the one-qubit gate accessors.
cp "$root/crates/qulomb-core/src/gate.rs" "badroot/crates/qulomb-core/src/gate.rs"
sed 's/\.checked_sub(prefix_bytes)/.checked_sub(prefix_bytes + 4)/' \
    "$root/$D/metal/resource.rs" > "badroot/$D/metal/resource.rs"
python3 -B "$here/lower_gpu_shot_handoff.py" "$out/badroot" > mutant/ActualGpuShotHandoff.lean
(cd mutant && lean -DwarningAsError=true -o ActualGpuShotHandoff.olean ActualGpuShotHandoff.lean)
if LEAN_PATH="$out/mutant:$out" lean -DwarningAsError=true GpuShotHandoff.lean > gpu-offset-negative.log; then
    echo "extra GPU readback word incorrectly passed" >&2
    exit 1
fi
grep -Fq 'metalTrimAdjustment' gpu-offset-negative.log
cp "$root/$D/metal/resource.rs" "badroot/$D/metal/resource.rs"
echo "extra GPU readback word rejected"

python3 -B "$here/lower_gpu_shot_handoff.py" "$root" --trajectory > ActualGpuShotTrajectory.lean
cp "$here/GpuShotTrajectory.lean" .
lean -DwarningAsError=true -o ActualGpuShotTrajectory.olean ActualGpuShotTrajectory.lean
lean -DwarningAsError=true GpuShotTrajectory.lean | tee gpu-shot-trajectory.log
if grep -q sorryAx gpu-shot-trajectory.log; then exit 1; fi

reject_trajectory() {
    local edit=$1 source=$2 name=$3 message=$4
    sed "$edit" "$root/$source" > "badroot/$source"
    if cmp -s "$root/$source" "badroot/$source"; then
        echo "$name did not change the source" >&2
        return 1
    fi
    python3 -B "$here/lower_gpu_shot_handoff.py" "$out/badroot" --trajectory \
        > mutant/ActualGpuShotTrajectory.lean
    (cd mutant && lean -DwarningAsError=true -o ActualGpuShotTrajectory.olean ActualGpuShotTrajectory.lean)
    if LEAN_PATH="$out/mutant:$out" lean -DwarningAsError=true GpuShotTrajectory.lean > "$name.log"; then
        echo "$name incorrectly passed" >&2
        return 1
    fi
    grep -Fq "$message" "$name.log"
    cp "$root/$source" "badroot/$source"
    echo "$name rejected"
}

reject_trajectory 's/let len = shots.checked_mul(state_len)/let len = shots.checked_mul(state_len + 1)/' \
    "$D/runtime/shots.rs" wrong-gpu-trajectory-stride rowExtra
reject_trajectory '/std::mem::swap(im_handle, \&mut scratch.im);/d' \
    "$D/metal/dispatch.rs" stale-gpu-trajectory-imaginary metalSwaps
