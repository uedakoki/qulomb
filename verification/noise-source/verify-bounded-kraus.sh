#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 || $# == 6 ]] || {
    echo "usage: $0 NEW_OUTPUT CPU_DENSE_PROOF_OUTPUT [WEIGHTED_OUTPUT | CPYTHON_SOURCES PY312 PY313 PY314]" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
dense=$(cd -- "$2" && pwd)
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib/Aeneas build}"
# The authenticated CPU dense leaf supplies the existing finite IEEE envelope.
# The input must carry this checkout's UnitaryAdmission source and projection;
# do not exchange a historical admission module for a current one.
unitary="$root/verification/gpu-unitary-source"
cmp "$dense/CpuDenseRoundoff.lean" "$unitary/CpuDenseRoundoff.lean"
cmp "$dense/UnitaryAdmission.lean" "$unitary/UnitaryAdmission.lean"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
sha256sum "$dense/CpuDenseRoundoff.lean" "$dense/Dense.llbc" > "$out/inputs.sha256"
python3 -B "$here/check_bounded_kraus.py" "$root" > "$out/NativeCpuKraus.lean"
cp "$root/verification/gate-roundoff/GateRoundoff.lean" "$out/"
cp "$unitary/"{UnitaryAdmission,CpuDenseRoundoff}.lean "$out/"
cp "$here/"{DensityChannelBound,DensitySampler,DensityChannelResult}.lean "$out/"
export LEAN_PATH="$out:$dense:$dense/admission:$dense/admission/ordered-unitary:$LEAN_PATH"
(
    cd -- "$out"
    for unit in GateRoundoff UnitaryAdmission CpuDenseRoundoff NativeCpuKraus \
        DensityChannelBound DensitySampler DensityChannelResult; do
        lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
    done
) | tee "$out/lean.log"
if grep -q sorryAx "$out/lean.log"; then exit 1; fi

# The density estimator, unlike the ideal sampler, publishes the raw native
# trace/Pauli slots through the pinned, version-specific CPython reducer.
if [[ $# != 2 ]]; then
    bash "$root/verification/pauli-egress/check_python_weighted.sh" "$out/cpython" "${@:3}" \
        | tee "$out/cpython.log"
    cp "$here/"{GpuDensityObservable,CpuDensityObservable,CpuDensityObservableCheck}.lean "$out/"
    export LEAN_PATH="$out/cpython:$LEAN_PATH"
    (
        cd -- "$out"
        for unit in GpuDensityObservable CpuDensityObservable; do
            lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
        done
        lean -DwarningAsError=true CpuDensityObservableCheck.lean
    ) | tee "$out/density-estimator.log"
fi
