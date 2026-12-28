#!/usr/bin/env bash
# Rebuild only the CPU public proof from reviewed translation inputs.
set -euo pipefail
umask 077
[[ $# == 3 ]] || { echo "usage: $0 NEW_OUTPUT CURATED_INPUTS FF_S1" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
curated=$(cd -- "$2" && pwd)
ff=$(cd -- "$3" && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
export LEAN_NUM_THREADS=1 LEAN_PATH="$out:${LEAN_PATH:?Use the pinned Aeneas and Mathlib builds}"
export PYTHONPATH="$here:$root/verification/measurement-source:$root/verification/pair-index"
cd "$root"
{
    git show -s --format='%H %T %P'
    git status --short
    python3 --version
    lean --version
    taskset -pc "$$"
} | tee "$out/source.log"
grep -Fq 'Lean (version 4.36.0,' "$out/source.log"
(
    cd "$curated"
    echo '24e9f4d0ea83c6c1aa5ba4d4436e340d8e7e18892db204368f18b1a2091283e5  CURATED-INPUTS.sha256' | sha256sum -c -
    grep -E '  \./noise/Noise/(Types|Funs)\.lean$' CURATED-INPUTS.sha256 | sha256sum --strict -c -
)
(
    cd "$ff"
    echo 'faea7d2a157a6f87af58370fb0689132f2511bba37eb45b678907510fbf77a0a  ff-s1.sha256' | sha256sum -c -
    grep -E '  author/stock/(Controller.llbc|NativeCpuShotController.lean|charon.log|source.txt)$' ff-s1.sha256 | sha256sum --strict -c -
)
# The bridge projection checks the normalized operand slots and the enclosing
# bytes. Also check the pin of each additional compiled CPU dependency.
grep '  crates/qulomb-core/src/simulator/cpu/measurement.rs$' "$here/trajectory-state-live.sha256" | sha256sum -c -
grep '  crates/qulomb-core/src/statevector.rs$' "$here/density_host.sha256" | sha256sum -c -
sha256sum -c - <<'PINS'
d0cd331b7e2cfd9bf1db1f34a756b335dbd759abf2a6648702ea434e42302263  crates/qulomb-core/src/circuit.rs
b939ed8ccd09201e88bea18c2703b5a2b3c55723305aa01baa064541a0cdf5eb  python/qulomb_quri/_generated_gate_compatibility.py
PINS
mkdir "$out/Noise"
cp "$curated"/noise/Noise/{Types,Funs}.lean "$out/Noise/"
python3 -IB "$here/lower_cpu_shot_controller.py" "$ff/author/stock/Controller.llbc" > "$out/NativeCpuShotController.lean"
cmp "$out/NativeCpuShotController.lean" "$ff/author/stock/NativeCpuShotController.lean"
python3 -B "$here/extract.py" python/qulomb_quri/_density_noise.py > "$out/Schedule.lean"
python3 -B "$here/lower_cpu_public.py" "$out" | tee "$out/projections.log"
cp verification/pair-index/MeasurementSeed.lean "$here"/{Kraus,Control,ConditionalPath,TrajectoryTerminal,CpuShotController,CpuShotControllerCheck,CpuTrajectorySeeded,CpuTrajectorySeededCheck,CpuNoisyPublic}.lean "$out/"
cd "$out"
for unit in Noise/Types Noise/Funs Schedule Kraus Control MeasurementSeed NativeCpuSeed \
    NativeCpuTrajectory ConditionalPath TrajectoryTerminal CpuShotController NativeCpuShotController \
    CpuShotControllerCheck CpuTrajectorySeeded CpuTrajectorySeededCheck NoiseAdmission CpuOwner; do
    lean -j1 -DwarningAsError=true -o "$unit.olean" "$unit.lean"
done > dependencies.log
if grep -q sorryAx dependencies.log; then exit 1; fi

for case in stock mutant restored; do
    (
        cd "$case"
        export LEAN_PATH="$PWD:$LEAN_PATH"
        status=0
        lean -j1 -DwarningAsError=true -o QuriTrajectoryBridge.olean QuriTrajectoryBridge.lean > bridge.log 2>&1 || status=$?
        echo "$status" > bridge.status
        if [[ "$case" == mutant ]]; then
            [[ "$status" == 1 ]]
            grep -F 'targets := (Option.map Application.targets xs.head?).getD []' bridge.log
            grep -F 'QuriTrajectoryBridge.occurrence_targets [sorryAx]' bridge.log
        else
            [[ "$status" == 0 ]]
            lean -j1 -DwarningAsError=true ../CpuNoisyPublic.lean > public.log 2>&1
            grep -F 'CPU noisy public factories: checked' public.log
        fi
    )
done
cmp stock/_density_noise.py restored/_density_noise.py
cmp stock/QuriTrajectoryBridge.lean restored/QuriTrajectoryBridge.lean
sha256sum -- ./*.lean Noise/*.lean */_density_noise.py */QuriTrajectoryBridge.lean ./*.log */*.log */*.status > evidence.sha256
