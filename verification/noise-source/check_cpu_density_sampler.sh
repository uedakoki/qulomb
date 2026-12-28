#!/usr/bin/env bash
# Rebuild the public CPU sampler join from only the two scheduler inputs.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo "usage: $0 NEW_OUTPUT NOISE_OUTPUT" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
noise=$(cd -- "$2" && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
export LEAN_NUM_THREADS=1
: "${LEAN_PATH:?Set LEAN_PATH to the pinned Aeneas and Mathlib builds}"
cd "$root"
rust=crates/qulomb-core/src/simulator/density/cube.rs
git show -s --format='%H %T %P' > "$out/source.txt"
lean --version > "$out/tools.txt"
python3 --version >> "$out/tools.txt"
mkdir "$out/Noise"
cp "$noise"/Noise/{Types,Funs}.lean "$out/Noise/"
(cd "$out" && sha256sum --strict -c - <<'SUMS'
8ffeb190ec59ccfa320bbe32e209c32f6157b2af054b88a9b801a7c0e720d165  Noise/Types.lean
b8ce0370a30990e0526770e5de141815b1064b0f7b7818d0d0966d0502c00455  Noise/Funs.lean
SUMS
)
bash "$here/check_density_sampler.sh" "$out/factory" --factory-only > "$out/factory.log"
python3 -B "$here/extract.py" python/qulomb_quri/_density_noise.py > "$out/Schedule.lean"
python3 -B "$here/lower_cpu_sampler.py" "$rust" "$out"
cp "$here"/{Kraus,Control,GpuDensityExecution,DensitySampler,DensityFactory,CpuDensitySampler}.lean "$out/"
cd "$out"
export LEAN_PATH="$out:$out/factory:$LEAN_PATH"
for module in Noise/Types Noise/Funs Schedule Kraus Control GpuDensityExecution DensitySampler DensityFactory; do
    lean -j1 -DwarningAsError=true -o "$module.olean" "$module.lean"
done > dependencies.log
if grep -q sorryAx dependencies.log; then exit 1; fi

check() (
    cd "$1"
    export LEAN_PATH="$PWD:$LEAN_PATH"
    lean -j1 -DwarningAsError=true -o ActualSampler.olean ActualSampler.lean
    status=0
    lean -j1 -DwarningAsError=true ../CpuDensitySampler.lean > proof.log 2>&1 || status=$?
    echo "$status" > proof.status
    if [[ $# == 1 ]]; then
        [[ $status == 0 ]] || { cat proof.log >&2; exit 1; }
        grep -F 'CpuDensitySampler.public_sampler' proof.log
        if grep -q sorryAx proof.log; then exit 1; fi
    else
        [[ $status == 1 ]]
        [[ $(grep -c "error:" proof.log) == 2 ]]
        grep -F "CpuDensitySampler.Example.conserved' depends on axioms: [propext, Classical.choice, Quot.sound]" proof.log
        grep -F "⊢ ActualSampler.commit Precision.f$2 m next = commit Precision.f$2 m next" proof.log
        grep -F "@decide (returned Precision.f$2 =" proof.log
        grep -F "CpuDensitySampler.public_sampler'" proof.log | grep -F sorryAx
        grep -Fx '([(1, 4)], [(1, 4)])' proof.log
        grep -Fx '([(0, 4)], [(0, 4)])' proof.log
    fi
)
check stock
check stale32 32
check stale64 64
check restored
cmp stock/density.rs restored/density.rs
cmp stock/ActualSampler.lean restored/ActualSampler.lean
cmp stock/proof.log restored/proof.log
# Keep the whole native receipt after semantic control and restoration.
cmp stock/density.rs "$root/$rust"
(cd "$root" && awk -v path="$rust" '$2 == path {print; n++} END {if (n != 1) exit 1}' \
    "$here/thermal_native.sha256" | sha256sum --strict -c -)
sha256sum -- ./*.lean factory/*.lean Noise/*.lean */ActualSampler.lean */density.rs */proof.{log,status} \
    source.txt tools.txt dependencies.log factory.log > evidence.sha256
