#!/usr/bin/env bash
# Verify the reviewed compiler configurations without creating a GPU context.
set -euo pipefail
[[ $# == 2 || $# == 3 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
captures=$(cd -- "$2" && pwd)
out=$1
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib packages used by noise-source}"
mkdir "$out"
out=$(cd -- "$out" && pwd)
history=()
if [[ $# == 3 ]]; then
    history=("$(cd -- "$3" && pwd)")
fi
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
(
    cd "$captures"
    sha256sum density-{pauli,pairwise,scalar}-U{32,64}.{msl,ptx}
) > "$out/compiler-inputs.sha256"
python3 -B "$here/lower_density_observable.py" "$root" "$captures" "$out" "${history[@]}"     | tee "$out/source-and-negative-count.log"
negatives=$(tail -n 1 "$out/source-and-negative-count.log")
[[ $negatives == 6 || $negatives == 7 ]]
export LEAN_PATH="$out:$LEAN_PATH"
cp "$here/GpuDensityObservable.lean" "$out/"
cd "$out"
lean -DwarningAsError=true -o GpuDensityObservable.olean GpuDensityObservable.lean | tee source-lean.log
lean -DwarningAsError=true DensityObservableCapture.lean | tee capture-lean.log
if grep -q sorryAx source-lean.log capture-lean.log; then
    echo 'unexpected sorryAx' >&2
    exit 1
fi
if lean -DwarningAsError=true WrongDensityObservableCapture.lean > mutations-lean.log 2>&1; then
    echo 'mutated density read, signed contribution, sum, or copy passed' >&2
    exit 1
fi
[[ $(grep -c -E 'WrongDensityObservableCapture.lean:[0-9]+:[0-9]+: error: (unsolved goals|.grind. failed)' mutations-lean.log) == "$negatives" ]]
[[ $(grep -c 'error:' mutations-lean.log) == "$negatives" ]]
echo "Lean rejected all $negatives real emitted source mutations"
