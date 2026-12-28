#!/usr/bin/env bash
set -euo pipefail
umask 077
(($# == 2)) || { echo "usage: $0 COMPILER_OUTPUT NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
stage=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$stage/../.." && pwd)
input=$(cd -- "$1" && pwd)
mkdir -- "$2"
out=$(cd -- "$2" && pwd)
lean --version | tee "$out/lean-version.txt"
grep -q 'Lean (version 4\.36\.0,' "$out/lean-version.txt"
git -C "$root" log -1 --format='%H %T %P' > "$out/source.txt"
python3 -B "$root/verification/check_capture_source.py" "$root" "$stage/host.sha256"
(cd "$input"; sha256sum --strict --quiet -c "$stage/offline.sha256")
(cd "$input"; sha256sum {cnot,swap,toffoli}-p{1,8}.msl) > "$out/msl-observed.sha256"
cp "$root"/verification/pair-index/PairIndex.lean \
   "$root"/verification/gpu-pair-source/{PairGeometry,U64Geometry}.lean "$stage"/{Permutation,Receipt}.lean "$out/"
cd "$out"
LEAN_PATH="$out" lean -DwarningAsError=true -o PairIndex.olean PairIndex.lean
LEAN_PATH="$out" lean -DwarningAsError=true -o PairGeometry.olean PairGeometry.lean
LEAN_PATH="$out" lean -DwarningAsError=true -o U64Geometry.olean U64Geometry.lean
LEAN_PATH="$out" lean -DwarningAsError=true -o Permutation.olean Permutation.lean
for gate in cnot swap toffoli; do
    for planes in 1 8; do
        for ext in msl ptx; do
            name="$gate-p$planes"
            python3 -B "$stage/lower.py" "$input/$name.$ext" "$input/$name.meta" "$gate" "$planes" > Captured.lean
            LEAN_PATH="$out" lean -DwarningAsError=true -o Captured.olean Captured.lean
            LEAN_PATH="$out" lean -DwarningAsError=true Receipt.lean
            cp Captured.lean "$name-$ext.lean"
            printf '%s.%s typed guard, owner, actionable trace: PASS\n' "$name" "$ext"
        done
    done
done
