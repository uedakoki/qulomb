#!/usr/bin/env bash
set -euo pipefail
umask 077

if (($# != 2)); then
    echo "usage: bash verification/gpu-pair-source/verify-u64.sh COMPILER_OUTPUT NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$stage/../.." && pwd)
input=$(cd -- "$1" && pwd)
mkdir -- "$2"
output=$(cd -- "$2" && pwd)
lean --version | tee "$output/lean-version.txt"
grep -q 'Lean (version 4\.36\.0,' "$output/lean-version.txt"
git -C "$repo" log -1 --format='%H %T %P' > "$output/worktree.txt"

# Tie the compiler receipts to the old/current producer, without claiming
# that the witness ever submitted a launch or transported these arguments.
(cd "$input"; sha256sum -c "$stage/offline_u64.sha256") | tee "$output/receipt.log"
(cd "$input"; sha256sum pair-U64-p{1,8}.msl) | tee "$output/msl-observed.sha256"
PYTHONPATH="$stage" python3 -B - "$repo" "$input" <<'PY'
import sys
from pathlib import Path
from check_host import _metadata, _rust_abi

repo, compiler_output = map(Path, sys.argv[1:])
_rust_abi(repo)
for planes in (1, 8):
    _metadata(compiler_output / f"pair-U64-p{planes}.meta", planes)
print("Host producer and offline U64 KernelId: PASS")
PY

cp "$stage"/{PairGeometry,U64Geometry}.lean "$repo/verification/pair-index/PairIndex.lean" "$output/"
cd "$output"
export LEAN_PATH="$output"
lean -DwarningAsError=true -o PairIndex.olean PairIndex.lean
lean -DwarningAsError=true -o PairGeometry.olean PairGeometry.lean
lean -DwarningAsError=true U64Geometry.lean
for planes in 1 8; do
    for dialect in msl ptx_wide; do
        name="pair-U64-p$planes"
        build="$name-$dialect.lean"
        if [[ "$dialect" == msl ]]; then
            call=("$input/$name.msl" --wide-lanes "$((32 * planes))")
        else
            call=("$input/$name.ptx" "$((32 * planes))")
        fi
        {
            printf 'import Std\n\n'
            python3 -B "$stage/$dialect.py" "${call[@]}"
            cat "$stage/Action.lean"
        } >"$build"
        lean -DwarningAsError=true "$build"
        printf '%s: checked generated memory effects and exact complex action\n' "$build"
    done
done
