#!/usr/bin/env bash
set -euo pipefail
umask 077

if (($# < 2 || $# > 4)); then
    echo "usage: bash verification/gpu-pair-source/verify.sh INPUT_RECEIPTS NEW_OUTPUT_DIRECTORY [FUSED_RECEIPTS [WIDE_RECEIPTS]]" >&2
    exit 2
fi
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$stage/../.." && pwd)
input=$(cd -- "$1" && pwd)
fused=""
wide=""
if (($# >= 3)); then
    fused=$(cd -- "$3" && pwd)
fi
if (($# == 4)); then
    wide=$(cd -- "$4" && pwd)
fi
mkdir -- "$2"
output=$(cd -- "$2" && pwd)
lean --version | tee "$output/lean-version.txt"
grep -q 'Lean (version 4\.36\.0,' "$output/lean-version.txt"
git -C "$repo" log -1 --format='%H %T %P' > "$output/worktree.txt"

# Receipt identity, Rust producer checks and extracted semantics are separate
# checks. The standalone parsers can also be run on deliberate negative controls.
copy_receipts() {
    local from="$1" to="$2" manifest="$stage/$3" filename
    mkdir -- "$to"
    while read -r _ filename; do
        cp -- "$from/$filename" "$to/$filename"
    done < "$manifest"
    (cd "$to"; sha256sum -c "$manifest") | tee "$to/receipt.log"
}
copy_receipts "$input" "$output/input" capture.sha256
input="$output/input"
fused_args=()
if [[ -n "$fused" ]]; then
    copy_receipts "$fused" "$output/fused" fused_capture.sha256
    fused_args+=(--fused "$output/fused/named-fused-pair-run.metadata.txt")
fi
if [[ -n "$wide" ]]; then
    copy_receipts "$wide" "$output/wide" fused_wide_capture.sha256
    for metadata in "$output"/wide/*.metadata.txt; do
        fused_args+=(--fused "$metadata")
    done
fi
python3 -B "$stage/check_host.py" "$repo" \
    "$input/cuda-single-pair.metadata.txt" \
    "$input/named-single-pair.metadata.txt" \
    "$input/typed-single-pair.metadata.txt" "${fused_args[@]}"
printf 'Captured source binding, launch arguments, and metadata: PASS\n'

cp "$stage"/{PairGeometry,U32Geometry}.lean "$output/"
cp "$repo/verification/pair-index/PairIndex.lean" "$output/"
cd "$output"
export LEAN_PATH="$output"
lean -DwarningAsError=true -o PairIndex.olean PairIndex.lean
lean -DwarningAsError=true -o PairGeometry.olean PairGeometry.lean
lean -DwarningAsError=true -o U32Geometry.olean U32Geometry.lean
printf 'U32 geometry, guarded pairs, and lane coverage: PASS\n'

verify_action() {
    local dialect="$1" path="$2" build="$3"
    {
        printf 'import Std\n\n'
        python3 -B "$stage/$dialect.py" "$path"
        cat "$stage/Action.lean"
    } > "$build"
    lean -DwarningAsError=true "$build"
    printf '%s: checked generated memory effects and exact complex action\n' "$build"
}
verify_action ptx "$input/cuda-single-pair.ptx" CapturedCuda.lean
verify_action msl "$input/named-single-pair.msl" CapturedMetalNamed.lean
verify_action msl "$input/typed-single-pair.msl" CapturedMetalWitness.lean
if [[ -n "$fused" ]]; then
    cp "$stage/FusedModel.lean" .
    lean -DwarningAsError=true -o FusedModel.olean FusedModel.lean
    {
        printf 'import FusedModel\n\n'
        python3 -B "$stage/fused_msl.py" "$output/fused/named-fused-pair-run.msl"
        printf '\n'
        cat "$stage/Fused.lean"
    } > CapturedMetalFused.lean
    lean -DwarningAsError=true CapturedMetalFused.lean
    printf 'CapturedMetalFused.lean: checked U32 input/output effects and two-target sequence\n'
fi
if [[ -n "$wide" ]]; then
    cp "$stage/FusedWide.lean" .
    lean -DwarningAsError=true -o FusedWide.olean FusedWide.lean
    for shader in "$output"/wide/*.msl; do
        build="$(basename -- "$shader" .msl).lean"
        {
            printf 'import FusedWide\n'
            python3 -B "$stage/fused_msl.py" "$shader" --metadata "${shader%.msl}.metadata.txt"
            cat "$stage/FusedWideReceipt.lean"
        } > "$build"
        lean -DwarningAsError=true "$build"
        printf '%s: checked typed Metal effects and exact staged action\n' "$build"
    done
fi
