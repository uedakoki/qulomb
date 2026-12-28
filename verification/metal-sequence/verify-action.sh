#!/usr/bin/env bash
set -euo pipefail
(( $# == 2 )) || { echo "usage: $0 NEW_OUT NATIVE_PLAN_LEAN" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
v=$(cd "$here/.." && pwd)
root=$(cd "$v/.." && pwd)
export PYTHONPATH="$v/noise-source" PYTHONDONTWRITEBYTECODE=1
python3 -B "$here/check.py" "$1" --interval-only "$2"
cd "$1/origin-stock"
export LEAN_PATH="$PWD:${LEAN_PATH:?set LEAN_PATH to the pinned mathlib search path}"
cp "$v/pair-index/PairIndex.lean" "$v/gpu-pair-source/"{PairGeometry,U32Geometry,FusedModel,FusedWide}.lean .
cp "$v/raw-gpu-geometry/Geometry.lean" "$v/gpu-permutation-source/Permutation.lean" .
cp "$v/noise-source/GpuDensityLayout.lean" "$v/gpu-unitary-source/UnitaryProof.lean" .
cp "$v/gpu-pauli-rotation-source/PauliRotation.lean" .
python3 "$v/gpu-pauli-rotation-source/check_source.py" "$root" > NativePauliRotation.lean
python3 "$v/gpu-unitary-source/lower_unitary.py" "$root/crates/qulomb-core/src/kernels/unitary.rs" > NativeUnitary.lean
python3 "$v/noise-source/lower_gpu_density.py" "$root/crates/qulomb-core/src/kernels/density.rs" > NativeDensityCell.lean
python3 "$here/lower_action.py"
python3 "$here/lower_entry.py"
# Reuse only the finite-output f32 allowance and FTZ lemmas.
{
    sed -n '1p; /^namespace SimulationError/,/^theorem binary_room/{ /^theorem binary_room/!p; }' "$v/numerics/Arithmetic.lean"
    echo 'end SimulationError'
} > MetalFormat.lean
{
    echo 'namespace HostSnapshot'
    sed -n '/^def copies /,/^$/p' "$v/pair-index/HostSnapshot.lean"
    echo 'end HostSnapshot'
    echo 'namespace DeviceResources'
    echo 'open HostSnapshot'
    sed -n '/^def dispatch /,/^$/p' "$v/device-admission/Resources.lean"
    echo 'end DeviceResources'
} > MetalDevice.lean
cp "$v/gate-roundoff/"{GateRoundoff,MetalFusedRoundoff}.lean .
for unit in PairIndex PairGeometry U32Geometry FusedModel FusedWide NativeRawGrid Geometry \
    Permutation NativeFusionAssembly MetalControl NativePauliRotation PauliRotation NativeDensityCell GpuDensityLayout \
    NativeUnitary UnitaryProof MetalDevice MetalAction MetalExecution GateRoundoff MetalFusedRoundoff MetalBound \
    NativeMetalEntry MetalEntry MetalHost MetalFormat MetalNumeric MetalDomain; do
    case "$unit" in
        MetalAction|MetalExecution|MetalBound|MetalEntry|MetalHost|MetalNumeric|MetalDomain) cp "$here/$unit.lean" . ;;
    esac
    lean -DwarningAsError=true -o "$unit.olean" "$unit.lean" > "$unit.log" ||
        { cat "$unit.log"; exit 1; }
    if grep -q sorryAx "$unit.log"; then exit 1; fi
done
cat MetalAction.log MetalExecution.log MetalBound.log MetalEntry.log MetalHost.log MetalNumeric.log MetalDomain.log

# Keep the regular imports intact. Compile a fresh isolated projection with
# one off-diagonal input changed, then require failure at the row equality.
mkdir wrong-column
sed 's/(m 1)\.1 \* (x 1)\.1/(m 1).1 * (x 0).1/' MetalControl.lean > wrong-column/MetalControl.lean
cmp -s MetalControl.lean wrong-column/MetalControl.lean && exit 1
(
    cd wrong-column
    LEAN_PATH="$PWD:$LEAN_PATH" lean -o MetalControl.olean MetalControl.lean
    cp ../MetalAction.lean .
    if LEAN_PATH="$PWD:$LEAN_PATH" lean MetalAction.lean > negative.log 2>&1; then exit 1; fi
    grep -q 'grind.*failed' negative.log || { head negative.log; exit 1; }
)
echo "wrong quartet column: rejected"

# A reversed same-target product must break the exact specialization,
# even when all target numbers and output planes still match.
mkdir wrong-product
sed 's/storedProduct rnd g.2 prev/storedProduct rnd prev g.2/' MetalAction.lean > wrong-product/MetalAction.lean
(
    cd wrong-product
    if lean MetalAction.lean > negative.log 2>&1; then exit 1; fi
    if ! grep -q 'unsolved goals' negative.log || ! grep -q 'compose' negative.log; then
        head negative.log
        exit 1
    fi
)
echo "reversed stored product: rejected"

# Project a Rust Rx sign error, then challenge the independent row formula.
mkdir wrong-rx
(
    cd wrong-rx
    export LEAN_PATH="$PWD:$LEAN_PATH"
    python3 "$here/lower_entry.py" --wrong-rx
    lean -o NativeMetalEntry.olean NativeMetalEntry.lean
    cp ../MetalEntry.lean .
    if lean MetalEntry.lean > negative.log 2>&1; then exit 1; fi
    begin=$(grep -n '^theorem rotation_signs ' MetalEntry.lean | cut -d: -f1)
    end=$(grep -n '^theorem u3_order ' MetalEntry.lean | cut -d: -f1)
    awk -F: -v begin="$begin" -v end="$end" '
        /^MetalEntry.lean:[0-9]+:[0-9]+: error/ && $2 >= begin && $2 < end { found=1 }
        END { exit !found }
    ' negative.log || { head negative.log; exit 1; }
)
echo "wrong Rx imaginary sign: rejected"

# Preserve the row expression but store it at the next element.
sed 's/(destination p j.stage)) i))/(destination p j.stage)) (i+1)))/' MetalNumeric.lean > Shifted.lean
if lean Shifted.lean > shifted.log 2>&1; then exit 1; fi
if ! grep -q 'error: Type mismatch' shifted.log || ! grep -q 'destination p .* (i + 1)' shifted.log; then
    head shifted.log
    exit 1
fi
echo "shifted numeric store: rejected"
