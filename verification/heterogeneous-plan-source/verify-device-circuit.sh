#!/usr/bin/env bash
set -euo pipefail
(( $# == 3 )) || { echo "usage: $0 NEW_OUT CPU_RAW_STOCK DEVICE_RESOURCES_LEAN" >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -- "$1"
stock=$(cd -- "$2" && pwd)
cmp "$here/CircuitCall.lean" "$stock/CircuitCall.lean"
{
    echo 'import CpuOutcomeHost'
    echo 'namespace DeviceResources'
    echo 'open HostSnapshot'
    sed -n '/^def dispatch /,/^$/p; /^def publish /,/^$/p' "$3"
    echo 'end DeviceResources'
} > "$1/DeviceEndpoints.lean"
cp "$here/DeviceCircuit.lean" "$1/"
cd -- "$1"
export LEAN_PATH="$PWD:$stock:${LEAN_PATH:-}"
lean -DwarningAsError=true -o DeviceEndpoints.olean DeviceEndpoints.lean
lean -DwarningAsError=true -o DeviceCircuit.olean DeviceCircuit.lean | tee checked.log
if grep -q sorryAx checked.log; then exit 1; fi

# Ignore a failed device check but still run the gates.
mkdir negative
sed 's/| \.error e => \.error e/| .error _ => finish plan payload/' DeviceEndpoints.lean > negative/DeviceEndpoints.lean
(
    cd negative
    LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o DeviceEndpoints.olean DeviceEndpoints.lean
    if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true ../DeviceCircuit.lean > rejected.log 2>&1; then exit 1; fi
    grep -F 'Outcome.failed e' rejected.log
    grep -F 'Except.error a => run p current' rejected.log
)
lean -DwarningAsError=true DeviceCircuit.lean > restored.log
cmp checked.log restored.log

# Reuse the CUDA descriptor and Metal bank/diagonal projections. No device,
# compiler capture or upstream library probe is required for these consumers.
root=$(cd "$here/../.." && pwd)
bash "$root/verification/cuda-schedule-source/verify.sh" "$PWD/cuda" --mixed-only > cuda.log
export PYTHONPATH="$root/verification/noise-source:$root/verification/metal-sequence"
python3 -B - <<'PY' > ActualMetalSchedule.lean
import check

check._check_serial_facade()
if check.receipt() != (check.HERE / "host.sha256").read_text():
    raise ValueError("changed Metal execution source")
print(check._lower_pairs(check._functions(check.DISPATCH, check.CHUNKS), check._unitary_tail()))
PY
python3 -B "$root/verification/gpu-diagonal-source/lower.py" "$root" > NativeDiagonal.lean
cp "$root/verification/metal-sequence/"{Schedule,MixedOrigin}.lean \
    "$root/verification/gpu-diagonal-source/DiagonalProof.lean" "$here/DeviceGateReturn.lean" .
export LEAN_PATH="$LEAN_PATH:$PWD/cuda:$PWD/cuda/baseline"
for unit in ActualMetalSchedule Schedule NativeDiagonal DiagonalProof MixedOrigin DeviceGateReturn; do
    lean -DwarningAsError=true -o "$unit.olean" "$unit.lean" > "$unit.log" ||
        { cat "$unit.log"; exit 1; }
done
cat DeviceGateReturn.log
if grep -q sorryAx DeviceGateReturn.log; then exit 1; fi

# Returning stale storage must not satisfy the general contract, even if all
# launches and transfers succeed.
sed '0,/map Banks.current/s//map Banks.scratch/' DeviceGateReturn.lean > WrongCuda.lean
sed '0,/read s.owners.1.active s.owners.2.active/s//read s.owners.1.active s.owners.2.fused/' \
    DeviceGateReturn.lean > WrongMetal.lean
for unit in WrongCuda WrongMetal; do
    if lean "$unit.lean" > "$unit.log" 2>&1; then exit 1; fi
done
grep -F 'Except.map Banks.scratch' WrongCuda.log > /dev/null
grep -F 'case returned.error' WrongMetal.log > /dev/null
lean -DwarningAsError=true DeviceGateReturn.lean > restored-return.log
cmp DeviceGateReturn.log restored-return.log
