#!/usr/bin/env bash
set -euo pipefail
[[ $# == 5 ]] || { echo "usage: $0 NEW_OUT TYPED_BUILD SHOT_BUILD METAL_BUILD HISTORY_BUILD" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
typed=$(realpath "$2")
shot=$(realpath "$3")
metal=$(realpath "$4/origin-stock")
history=$(realpath "$5")
cmp "$here/ShotAdmission.lean" "$typed/ShotAdmission.lean"
cmp "$here/ShotGate.lean" "$shot/ShotGate.lean"
for module in MetalEntry MetalExecution MetalHost MetalDomain; do
  cmp "$here/$module.lean" "$metal/$module.lean"
done
cmp "$here/../measurement-source/GpuCall.lean" "$history/GpuCall.lean"
mkdir "$1"
cd "$1"
export LEAN_PATH="$PWD:$typed:$shot:$metal:$history:$history/compact:$history/rank:${LEAN_PATH:?}"
PYTHONPATH="$here/../noise-source" python3 -B "$here/check_state_admission.py" > StateCuda.lean
lean -j1 -DwarningAsError=true -o StateCuda.olean StateCuda.lean
cp "$here/StateAdmission.lean" .
lean -j1 -DwarningAsError=true -o StateAdmission.olean StateAdmission.lean | tee positive.log
if grep -q sorryAx positive.log; then exit 1; fi
# Lose the outer two-plane charge while preserving the failed allocation site.
sed 's/\.allocation (2\*bytes)/.allocation bytes/' StateAdmission.lean > LostCharge.lean
if lean -j1 LostCharge.lean > negative.log 2>&1; then exit 1; fi
grep -F "'StateAdmission.charged' depends on axioms:" negative.log | grep -F sorryAx

cp "$here/StateRows.lean" .
lean -j1 -DwarningAsError=true -o StateRows.olean StateRows.lean | tee rows.log
if grep -q sorryAx rows.log; then exit 1; fi
# Keep the old imaginary word instead of the one computed for this gate.
sed 's/then y.2 else mem h/then mem b.1.2 else mem h/' StateRows.lean > StaleImag.lean
if lean -j1 StaleImag.lean > stale.log 2>&1; then exit 1; fi
grep -F "'StateAdmission.retained' depends on axioms:" stale.log | grep -F sorryAx

PYTHONPATH="$here/../noise-source:$here/../gate-roundoff" python3 -B "$here/check_state_fusion.py" "$metal"
cp "$here/StateFusion.lean" .
lean -j1 -DwarningAsError=true -o StateFusion.olean StateFusion.lean | tee fusion.log
if grep -q sorryAx fusion.log; then exit 1; fi
# Reverse only gates on the same target, leaving barriers and target order intact.
sed 's/packed rnd (matrices a gs)/packed rnd (matrices a gs.reverse)/' StateFusion.lean > Reversed.lean
if lean -j1 Reversed.lean > reversed.log 2>&1; then exit 1; fi
grep -F "'StateAdmission.Fusion.original' depends on axioms:" reversed.log | grep -F sorryAx

PYTHONPATH="$here/../pair-index:$here/../noise-source" python3 -B "$here/check_gate_plan.py" > GateCache.lean
lean -j1 -DwarningAsError=true -o GateCache.olean GateCache.lean
cp "$here/GatePlan.lean" .
lean -j1 -DwarningAsError=true -o GatePlan.olean GatePlan.lean | tee plan.log
if grep -q sorryAx plan.log; then exit 1; fi
# Misclassify a caught planning unwind as size overflow.
sed 's/^    .error (.allocation (s.gates.length \* abi.gate))$/    .error ((fun _ : Nat => Failure.overflow) (s.gates.length * abi.gate))/' GatePlan.lean > WrongCatch.lean
if lean -j1 WrongCatch.lean > wrong-catch.log 2>&1; then exit 1; fi
grep -F "'GatePlan.first_planning' depends on axioms:" wrong-catch.log | grep -F sorryAx

# A cache hit must not skip the current call's descriptor reservations.
sed 's/dispatch checks (visit abi q) (fun p =>/dispatch (if old.map Prod.fst = some q.key then [] else checks) (visit abi q) (fun p =>/' GatePlan.lean > SkipWarm.lean
if lean -j1 SkipWarm.lean > skip-warm.log 2>&1; then exit 1; fi
grep -F "'GatePlan.device_refusal' depends on axioms:" skip-warm.log | grep -F sorryAx

cp "$here/GatePlanLink.lean" .
lean -j1 -DwarningAsError=true -o GatePlanLink.olean GatePlanLink.lean | tee link.log
if grep -q sorryAx link.log; then exit 1; fi
# Keep the cached source and key but discard the ordered CUDA operations.
sed 's/lower := fun _ => ops.getD \[\]/lower := fun _ => []/' GatePlanLink.lean > WrongPlan.lean
if lean -j1 WrongPlan.lean > wrong-plan.log 2>&1; then exit 1; fi
grep -F "'GatePlan.same_request' depends on axioms:" wrong-plan.log | grep -F sorryAx

# Native builder only. Do not import the public adapter or execute a backend.
export PYTHONPATH="$here/../pair-index:$here/../noise-source:$here/../gpu-unitary-source"
python3 -B "$here/check_native_call.py" > NativeProjection.lean
lean -j1 -DwarningAsError=true -o NativeProjection.olean NativeProjection.lean
cp "$here/NativeCall.lean" .
lean -j1 -DwarningAsError=true -o NativeCall.olean NativeCall.lean | tee native-call.log
if grep -q sorryAx native-call.log; then exit 1; fi
# Swap two f64 field operands in the extracted Rust U3 initializer.
python3 -B "$here/check_native_call.py" --swap-u3 > WrongAngles.lean
sed '1d' NativeCall.lean >> WrongAngles.lean
if lean -j1 WrongAngles.lean > wrong-angles.log 2>&1; then exit 1; fi
grep -F "'NativeCall.named_fields' depends on axioms:" wrong-angles.log | grep -F sorryAx

# Mixed NativeCircuit snapshots. Reuse the already built non-measurement entry.
python3 -B "$here/check_native_measure.py" > MeasureOrder.lean
lean -j1 -DwarningAsError=true -o MeasureOrder.olean MeasureOrder.lean
cp "$here/MixedCall.lean" .
lean -j1 -DwarningAsError=true -o MixedCall.olean MixedCall.lean | tee mixed-call.log
if grep -q sorryAx mixed-call.log; then exit 1; fi
# Move the actual size check before the pair loop, preserving both error types.
python3 -B "$here/check_native_measure.py" --width-first > WrongWidth.lean
sed '1d' MixedCall.lean >> WrongWidth.lean
if lean -j1 WrongWidth.lean > wrong-width.log 2>&1; then exit 1; fi
grep -F "'MixedCall.pair_before_width' depends on axioms:" wrong-width.log | grep -F sorryAx
