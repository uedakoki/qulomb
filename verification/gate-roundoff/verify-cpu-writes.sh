#!/usr/bin/env bash
# Reuse the compiled planned outcome and scalar proofs. No Aeneas partial output.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=$(realpath -m "${1:?fresh output directory}")
shape=$(realpath "${2:?compiled CpuPlannedOutcome directory}")
scalar=$(realpath "${3:?compiled CpuLocalStores directory}")
mkdir "$out"
export LEAN_PATH="$out:$shape:$scalar:${LEAN_PATH:?compiled transitive dependencies}"
export PYTHONPATH="$root/verification/noise-source:$root/verification/pair-index:$here/../metal-sequence:$here/../gpu-unitary-source:$here/../heterogeneous-plan-source"
[[ $(charon version) == *f981ec142c425fd41aa6b1087112af0cb55c9409* ]]
[[ $(charon toolchain-version) == nightly-2026-11-25 ]]
[[ $(lean --version) == 'Lean (version 4.36.0,'* ]]
cmp "$shape/CpuPlannedOutcome.lean" "$here/CpuPlannedOutcome.lean"
cmp "$scalar/CpuMixedPermutation.lean" "$here/CpuMixedPermutation.lean"
python3 -B "$here/lower_scalar_cpu.py" "$root" --historical | cmp - "$scalar/NativeScalarCpu.lean"
(
    cd "$root/crates/qulomb-core"
    RUST_LOG=error charon cargo --preset=aeneas --sysroot=default \
        --start-from 'crate::simulator::cpu::kernels::run_f32' \
        --start-from 'crate::simulator::cpu::kernels::run_f64' \
        --dest-file "$out/Run.llbc" --print-llbc -- \
        --locked --offline --lib --no-default-features > "$out/Run.llbc.txt" 2> "$out/charon.log"
)
cd "$out"
python3 -B "$here/lower_cpu_writes.py" "$root" Run.llbc.txt > CpuWriteSource.lean
python3 -B "$here/lower_cpu_pair.py" "$root" Run.llbc.txt > CpuPairSource.lean
cp "$here"/{CpuMixedPair,CpuLocalStores,CpuPlannedOutcome,CpuWrites,CpuPairWrites}.lean .
for mod in CpuMixedPair CpuLocalStores CpuPlannedOutcome CpuWriteSource CpuWrites CpuPairSource CpuPairWrites; do
    lean -j1 -DwarningAsError=true -o "$mod.olean" "$mod.lean" > "$mod.log"
done
grep -F "'CpuWrites.direct_rows' depends on axioms:" CpuWrites.log
grep -F "'CpuWrites.returned_pair' depends on axioms:" CpuPairWrites.log
if grep -F sorryAx CpuWrites.log CpuPairWrites.log; then exit 1; fi
# Change only the source of the imaginary CZ update. Retain its destination.
python3 - <<'PY'
from pathlib import Path
text = Path("Run.llbc.txt").read_text()
marker = "// Full name: qulomb_core::simulator::cpu::kernels::apply_cz_f32\n"
before, body = text.split(marker)
arm, rest = body.split("// Full name: ", 1)
read = " = &(*im) with_metadata(read im.metadata)"
assert arm.count(read) == 1
arm = arm.replace(read, " = &(*re) with_metadata(read re.metadata)")
Path("Wrong.llbc.txt").write_text(before + marker + arm + "// Full name: " + rest)
PY
python3 -B "$here/lower_cpu_writes.py" "$root" Wrong.llbc.txt > Wrong.lean
sed '1d' CpuWrites.lean >> Wrong.lean
if lean -j1 Wrong.lean > Wrong.log 2>&1; then exit 1; fi
grep -F 'route CpuRaw.Precision.f32 false Kind.cz' Wrong.log
# Swap the low and high complex results, preserving all four arithmetic expressions.
python3 - <<'PY'
from pathlib import Path
text = Path("Run.llbc.txt").read_text()
marker = "// Full name: qulomb_core::simulator::cpu::kernels::apply_single_qubit_f32::{impl Fn<"
parts = text.split(marker)
(body,) = [part for part in parts[1:] if "low_re =" in part.split("// Full name: ")[0]]
ret = "_0 = [move _84, move _87]"
assert body.split("// Full name: ")[0].count(ret) == 1
parts[parts.index(body)] = body.replace(ret, "_0 = [move _87, move _84]", 1)
Path("WrongPair.llbc.txt").write_text(marker.join(parts))
PY
python3 -B "$here/lower_cpu_pair.py" "$root" WrongPair.llbc.txt > WrongPair.lean
sed '1d' CpuPairWrites.lean >> WrongPair.lean
if lean -j1 WrongPair.lean > WrongPair.log 2>&1; then exit 1; fi
grep -F 'layout CpuRaw.Precision.f32' WrongPair.log

# Reuse the original ordered gather check and LLBC lowering for four-column rows.
dense="$here/../gpu-unitary-source"
python3 -B "$dense/check_host.py" "$root"
echo 'import NativeCpuDense' > DenseDep.lean
dep=$(lean --deps DenseDep.lean | grep '/NativeCpuDense.olean$')
python3 -B "$dense/lower_cpu_dense.py" "$root" Run.llbc.txt | cmp - "${dep%.olean}.lean"
python3 -B "$here/check_cpu_columns.py" Run.llbc.txt
cp "$here/CpuColumnWrites.lean" .
lean -j1 -DwarningAsError=true -o CpuColumnWrites.olean CpuColumnWrites.lean > CpuColumnWrites.log
grep -F "'CpuWrites.DensePath.first' depends on axioms:" CpuColumnWrites.log
if grep -F sorryAx CpuColumnWrites.log; then exit 1; fi

python3 -B "$here/check_cpu_barriers.py" "$root" Run.llbc.txt
python3 -B "$here/lower_cpu_named.py" "$root" > CpuNamedSource.lean
lean -j1 -DwarningAsError=true -o CpuNamedSource.olean CpuNamedSource.lean
python3 -B "$here/lower_cpu_closure.py" Run.llbc.txt > CpuClosureSource.lean
for mod in CpuBarrierWrites CpuOperands CpuClosureSource CpuWriteSequence CpuClosure; do
    if [[ $mod != CpuClosureSource ]]; then cp "$here/$mod.lean" .; fi
    lean -j1 -DwarningAsError=true -o "$mod.olean" "$mod.lean" > "$mod.log"
    if grep -F sorryAx "$mod.log"; then exit 1; fi
done
grep -F "'CpuWrites.Operand.plan_public' depends on axioms:" CpuWriteSequence.log
grep -F "'CpuWrites.Closure.plan_call' depends on axioms:" CpuClosure.log
PYTHONPATH="$here:$PYTHONPATH" python3 -B - <<'PY'
from pathlib import Path
from lower_cpu_closure import render
from lower_cpu_writes import functions
from lower_cpu_closure import plan_routes, runner

raw = Path("Run.llbc.txt").read_text()
fields = "StateVectorPartsMut::F32 { re: move _5, im: move _8 }"
assert raw.count(fields) == 1
Path("WrongBorrow.lean").write_text(render(raw.replace(fields,
    "StateVectorPartsMut::F32 { re: move _8, im: move _5 }")) + "\n")
call = "apply_global_phase_f32<'116, '117>(move _52, move _53, move _54)"
assert raw.count(call) == 1
Path("WrongStore.lean").write_text(render(raw.replace(call,
    call.replace("_52, move _53", "_53, move _52"))) + "\n")
fs = functions(raw)
(key,) = [k for k, v in fs.items() if k.startswith("run_f32::") and "GenericBarrier =>" in v]
residual = ("_0 = impl_FromResidual_Result_for_Result::from_residual<(), CoreError, CoreError>"
            "[impl_From_for_T<CoreError>](move _26)")
assert fs[key].count(residual) == 1
fs[key] = fs[key].replace(residual, "_27 = ()\n_0 = Result::Ok { _0: move _27 }")
try:
    plan_routes(runner(fs,32),32)
except ValueError as err:
    if "result Result::Ok(unit)" not in str(err):
        raise
else:
    raise ValueError("swallowed the original barrier error")
PY
for neg in WrongBorrow WrongStore; do
    sed '1d' CpuWriteSequence.lean >> "$neg.lean"
done
if lean -j1 WrongStore.lean > WrongStore.log 2>&1; then exit 1; fi
grep -F 'case phase.f32' WrongStore.log
sed '1d' CpuClosure.lean >> WrongBorrow.lean
if lean -j1 WrongBorrow.lean > WrongBorrow.log 2>&1; then exit 1; fi
grep -F 'borrow s CpuRaw.Precision.f32' WrongBorrow.log
