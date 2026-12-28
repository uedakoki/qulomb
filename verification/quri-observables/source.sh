#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: source.sh NEW_OUT VENV_PYTHON LEAN NATIVE_EXTENSION|--lean-only" >&2; exit 2; }
out=$(realpath "$1")
python=$(realpath -e "$(dirname "$2")")/$(basename "$2")
lean=$(realpath -e "$3")
if [[ $4 != --lean-only ]]; then native=$(realpath -e "$4"); fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
p=verification/pair-index
m=verification/measurement-source
b=verification/pauli-egress
mkdir "$out"
export LEAN_PATH="$out" LEAN_NUM_THREADS=1
cp "$p/Measurement.lean" "$p/MeasurementProbability.lean" "$m/"{FloatMeasurement,TerminalRoutes,ConcurrentSampler}.lean "$out/"
"$python" -B -S "$m/extract_terminal_routes.py" python/qulomb_quri \
  crates/qulomb-core/src/simulator/cpu/sampling.rs > "$out/TerminalRouteSource.lean"
"$python" -B -S "$m/extract_terminal_payload.py" . --concurrent > "$out/TerminalPayloadSource.lean"
{
  printf 'import Measurement\nimport ConcurrentSampler\nimport FloatMeasurement\n'
  cat "$p/ScalarAngle.lean"
  "$python" -B -S "$b/extract.py" . ""
  "$python" -B -S "$p/extract_prepared_ownership.py" python/qulomb_quri/estimator.py . ""
  cat "$p/"{WeightedReduction,PreparedOwnership,PreparedAccounting}.lean
  cat "$b/"{PreparedEgress,PreparedCallTrace,PauliReduction,RetainedCpuPauli,PreparedGpuPauli,PreparedGpuZ,PreparedGpuAction}.lean
  "$python" -B -S "$p/extract_overlap.py" python/qulomb_quri/estimator.py
  cat verification/overlap-handoff/Overlap.lean
  "$python" -B -S - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "verification/pair-index")
import extract_grouped_estimator as g
import extract_reductions as r
import extract_sparse_operator as sparse
root = Path.cwd()
estimate, execution = (g._read(root / f"python/{name}.py", g.REPO[name])
                       for name in ("qulomb_quri/estimator", "qulomb_quri/_estimator_execution"))
print(g.lower_readback(estimate, execution))
rotation = g._fn(execution, "_rotated_probability_circuit")
g._contains(rotation, """
for pauli, qubit in term:
    if pauli in {"I", "Z"}:
        continue
    if pauli == "X":
        rotation.add_H_gate(qubit)
    elif pauli == "Y":
        rotation.add_Sdag_gate(qubit)
        rotation.add_H_gate(qubit)
    else:
        raise UnsupportedOperatorError(f"unsupported Pauli operator: {pauli}")
""")
print("def GroupedEstimator.sourceYPhase : Rat × Rat := (0, -1)")
# The Pauli egress extractor already emitted the shared weighted operation.
print(sparse.lower(root).removeprefix(r._weighted(root / "python/qulomb_quri/_estimator_execution.py")))
g._check(g._fn(execution, "_probability_parity_expectation"), """
measured_qubits = tuple(qubit for pauli, qubit in term if pauli != "I")
if not measured_qubits:
    return 1.0 + 0.0j
expectation = 0.0
for index, probability in enumerate(probabilities):
    parity = 0
    for qubit in measured_qubits:
        parity ^= (index >> qubit) & 1
    expectation += float(probability) * (-1.0 if parity else 1.0)
return complex(expectation)
""")
print("""
namespace ObservableRoutes
def sourceMeasured (t : SparseOperator.Term) : List Nat :=
  (t.filter fun f => f.1 != .i).map Prod.snd
def sourcePerTerm (t : SparseOperator.Term) (bins : List Rat) : Rat :=
  let qs := sourceMeasured t
  if qs = [] then 1 else GroupedEstimator.sourceExpectation bins fun i =>
    if (qs.map i.testBit).foldl (· ^^ ·) false then -1 else 1
end ObservableRoutes
""")
rust = root / "crates/qulomb-core/src"
print(r._marginal_scans(rust), r._cpu_marginal_owner(root),
      r._marginal_private_handoff(root), r._paired_marginal(rust), sep="\n")
PY
  cat "$b/"{SparseOperator,GroupedReadback}.lean
  cat "$p/Marginal.lean" "$here/"{Observables,Vector,Readback}.lean
} > "$out/Check.lean"
cd "$out"
for module in Measurement MeasurementProbability FloatMeasurement TerminalRouteSource TerminalRoutes TerminalPayloadSource ConcurrentSampler Check; do
  "$lean" -j1 -DwarningAsError=true -o "$module.olean" "$module.lean" > "$module.log" || {
    tail -40 "$module.log"; exit 1;
  }
done
if grep -F sorryAx Check.log; then exit 1; fi
tail -21 Check.log
[[ $4 != --lean-only ]] || exit 0
mkdir -p cpu/qulomb
cp "$here"/../../python/qulomb/*.py "$native" cpu/qulomb/
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
"$python" -I -B "$here/public_api.py" "$out/cpu" | tee public.log
