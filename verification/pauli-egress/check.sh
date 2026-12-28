#!/usr/bin/env bash
# Verify the scoped prepared egress, no actual device or allocator failure.
set -euo pipefail
if [[ $# != 0 && ( $# != 1 || $1 != --cuda-cold-only && $1 != --quri-batch ) ]]; then
    echo "usage: $0 [--cuda-cold-only|--quri-batch]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
pair="$root/verification/pair-index"
out=$(mktemp -d "${TMPDIR:-/tmp}/qulomb-pauli-egress.XXXXXXXX")
trap 'rm -r -- "$out"' EXIT
lean --version | grep -F 'Lean (version 4.36.0,'

# Check the existing owner/bridge evidence rather than recopying its slices.
python3 -B "$pair/extract_prepared_ownership.py" "$root/python/qulomb_quri/estimator.py" "$root" "${1:-}" > "$out/ownership.lean"
# Reuse the existing signed Neumaier arithmetic theorem, from the real module.
cp "$pair/MeasurementProbability.lean" "$root/verification/measurement-source/FloatMeasurement.lean" "$out/"
export LEAN_PATH="$out${LEAN_PATH:+:$LEAN_PATH}"
(
    cd "$out"
    lean -DwarningAsError=true -o MeasurementProbability.olean MeasurementProbability.lean
    lean -DwarningAsError=true -o FloatMeasurement.olean FloatMeasurement.lean
)
lower() {
    printf 'import FloatMeasurement\nimport Lean.Elab.Command\nimport Lean.Util.CollectAxioms\n'
    cat "$pair/ScalarAngle.lean"
    python3 -B "$here/extract.py" "$1" "${2:-}"
    cat "$out/ownership.lean" "$pair/"{WeightedReduction,PreparedOwnership,PreparedAccounting}.lean
    cat "$here/"{PreparedEgress,PreparedCallTrace,PauliReduction,RetainedCpuPauli}.lean
    if [[ ${2:-} == --quri-batch ]]; then
        cat - "$pair/EstimatorHelpers.lean" "$here/"{EstimatorBatch,CentralGradient}.lean
    else
        cat "$here/"{PreparedGpuPauli,FoldedPauli,FoldedSource,FoldedPauliBridge,PreparedGpuZ,PreparedGpuAction}.lean
    fi
}
lower "$root" "${1:-}" > "$out/actual.lean"
cd "$out"
lean -DwarningAsError=true -o actual.olean actual.lean | tee proof.log
if [[ ${1:-} == --quri-batch ]]; then
    grep -Fq "EstimatorBatch.public_batch" proof.log
    grep -Fq "CentralGradient.public_gradient" proof.log
    if grep -Fq sorryAx proof.log; then exit 1; fi
    python3 -B "$here/extract.py" "$root" > /dev/null
    exit 0
fi
for theorem in source_planes source_eight source_phase source_leaf source_pitch source_slots source_serial_slots source_mask same_pauli_result; do
    grep -Fq "FoldedPauli.$theorem" proof.log
done
for theorem in slot_contents public_preserves_complex_weights rejected_public_result; do
    grep -Fq "PreparedEgress.$theorem" proof.log
done
for theorem in native_rejection committed_handoff_failure wrong_count_is_committed_handoff_failure \
        valid_handoff next_after_handoff_failure successful_reborrow; do
    grep -Fq "PreparedCallTrace.$theorem" proof.log
done
if grep -Fq sorryAx proof.log; then exit 1; fi
mkdir negative
while read -r _ relative _; do
    mkdir -p -- "negative/$(dirname -- "$relative")"
    cp -- "$root/$relative" "negative/$relative"
done < <(grep -Ev '^(#|$)' "$here/sources.sha256")
mutate() {
    python3 -B - "negative/$1" "$2" "$3" <<'PY_EDIT'
from pathlib import Path
import sys

file, old, new = sys.argv[1:]
path = Path(file)
actual = path.read_text()
assert actual.count(old) == 1, "expected one real fault site"
path.write_text(actual.replace(old, new))
PY_EDIT
}
reject() {
    local relative=$1 old=$2 new=$3 theorem=$4
    mutate "$relative" "$old" "$new"
    lower "$out/negative" > negative.lean
    if lean -DwarningAsError=true negative.lean > negative.log 2>&1; then
        echo "Wrong egress unexpectedly proved: $relative" >&2
        exit 1
    fi
    # Ensure that the indicated property, not a parser error, was lost.
    grep -F "$theorem" negative.log | grep -F sorryAx
    cp -- "$root/$relative" "negative/$relative"
}
core=crates/qulomb-core/src
pauli="$core/simulator/runtime/pauli.rs"
cuda="$core/simulator/runtime/cuda/execution.rs"
general=$'kernels::launch_general_pauli_expectation_contributions(\n            &state.context,'
reject "$cuda" \
    "$general"$'\n            &state.buffers.real,\n            &state.buffers.imag,' \
    "$general"$'\n            &state.buffers.imag,\n            &state.buffers.real,' \
    PreparedGpuAction.launch_planes
grep -F 'cudaGeneralPlanes real imag = (real, imag)' negative.log
grep -F 'not definitionally equal' negative.log
grep -F 'def cudaGeneralPlanes' actual.lean negative.lean
cmp "$root/$cuda" "negative/$cuda"
lower "$out/negative" > restored.lean
cmp actual.lean restored.lean
mv restored.lean actual.lean
lean -DwarningAsError=true -o actual.olean actual.lean > restored.log
cmp proof.log restored.log
echo "Restored CUDA source, projection and strict Lean result match stock"
# Keep the directory distinct from the Mixed module on case-insensitive filesystems.
bash "$root/verification/cuda-schedule-source/verify.sh" "$out/cuda-mixed" --mixed-only
export LEAN_PATH="$out:$out/cuda-mixed:$out/cuda-mixed/baseline"
lean -DwarningAsError=true "$here/CudaCold.lean"
if [[ ${1-} == --cuda-cold-only ]]; then exit 0; fi

python3 -B "$here/extract.py" "$root" resource-probe > probe.rs
rustc --edition=2021 -D warnings probe.rs -o probe
./probe

reject "$cuda" \
    $'re_handle: &self.buffers.real,\n            im_handle: &self.buffers.imag,' \
    $'re_handle: &self.buffers.imag,\n            im_handle: &self.buffers.real,' \
    FoldedPauli.source_planes
reject "$core/simulator/metal/reduction.rs" \
    $'re_handle: &self.re_handle,\n            im_handle: &self.im_handle,\n            len: self.len,' \
    $'re_handle: &self.im_handle,\n            im_handle: &self.re_handle,\n            len: self.len,' \
    FoldedPauli.source_planes

# A valid lane with the wrong operand, and a valid slot with the wrong owner.
reject "$core/kernels/pauli_expectation/folded.rs" \
    '(a0 + a4)' '(a0 + a5)' FoldedPauli.source_eight
reject "$core/kernels/pauli_expectation/folded.rs" \
    $'select(row == 2, s2, s3)));\n        output[slot] = shared[0];' \
    $'select(row == 2, s3, s2)));\n        output[slot] = shared[0];' FoldedPauli.source_slots
reject "$core/kernels/pauli_expectation/folded.rs" \
    $'select(row == 2, s2, s3)));\n    output[slot] = data[base];' \
    $'select(row == 2, s3, s2)));\n    output[slot] = data[base];' FoldedPauli.source_serial_slots
reject "$core/kernels/pauli_expectation/folded.rs" \
    '(lane / m) * pitch' '(lane / m) * m' FoldedPauli.source_pitch
reject "$core/simulator/runtime/folded.rs" \
    '((phase as u32) << 30)' '((phase as u32) << 29)' FoldedPauli.source_mask

reject "$core/kernels/pauli_expectation/folded.rs" \
    'mask >> 30u32' 'mask >> 31u32' FoldedPauli.source_phase

# Preserve mask width, distinct indices and the caller's term count, but
# change both nonidentity terms on a two-qubit owner. The normalized
# source is still accepted; both parity and public value must notice.
reject "$pauli" \
    $'let bit = logical_qubit_mask(qubit)?;\n        if (mask & bit)' \
    $'let bit = logical_qubit_mask(qubit ^ 1)?;\n        if (mask & bit)' PreparedGpuZ.requested_parity
grep -F 'mappedBit Backend.metal q = q' negative.log
# Both are valid active operands: the extractor accepts the changed bytes
# into the model. The independent Pauli action rejects each without a device.
reject "$pauli" 'y_count += 1;' 'y_count += 3;' \
    PreparedGpuAction.same_action
reject "$core/kernels/pauli_expectation.rs" 'phase_im = sign;' 'phase_im = -sign;' \
    PreparedGpuAction.same_action
# Preserve type-valid bounds and launch counts, but make every left lane
# read the last upper slot. The normalized source passes custody; Lean
# must reject losing a basis contribution, not just an unknown signature.
reject "$core/kernels/pauli_expectation.rs" \
    'let right = ABSOLUTE_POS + stride;' \
    'let right = stride + (stride - 1);' PreparedGpuPauli.visits_all_leaves
reject "$core/kernels/pauli_expectation.rs" \
    'expectations[output_index] = contributions[0];' \
    'expectations[output_index + 1] = contributions[0];' PreparedEgress.public_preserves_complex_weights
reject "$core/simulator/metal/reduction.rs" \
    'let reduction = reduce(term)?;' \
    'let Ok(reduction) = reduce(term) else { continue; };' PreparedEgress.rejected_public_result
reject "$core/simulator/runtime/cuda/execution.rs" \
    'values.extend(values_readback.into_iter().map(f64::from));' \
    'values.extend(values_readback.into_iter().rev().map(f64::from));' PreparedEgress.public_preserves_complex_weights
reject "$pauli" \
    $'for term in terms {\n        if term.is_empty() && !allow_identity {' \
    $'for term in terms.iter().rev() {\n        if term.is_empty() && !allow_identity {' PreparedEgress.public_preserves_complex_weights
reject_source() {
    local relative=$1 section=${2:-'*'}
    if python3 -B "$here/extract.py" "$out/negative" > rejected-source.log 2>&1; then
        echo "Changed prepared source unexpectedly accepted: $relative" >&2
        exit 1
    fi
    grep -F "changed reviewed prepared egress: $relative:$section" rejected-source.log
    cp -- "$root/$relative" "negative/$relative"
}
# Each term's unit visits every amplitude for both precisions.
shared="$core/kernels/pauli_expectation.rs"
reject "$shared" 'while source < len {' 'while source < len.min(1usize) {' \
    RetainedCpuPauli.retains_complete_basis
reject "$shared" \
    'A::cast_from(re[target]) * transformed_re + A::cast_from(im[target]) * transformed_im' \
    'A::cast_from(re[target]) * transformed_re - A::cast_from(im[target]) * transformed_im' \
    PauliReduction.cpu_contraction
reject "$shared" 'select((bits & 1) == 0, 1.0, -1.0)' 'select((bits & 1) == 0, 1.0, 1.0)' \
    RetainedCpuPauli.retained_hit_exact
# A disabled original plus a second active implementation must fail custody.
for helper in pauli_contribution parity_sign_lanes; do
    python3 -B - "negative/$shared" "$helper" <<'PY_SHADOW'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
name = "fn " + sys.argv[2]
first = source.index("#[cube]\n" + name)
last = source.index("\n}", first) + 2
body = source[first:last]
active = body.replace(name, 'fn /* active */ ' + sys.argv[2], 1)
active = active.replace("transformed_re + A::cast_from", "transformed_re - A::cast_from")
active = active.replace("1.0, -1.0)", "1.0, 1.0)")
path.write_text(source[:first] + "#[cfg(any())]\n" + body + "\n\n" + active + source[last:])
PY_SHADOW
    reject_source "$shared" @active-module
done
mutate "$shared" '(next, correction + residual)' '(next, correction)'
reject_source "$shared" @active-module

state_file="$core/statevector.rs"
mutate "$state_file" 'StateVectorStorage::F64 { re, im } => StateVectorParts::F64 { re, im },' \
    'StateVectorStorage::F64 { re, im } => StateVectorParts::F64 { re: im, im: re },'
reject_source "$state_file"
sum_file="$core/simulator/reduction.rs"
mutate "$sum_file" 'self.sum + self.correction' 'self.sum'
reject_source "$sum_file"

alias_file=python/qulomb/_prepared_state.py
mutate "$alias_file" \
    'raise_public_native_error as _raise_public_native_error' \
    'native_error_code as _raise_public_native_error'
reject_source "$alias_file"

# A later definition can replace a genuine retained import.
export_file=python/qulomb_quri/__init__.py
printf '\n\ndef create_vector_estimator(*args, **kwargs):\n    return kwargs\n' >> "negative/$export_file"
reject_source "$export_file"
simulator_file=python/qulomb/simulator.py
cat >> "negative/$simulator_file" <<'PY_SHADOW'


class _PreparedState(_PreparedState):
    def _general_pauli_expectations(self, terms):
        values, *metrics = super()._general_pauli_expectations(terms)
        return tuple(reversed(values)), *metrics
PY_SHADOW
reject_source "$simulator_file"
