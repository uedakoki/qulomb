#!/usr/bin/env bash
# Short replay: the current checked sources, no GPU, compiler capture or NumPy build.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ $# == 0 || ($# == 1 &&
    ($1 == --concurrent || $1 == --parametric-concurrent || $1 == --sampling-estimator)) ]] || {
    echo "usage: $0 [--concurrent|--parametric-concurrent|--sampling-estimator]" >&2
    exit 2
}
terminal_args=()
if [[ $# == 1 ]]; then terminal_args=(--concurrent); fi
out=$(mktemp -d "${TMPDIR:-/tmp}/qulomb-terminal-payload.XXXXXXXX")
trap 'rm -r -- "$out"' EXIT
lean --version | grep -F 'Lean (version 4.36.0,'
python3 -B "$here/extract_terminal_routes.py" "$root/python/qulomb_quri" \
    "$root/crates/qulomb-core/src/simulator/cpu/sampling.rs" > "$out/TerminalRouteSource.lean"
python3 -B "$here/extract_terminal_payload.py" "$root" "${terminal_args[@]}" > "$out/TerminalPayloadSource.lean"
cp "$here/TerminalRoutes.lean" "$here/TerminalPayload.lean" "$out/"
cd "$out"
export LEAN_PATH="$out"
for file in TerminalRouteSource TerminalRoutes TerminalPayloadSource; do
    lean -DwarningAsError=true -o "$file.olean" "$file.lean"
done
lean -DwarningAsError=true TerminalPayload.lean | tee proof.log
for property in source_born_terms normalize_unit standard_public ideal_public ideal_expected_mass \
    malformed_has_no_rows metal_readback_keeps_public_basis NativeIdeal.same_basis \
    NativeIdeal.native_order NativeIdeal.host_order NativeIdeal.accepted NativeIdeal.native_reject \
    NativeIdeal.host_reject NativeIdeal.public_alignment NativeIdeal.public_keys; do
    grep -Fq "TerminalPayload.$property" proof.log
done
if grep -Fq 'sorryAx' proof.log; then
    exit 1
fi
if [[ $# == 1 ]]; then
    cp "$here/ConcurrentSampler.lean" "$out/"
    if [[ $1 == --concurrent ]]; then
        lean -DwarningAsError=true ConcurrentSampler.lean
    elif [[ $1 == --sampling-estimator ]]; then
        pair="$root/verification/pair-index"
        lean -DwarningAsError=true -o ConcurrentSampler.olean ConcurrentSampler.lean
        { cat "$pair/ScalarAngle.lean"; bash "$here/../quri-proof/python" -B "$pair/extract_estimator_helpers.py"
          cat "$pair/EstimatorHelpers.lean"; } > EstimatorHelperSource.lean
        lean -DwarningAsError=true -o EstimatorHelperSource.olean EstimatorHelperSource.lean
        cp "$pair/SamplingEstimator.lean" "$out/"
        bash "$here/../quri-proof/python" -B "$pair/extract_sampling_estimator.py" > ActualSamplingEstimator.lean
        lean -DwarningAsError=true -o ActualSamplingEstimator.olean ActualSamplingEstimator.lean
        lean -DwarningAsError=true SamplingEstimator.lean
        mkdir divided
        bash "$here/../quri-proof/python" -B "$pair/extract_sampling_estimator.py" --divide-budget \
            > divided/ActualSamplingEstimator.lean
        (cd divided; lean -DwarningAsError=true -o ActualSamplingEstimator.olean ActualSamplingEstimator.lean)
        if LEAN_PATH="$out/divided:$out" lean -DwarningAsError=true SamplingEstimator.lean \
            > divided.log 2>&1; then
            echo "divided sampling budget unexpectedly satisfied the same-budget contract" >&2
            exit 1
        fi
        grep -F 'sourceEstimateBudget total = total' divided.log
        grep -F 'SamplingEstimator.same_configured_budget' divided.log | grep -F sorryAx
    else
        lean -DwarningAsError=true -o ConcurrentSampler.olean ConcurrentSampler.lean
        cp "$here/ParametricConcurrentSampler.lean" "$out/"
        bash "$here/../quri-proof/python" -B "$here/extract_terminal_payload.py" "$root" --parametric-concurrent \
            > ParametricSamplerSource.lean
        lean -DwarningAsError=true -o ParametricSamplerSource.olean ParametricSamplerSource.lean
        lean -DwarningAsError=true ParametricConcurrentSampler.lean
        # Exact upstream source alternates, not edits to the installed distribution.
        bash "$here/../quri-proof/python" -B - "$here" "$out" <<'PY_PARAMETRIC'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from extract_terminal_payload import _locked_quri_sampling, _quri_parametric_projection

source = _locked_quri_sampling()
for kind, suffix in (("circuit", ""), ("state", "_state")):
    name = f"{kind}_shot_tuples"
    start = f"{name} = [".encode()
    end = f"]\n        return concurrent{suffix}_sampler({name})".encode()
    assert source.count(start) == source.count(end) == 1
    alternate = source.replace(start, start[:-1] + b"(").replace(end, b")" + end[1:])
    child = Path(sys.argv[2]) / kind
    child.mkdir()
    (child / "ParametricSamplerSource.lean").write_text(
        "import Std\n\n" + _quri_parametric_projection(alternate)
    )
PY_PARAMETRIC
        for variant in circuit state; do
            (cd "$variant"; lean -DwarningAsError=true -o ParametricSamplerSource.olean \
                ParametricSamplerSource.lean)
            if LEAN_PATH="$out/$variant:$out" lean -DwarningAsError=true ParametricConcurrentSampler.lean \
                > "$variant.log" 2>&1; then
                echo "QURI $variant streaming bind unexpectedly satisfied complete-before-call" >&2
                exit 1
            fi
            grep -F "quriParametricPrebind" "$variant.log"
            grep -F "complete_then_call" "$variant.log" | grep -F sorryAx
        done
    fi
fi

# A real shared kernel with the same grammar but the wrong imaginary term
# must still lower, and then fail the independent exact Born property.
mkdir "$out/negative"
while read -r _ relative _; do
    [[ "$relative" = */* ]] || continue
    target="$out/negative/$relative"
    mkdir -p -- "$(dirname -- "$target")"
    cp -- "$root/$relative" "$target"
done < <(grep -Ev '^(#|$)' "$here/terminal_payload_source.sha256")
mkdir -p "$out/negative/python/qulomb_quri"
cp -- "$root/python/qulomb_quri/sampler.py" "$out/negative/python/qulomb_quri/"
reject() {
    local file=$1 old=$2 new=$3 diagnostic=$4
    local target="$out/negative/$file"
    python3 -B - "$target" "$old" "$new" <<'PY_EDIT'
import sys
from pathlib import Path

target, old, new = sys.argv[1:]
path = Path(target)
text = path.read_text(encoding="utf-8")
assert text.count(old) == 1, "expected one actual fault site"
path.write_text(text.replace(old, new), encoding="utf-8")
PY_EDIT
    python3 -B "$here/extract_terminal_payload.py" "$out/negative" > negative/TerminalPayloadSource.lean
    (cd negative; lean -DwarningAsError=true -o TerminalPayloadSource.olean TerminalPayloadSource.lean)
    if LEAN_PATH="$out/negative:$out" lean -DwarningAsError=true TerminalPayload.lean > negative.log 2>&1; then
        echo "Wrong terminal source unexpectedly proved: $file" >&2
        exit 1
    fi
    grep -F "$diagnostic" negative.log
    cp -- "$root/$file" "$target"
}
reject crates/qulomb-core/src/kernels/measurement.rs \
    $'    re * re + im * im\n}' \
    $'    re * re - im * im\n}' \
    'terminalDevice32Born real imag = born real imag'
reject crates/qulomb-core/src/simulator/metal/readback.rs 'copied.extend_from_slice(values);' \
    $'copied.extend_from_slice(values);\n    copied.reverse();' 'terminalMetalReadback payload'

reject crates/qulomb-core/src/kernels/sampler.rs \
    'let imag = im[ABSOLUTE_POS];' 'let imag = im[len - 1 - ABSOLUTE_POS];' \
    'terminalIdealStore (terminalIdealPlanes ∘ state) scale i = (i, weight (state i) scale)'
grep -F 'NativeIdeal.same_basis' negative.log | grep -F sorryAx > /dev/null

# The public export is part of the selected route, even when the definitions
# and generated arithmetic stay unchanged.
cat >> "$out/negative/python/qulomb_quri/__init__.py" <<'PY_EXPORT'
def _alternate_standard_sampler(*, device, seed=None, precision="f32"):
    return create_vector_ideal_sampler(device=device, precision=precision)

create_vector_sampler = _alternate_standard_sampler
PY_EXPORT
if python3 -B "$here/extract_terminal_payload.py" "$out/negative" \
    > negative/public-export.lean 2> negative/public-export.log; then
    echo "A shadowed public terminal export unexpectedly passed" >&2
    exit 1
fi
grep -F 'changed reviewed terminal payload: python/qulomb_quri/__init__.py:*' \
    negative/public-export.log
test ! -s negative/public-export.lean
