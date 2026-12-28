#!/usr/bin/env bash
set -euo pipefail
umask 077
if (($# < 1)); then
    echo "usage: $0 NEW_OUTPUT [--pair PATH --fused PATH --cuda-wide PATH --metal-wide PATH --diagonal PATH]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
: "${LEAN_PATH:?Set LEAN_PATH to the existing reviewed Mathlib build}"
out=$1
shift
mkdir -- "$out"
out=$(cd -- "$out" && pwd)
lean --version | tee "$out/lean-version.txt"
grep -q '^Lean (version 4\.36\.0,' "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
export PYTHONPATH="$root/verification/gpu-pair-source:$root/verification/noise-source"
python3 -B "$here/check.py" "$root" "$@" | tee "$out/bindings.log"
lean -DwarningAsError=true "$here/GateRoundoff.lean" | tee "$out/lean.log"
for theorem in ofEnvelope serial_sum_bound row_bound fusedRow_bound phase_bound phaseFused_bound assembly_bound stored_schedule checked_schedule; do
    grep -Fxq "'GateRoundoff.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$out/lean.log"
done
if grep -q sorryAx "$out/lean.log"; then
    echo "unexpected Lean axiom" >&2
    exit 1
fi

# Require each mutation to change exactly its own source record.
python3 -B - "$here" "$root" <<'PY' | tee "$out/rust-mutant.log"
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

stage, root = map(Path, sys.argv[1:])
sys.path.insert(0, str(stage))
from check import RUST, bindings, extract

def reject(file, function, before, after):
    site = "crates/qulomb-core/src/" + file
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        for path in (*RUST, "python/qulomb/simulator.py"):
            dest = scratch / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = (root / path).read_text()
            if path == site:
                body = raw if function == "Amplitude::f64" else extract(raw, function)
                if body.count(before) != 1:
                    raise ValueError(f"ambiguous mutation: {before}")
                raw = raw.replace(body, body.replace(before, after))
            dest.write_text(raw)
        orig = (stage / "source.sha256").read_text().splitlines()
        observed = bindings(scratch).splitlines()
        changed = [a.split("  ")[1] for a, b in zip(orig, observed, strict=True) if a != b]
        if changed != [site + ":" + function]:
            raise ValueError(f"wrong exact-body mutation delta: {changed}")
        print(f"rejected {function} mutation: {before!r} -> {after!r}")

reject("kernels/single_qubit.rs", "apply_single_qubit_kernel",
       "- fma(m01_im, a1_im,", "- fma(m01_im, a1_re,")
reject("simulator/cpu/kernels.rs", "Amplitude::f64",
       "fn coefficient(value: f64) -> Self {\n        value\n", "fn coefficient(value: f64) -> Self {\n        value as f32 as f64\n")
reject("simulator/runtime/cuda/kernels.rs", "launch_single_qubit",
       "buffers.real.clone()", "buffers.imag.clone()")
PY
