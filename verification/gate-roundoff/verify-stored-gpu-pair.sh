#!/usr/bin/env bash
set -euo pipefail
umask 077

(($# == 2)) || { echo "usage: $0 PAIR_CAPTURE_DIR NEW_OUTPUT" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
verification="$root/verification"
pair="$verification/gpu-pair-source"
input=$(cd -- "$1" && pwd)
mkdir -- "$2"
out=$(cd -- "$2" && pwd)
: "${LEAN_PATH:?Use the pinned Mathlib environment}"
export LEAN_PATH="$out:$LEAN_PATH"
export PYTHONPATH="$pair:$verification/noise-source:$verification/cuda-schedule-source:$here"
export LEAN_NUM_THREADS=1
lean --version | tee "$out/lean-version.txt"
grep -q '^Lean (version 4.36.0,' "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"
(cd "$input"; sha256sum -c "$pair/capture.sha256") | tee "$out/capture.log"
python3 -B "$pair/check_host.py" "$root" "$input/cuda-single-pair.metadata.txt" \
  "$input/named-single-pair.metadata.txt" "$input/typed-single-pair.metadata.txt"
# Reuse the active module/root receipts; a dead same-name function is not
# a substitute for the actual Metal/CUDA caller or the compiled kernel.
python3 -B "$verification/check_capture_source.py" "$root" \
  "$verification/metal-sequence/claim-source.sha256"
awk '
  $2 == "crates/qulomb-core/src/simulator/runtime.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime/cuda.rs" ||
  $2 == "crates/qulomb-core/src/simulator/runtime/cuda/execution.rs" {
    if (++count[$2] != 1) exit 1
    found++; print
  }
  END { if (found != 3) exit 1 }
' "$verification/raw-gpu-geometry/admission.sha256" > "$out/cuda-active.sha256"
python3 -B "$verification/check_capture_source.py" "$root" "$out/cuda-active.sha256"
python3 -B "$here/lower_stored_gpu_pair.py" "$root" "$input" "$out"
# The checked descriptor projection does not by itself rule out a disabled
# definition or another active module. Verify the two existing full-file rows.
awk '
  $2 == "crates/qulomb-core/src/simulator/fusion.rs" ||
  $2 == "crates/qulomb-core/src/simulator/fusion/assembly.rs" {
    if (++count[$2] != 1) exit 1
    found++; print
  }
  END { if (found != 2) exit 1 }
' "$here/fusion-assembly-source.sha256" > "$out/descriptor-active.sha256"
python3 -B "$verification/check_capture_source.py" "$root" "$out/descriptor-active.sha256"
bash "$verification/cuda-schedule-source/verify.sh" "$out/mixed" --mixed-only
export LEAN_PATH="$out/mixed:$out/mixed/baseline:$LEAN_PATH"
cd "$out"
cp "$here/"{GateRoundoff,GpuStoredPair,GpuStoredPairCheck,GpuStoredPairEndpoint}.lean .
cp "$verification/metal-sequence/Schedule.lean" MetalSchedule.lean
cmp NativeCuda.lean mixed/baseline/NativeCuda.lean
for mod in GateRoundoff GpuStoredPair ActualStoredGpuPair ActualMetalSchedule MetalSchedule; do
  lean -DwarningAsError=true -o "$mod.olean" "$mod.lean" | tee "$mod.log"
done
lean -DwarningAsError=true -o GpuStoredPairCheck.olean GpuStoredPairCheck.lean | tee endpoints.log
lean -DwarningAsError=true GpuStoredPairEndpoint.lean | tee assembled-endpoint.log

# Change just one live signed term, keeping the pair addresses, buffers,
# types, and four-instruction shape. This is an isolated mutated capture,
# not a regenerated kernel or evidence about a physical device.
mkdir negative
python3 -B - "$input" "$out" "$root" <<'PY'
import sys
from pathlib import Path
from lower_stored_gpu_pair import lower_dispatch, lower_pair

capture, out, root = map(Path, sys.argv[1:])
cuda = (capture / "cuda-single-pair.ptx").read_text()
metal = (capture / "named-single-pair.msl").read_text()
old = "fma.rn.f32 \t%r38, %r37, %r32, %r36;"
new = "fma.rn.f32 \t%r38, %r17, %r32, %r36;"
if cuda.count(old) != 1:
    raise ValueError("missing unique live signed coefficient")
mutant = cuda.replace(old, new)
(out / "negative/cuda-single-pair.ptx").write_text(mutant)
(out / "negative/ActualStoredGpuPair.lean").write_text(lower_pair(mutant, metal, lower_dispatch(root)))
PY
(
  cd negative
  export LEAN_PATH="$PWD:$LEAN_PATH"
  lean -DwarningAsError=true -o ActualStoredGpuPair.olean ActualStoredGpuPair.lean
  if lean -DwarningAsError=true ../GpuStoredPairCheck.lean > wrong-phase.log 2>&1; then
    echo "incorrect live coefficient sign passed the typed endpoint" >&2
    exit 1
  fi
  grep -q 'unsolved goals' wrong-phase.log
  echo "same-address, same-store signed coefficient mutant rejected by Lean"
)
lean -DwarningAsError=true GpuStoredPairCheck.lean | tee restored.log
cmp endpoints.log restored.log
lean -DwarningAsError=true GpuStoredPairEndpoint.lean | tee restored-assembled.log
cmp assembled-endpoint.log restored-assembled.log
