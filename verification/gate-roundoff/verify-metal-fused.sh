#!/usr/bin/env bash
set -euo pipefail
umask 077

(($# == 2)) || { echo "usage: $0 FUSED_ARCHIVE_ROOT NEW_OUTPUT" >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
verification="$root/verification"
pair="$verification/gpu-pair-source"
archive=$(cd -- "$1" && pwd)
mkdir -- "$2"
out=$(cd -- "$2" && pwd)
: "${LEAN_PATH:?Use the pinned Mathlib environment}"
export LEAN_PATH="$out:$LEAN_PATH"
export PYTHONPATH="$pair:$verification/noise-source"
export LEAN_NUM_THREADS=1
lean --version | tee "$out/lean-version.txt"
grep -q '^Lean (version 4.36.0,' "$out/lean-version.txt"
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"

captures=()
for entry in fused wide; do
  manifest="$pair/fused_capture.sha256"
  [[ "$entry" != wide ]] || manifest="$pair/fused_wide_capture.sha256"
  (cd "$archive/$entry"; sha256sum -c "$manifest") | tee "$out/$entry.log"
  while read -r _ name; do
    [[ "$name" != *.msl ]] || captures+=("$archive/$entry/$name")
  done < "$manifest"
done
(("${#captures[@]}" == 5))

# Existing whole-file custody covers the active Metal and CubeCL modules.
# The fusion module declaration also must remain active, not just the leaf.
python3 -B "$verification/check_capture_source.py" "$root" \
  "$verification/metal-sequence/claim-source.sha256"
awk '$2 == "crates/qulomb-core/src/simulator/fusion.rs" ||
     $2 == "crates/qulomb-core/src/simulator/fusion/assembly.rs" { n++; print }
  END { if (n != 2) exit 1 }' "$here/fusion-assembly-source.sha256" > "$out/fusion-module.sha256"
python3 -B "$verification/check_capture_source.py" "$root" "$out/fusion-module.sha256"
python3 -B - "$root" "$out" "${captures[@]}" <<'PY'
import sys
from pathlib import Path
from runpy import run_path

from check_host import _body, _fused_abi

root, out, *captures = map(Path, sys.argv[1:])
for capture in captures:
    _fused_abi(root, capture.with_suffix(".metadata.txt"))
assembler = _body(root / "crates/qulomb-core/src", "simulator/metal/dispatch.rs",
                  "launch_fused_single_qubit_chunk")
ordered_slots = (
    "for(index,target_matrix)intarget_matrices.iter().enumerate(){"
    "target_lanes[index]=logical_usize_lanes(target_matrix.target);"
    "matrix_entries[index]=target_matrix.matrix.kernel_entries();}"
)
if assembler.count(ordered_slots) != 1:
    raise ValueError("changed descriptor order or split target/matrix packing")
sequence = root / "verification/metal-sequence"
metal = run_path(str(sequence / "check.py"))
if metal["receipt"]() != (sequence / "host.sha256").read_text():
    raise ValueError("changed selected Metal sequence")
fused = metal["_functions"](metal["DISPATCH"], metal["CHUNKS"])
(out / "ActualMetalSchedule.lean").write_text(
    metal["_lower_pairs"](fused, metal["_unitary_tail"]())
)
core = root / "crates/qulomb-core/src"
accessor = _body(core, "simulator/fusion/assembly.rs", "target_matrices")
coordinator = _body(core, "simulator/metal/dispatch.rs", "launch_cost_bounded_single_qubit_run")
caller = _body(core, "simulator/metal/execution.rs", "execute_plan_to_device_with_lifecycle_and_allocation")
chunk_loop = (
    "lettarget_matrices=run.target_matrices();"
    "iftarget_matrices.is_empty(){returnOk(0);}"
    "forchunkintarget_matrices.chunks(MAX_FUSED_TARGETS_PER_DISPATCH){"
    "iflet[target_matrix]=chunk{"
    "launch_single_qubit(client,re_handle,im_handle,len,"
    "target_matrix.target,target_matrix.matrix,)?;}else{"
)
fused_tail = (
    "launch_fused_single_qubit_chunk(client,re_handle,im_handle,scratch_re,scratch_im,len,chunk,)?;"
    "std::mem::swap(re_handle,scratch_re);std::mem::swap(im_handle,scratch_im);"
)
caller_run = (
    "LoweredOperation::FusedSingleQubitRun(run)=>{"
    "letdispatches=launch_cost_bounded_single_qubit_run("
    "&client,&mutre_handle,&mutim_handle,len,run,&mutfused_scratch,)?;"
)
if (
    accessor.partition("{")[2] != "&self.target_matrices}"
    or coordinator.count(chunk_loop) != 1
    or coordinator.count(fused_tail) != 1
    or caller.count(caller_run) != 1
):
    raise ValueError("changed Metal assembled-run borrow, current pair or typed launch propagation")
width = int(metal["_chunk_limit"]().split("=")[1].removesuffix(";"))
(out / "ActualMetalFusedOrder.lean").write_text(f"""import MetalSchedule
namespace ActualMetalFusedOrder
def width : Nat := {width}
def inputBank (banks : MetalSchedule.Banks H) : H := banks.active
end ActualMetalFusedOrder
""")
PY

cd "$out"
cp "$verification/pair-index/PairIndex.lean" .
cp "$pair/"{PairGeometry,U32Geometry,FusedModel,FusedWide}.lean .
cp "$verification/metal-sequence/Schedule.lean" MetalSchedule.lean
cp "$here/"{GateRoundoff,MetalFusedRoundoff,MetalFusedCommit}.lean .
for mod in PairIndex PairGeometry U32Geometry FusedModel FusedWide ActualMetalSchedule \
  MetalSchedule GateRoundoff MetalFusedRoundoff MetalFusedCommit ActualMetalFusedOrder; do
  lean -DwarningAsError=true -o "$mod.olean" "$mod.lean" | tee "$mod.log"
done
cp "$here/MetalFusedOrder.lean" .
lean -DwarningAsError=true MetalFusedOrder.lean | tee MetalFusedOrder.log
assemble() {
  printf 'import MetalFusedCommit\nimport Lean.Util.CollectAxioms\n'
  python3 -B "$pair/fused_msl.py" "$1" --metadata "$2"
  cat "$here/MetalFusedCommitCheck.lean"
}
for shader in "${captures[@]}"; do
  name=$(basename -- "$shader" .msl)
  assemble "$shader" "${shader%.msl}.metadata.txt" > "$name.lean"
  lean -DwarningAsError=true "$name.lean" | tee "$name.proof.log"
done

# Change only the two off-diagonal complex slots of the last target (same
# operation count, addresses and owners in an actual captured 4-target MSL).
control="$archive/wide/fused-4t-16c-32x4x1"
python3 -B - "$control.msl" <<'PY' > wrong-slot.msl
import re
import sys
from pathlib import Path

swaps = {26: 28, 27: 29, 28: 26, 29: 27}
text, replaced = re.subn(
    r"scalars_f32\[(2[6-9])\]",
    lambda match: f"scalars_f32[{swaps[int(match[1])]}]",
    Path(sys.argv[1]).read_text(),
)
if replaced != 4:
    raise ValueError("missing unique coefficient-slot controls")
print(text, end="")
PY
assemble wrong-slot.msl "$control.metadata.txt" > wrong-slot.lean
if lean -DwarningAsError=true wrong-slot.lean > wrong-slot.proof.log 2>&1; then
  echo "wrong fused complex slots passed Lean" >&2
  exit 1
fi
grep -F 'observedSlots = abiAtlas observedTargets' wrong-slot.proof.log
name=fused-4t-16c-32x4x1
assemble "$control.msl" "$control.metadata.txt" > restored.lean
cmp "$name.lean" restored.lean
lean -DwarningAsError=true restored.lean | tee restored.proof.log
cmp "$name.proof.log" restored.proof.log
