#!/usr/bin/env bash
# Focused source and proof checks. No device execution.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
mkdir "${1:?Specify a new output directory}"
out=$(cd "$1" && pwd)
(cd "$root" && bash "$here/check_trajectory_terminal.sh" "$out/terminal")
python3 -B "$here/check_quri_trajectory_bridge.py" "$out/bridge"
export LEAN_PATH="$out:$out/terminal:$out/bridge:$LEAN_PATH"
python3 -B "$here/lower_trajectory_commit.py" > "$out/NativeCommit.lean"
cp "$here/"{Kraus,GpuDensityExecution,TrajectorySpec,TrajectoryBatch,CpuShotController,GpuTrajectorySeeded,GpuShotRestore,TrajectoryController}.lean "$out/"
cd "$out"
python3 -B "$here/lower_trajectory_controller.py"
for module in NativeCommit Kraus GpuDensityExecution TrajectorySpec CpuShotController GpuTrajectorySeeded \
    NativeShotRestore GpuShotRestore NativeController TrajectoryController; do
    lean -DwarningAsError=true -o "$module.olean" "$module.lean"
done
lean -DwarningAsError=true TrajectoryBatch.lean

src="$root/crates/qulomb-core/src/simulator"
# Each source mutation must still lower and typecheck. Only the corresponding
# Lean theorem may reject the changed operand.
reject_controller() (
    mkdir -p "$1"/{cpu,metal,runtime/cuda,trajectory}
    cd "$1"
    for file in trajectory.rs trajectory/cpu.rs cpu/sampling.rs metal/trajectory.rs runtime/cuda/trajectory.rs; do
        cp "$src/$file" "$file"
    done
    sed "$3" "$src/$2" > "$2"
    PYTHONPATH="$here" python3 -B -c '
from pathlib import Path
from lower_trajectory_controller import lower
print(lower(Path.cwd()))' > NativeController.lean
    LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true -o NativeController.olean NativeController.lean
    if LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true ../TrajectoryController.lean > negative.log 2>&1; then
        echo "accepted $1" >&2
        exit 1
    fi
    if grep -Eq 'timeout|unknown module|maximum recursion depth' negative.log; then exit 1; fi
    grep -Fq "$4" negative.log
)
reject_controller reset trajectory.rs 's/im.copy_from_slice(source_im)/im.copy_from_slice(source_re)/' 'case cpu32'
reject_controller increment trajectory.rs \
    '/^pub(super) fn increment_gpu_count(/,/^}/s/checked_add(1)/checked_add(2)/' 'cuda'
grep -Fq 'metal' increment/negative.log
reject_controller nonce cpu/sampling.rs 's/0x9e37_79b9_7f4a_7c15/0x9e37_79b9_7f4a_7c16/' 'nonceIncrement = 11400714819323198485'
echo "PASS stale reset, wrong increment and wrong nonce rejected"

# Drop the CPU state swap before projection. The generated module must
# still compile, and the pair theorem itself must fail.
mkdir -p stale/{metal,runtime/cuda,trajectory}
cp "$src/metal/trajectory.rs" stale/metal/
cp "$src/runtime/cuda/trajectory.rs" stale/runtime/cuda/
sed 's/std::mem::swap(\&mut self.state, \&mut self.scratch);//' "$src/trajectory/cpu.rs" > stale/trajectory/cpu.rs
cd stale
PYTHONPATH="$here" python3 -B -c 'from lower_trajectory_commit import Path, project; print(project(Path.cwd()))' > NativeCommit.lean
export LEAN_PATH="$PWD:$LEAN_PATH"
lean -DwarningAsError=true -o NativeCommit.olean NativeCommit.lean
if lean -DwarningAsError=true ../TrajectoryBatch.lean > negative.log 2>&1; then
    echo 'stale CPU plane accepted' >&2
    exit 1
fi
grep -q "live Backend.cpu32 old fresh" negative.log
grep -q "live Backend.cpu64 old fresh" negative.log
echo "PASS trajectory batch and stale CPU plane rejection"
