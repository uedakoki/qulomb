#!/usr/bin/env bash
# Verify the density output boundary without running a GPU or rebuilding a wheel.
set -euo pipefail
[[ $# == 1 || $# == 2 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
[[ "$(lean --version)" == 'Lean (version 4.36.0,'* ]]
: "${LEAN_PATH:?Set LEAN_PATH to the reviewed Mathlib packages used by noise-source}"
dependencies=$LEAN_PATH
out=$1
mkdir "$out"
out=$(cd "$out" && pwd)
git -C "$root" show -s --format='%H %T %P' > "$out/source.txt"

# Check the same public factory composition in either mode. Its focused
# entry needs only the existing source projections and pinned Lean.
measurement="$root/verification/measurement-source"
python3 -B "$here/lower_density_factory.py" "$root" "$out" | tee "$out/factory-source.log"
python3 -B "$measurement/extract_terminal_routes.py" "$root/python/qulomb_quri" \
    "$root/crates/qulomb-core/src/simulator/cpu/sampling.rs" > "$out/TerminalRouteSource.lean"
python3 -B "$measurement/extract_terminal_payload.py" "$root" > "$out/TerminalPayloadSource.lean"
cp "$measurement/"{TerminalRoutes,TerminalPayload}.lean "$out/"
cp "$here/"{GpuDensityObservable,DensityFactory}.lean "$out/"
(
    cd "$out"
    scope="$out:$dependencies"
    for module in ActualDensityFactory TerminalRouteSource TerminalRoutes TerminalPayloadSource \
        TerminalPayload GpuDensityObservable; do
        LEAN_PATH="$scope" lean -DwarningAsError=true -o "$module.olean" "$module.lean"
    done
    LEAN_PATH="$scope" lean -DwarningAsError=true DensityFactory.lean
) | tee "$out/factory-lean.log"
# Each recognized Rust change compiles its own generated module and then
# fails the same typed public route, with no product-source edit or repin.
check_negative() (
    local name=$1 artifact=$2 expected=$3
    mkdir "$out/$name"
    cp "$out/$artifact" "$out/$name/ActualDensityFactory.lean"
    cp "$out/DensityFactory.lean" "$out/$name/"
    cd "$out/$name"
    local scope="$PWD:$out:$dependencies"
    LEAN_PATH="$scope" lean -DwarningAsError=true -o ActualDensityFactory.olean ActualDensityFactory.lean
    local status=0
    LEAN_PATH="$scope" lean -DwarningAsError=true DensityFactory.lean > refusal.log 2>&1 || status=$?
    printf '%s\n' "$status" > refusal.status
    [[ "$status" == 1 ]]
    grep -F "$expected" refusal.log
)
{
    check_negative wrong-owner WrongDensityFactory.lean '⊢ owners[0]? = some owner'
    check_negative wrong-initial WrongInitialPlanes.lean 'DensityFactory.same_borrowed_planes: unexpected axioms'
    check_negative reset-density-rng WrongDensityRng.lean 'ActualDensityFactory.sourceRetainsRng'
} | tee "$out/factory-negative.log"
if [[ ${2:-} == --factory-only ]]; then exit 0; fi

check_cpu_history() {
    # The existing active CPU density/trajectory guards and the terminal
    # key/weight projection supply both source routes. No Charon required.
    awk '$2 == "crates/qulomb-core/src/simulator/density.rs" || $2 == "crates/qulomb-core/src/simulator/density/cube.rs"' \
        "$here/thermal_native.sha256" > "$out/history-cpu-sources.sha256"
    awk '$2 == "crates/qulomb-core/src/simulator/trajectory.rs" || $2 == "crates/qulomb-core/src/simulator/trajectory/cpu.rs"' \
        "$here/trajectory-state-live.sha256" >> "$out/history-cpu-sources.sha256"
    [[ $(wc -l < "$out/history-cpu-sources.sha256") == 4 ]]
    (cd "$root"; sha256sum --strict --check "$out/history-cpu-sources.sha256")
    python3 -B "$here/lower_cpu_trajectory.py" "$root/crates/qulomb-core/src/simulator/trajectory.rs" \
        > "$out/NativeCpuTrajectory.lean"
    python3 -B "$here/lower_cpu_history.py" "$root" "$out"
    python3 -B "$here/extract.py" "$root/python/qulomb_quri/_density_noise.py" > "$out/Schedule.lean"
    cp "$root/verification/pair-index/Measurement.lean" "$out/"
    cp "$here/"{Kraus,DensityTrajectoryLaw,CpuDensityHistory}.lean "$out/"
    (
        cd "$out"
        local scope="$out:$dependencies"
        for unit in NativeCpuTrajectory NativeCpuHistoryRoute Schedule Measurement \
            Kraus DensityTrajectoryLaw CpuDensityHistory; do
            LEAN_PATH="$scope" lean -DwarningAsError=true -o "$unit.olean" "$unit.lean"
        done
        mkdir wrong-history
        cp WrongCpuHistoryRoute.lean wrong-history/NativeCpuHistoryRoute.lean
        (
            cd wrong-history
            local wrong_scope="$PWD:$scope"
            LEAN_PATH="$wrong_scope" lean -DwarningAsError=true -o NativeCpuHistoryRoute.olean NativeCpuHistoryRoute.lean
            local status=0
            LEAN_PATH="$wrong_scope" lean -DwarningAsError=true "$out/CpuDensityHistory.lean" > refusal.log 2>&1 || status=$?
            printf '%s\n' "$status" > refusal.status
            [[ $status == 1 ]]
            grep -F 'returned Precision.f32 live spare = live' refusal.log
        )
        LEAN_PATH="$scope" lean -DwarningAsError=true CpuDensityHistory.lean > history-restored.log
    ) | tee "$out/cpu-history.log"
}

if [[ ${2:-} == --cpu-history-only ]]; then
    check_cpu_history
    exit 0
fi
# The density entry's live module can rebind the materializer after the
# reviewed named functions. Reuse its whole-file receipt on this route.
(cd "$root"
    awk '$2 == "python/qulomb_quri/density.py" { print; n++ }
         END { if (n != 1) exit 1 }' "$here/thermal_native.sha256" |
        sha256sum --strict --check
) | tee "$out/density-active-source.log"
# The existing proof already checks the host cap, shared validator and terminal helpers.
bash "$root/verification/measurement-source/check_terminal_payload.sh" | tee "$out/shared.log"
python3 -B "$here/density_sampler_probe.py" "$root" "$out" | tee "$out/source.log"
lean -DwarningAsError=true "$here/DensitySampler.lean" | tee "$out/lean.log"
if grep -q sorryAx "$out/lean.log"; then
    echo 'unexpected sorryAx' >&2
    exit 1
fi
# Reuse the existing exact address/plane/ordered arithmetic proof, including
# its semantic negatives and (when present) authenticated original captures.
bash "$here/check_gpu_density.sh" "$out/native-diagonal" "${@:2}" | tee "$out/native-diagonal.log"

# Compare the already guarded public boundaries using the existing projectors.
python3 -B "$here/check_quri_trajectory_bridge.py" "$out/trajectory" | tee "$out/trajectory.log"
check_cpu_history
cp "$here/DensityTrajectoryCheck.lean" "$out/"
(
    cd "$out"
    LEAN_PATH="$out:$out/trajectory:$dependencies" lean -DwarningAsError=true DensityTrajectoryCheck.lean
) | tee "$out/density-trajectory.log"
