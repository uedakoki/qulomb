#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage="$PWD/verification/quri-noise"
noise="$PWD/verification/noise-source"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export PYTHONPATH="$noise:$PWD/verification/measurement-source:$PWD/verification/pair-index"
python3 -B "$noise/extract.py" python/qulomb_quri/_density_noise.py > "$out/Schedule.lean"
python3 -B "$stage/check.py" "$out"
python3 -B "$stage/density.py" "$out"
cp "$noise/Kraus.lean" "$stage/PublicNoise.lean" "$stage/Density.lean" "$out/"
cd "$out"
export LEAN_PATH="$out"
for mod in Schedule NoiseAdmission Kraus NativeCpuTrajectory PublicNoise DensityGuard Density; do
    lean -DwarningAsError=true -o "$mod.olean" "$mod.lean"
done
reject_density() {
    local mutation=$1 theorem=$2
    lean -DwarningAsError=true -o "$mutation.olean" "$mutation.lean"
    sed "s/^import DensityGuard$/import $mutation/" Density.lean > BadDensity.lean
    if lean BadDensity.lean > BadDensity.log 2>&1; then
        echo "$mutation escaped the proof" >&2
        exit 1
    fi
    grep -F "unexpected axiom sorryAx in PublicNoise.$theorem" BadDensity.log >/dev/null
}
reject_density BadGuard consumes_plan
reject_density StalePlane published_plane
reject_density ReversedTargets channel_input
# A zero mass must not become the fallback after the last positive row.
sed 's/if p.positive w then some i else last/if p.positive w then last else some i/' NativeCpuTrajectory.lean > BadScan.lean
lean -DwarningAsError=true -o BadScan.olean BadScan.lean
sed 's/^import NativeCpuTrajectory$/import BadScan/' PublicNoise.lean > Rejected.lean
echo '#print axioms PublicNoise.scan_member' >> Rejected.lean
if lean Rejected.lean > Rejected.log 2>&1; then
    echo "zero-weight fallback escaped the proof" >&2
    exit 1
fi
grep -F 'PublicNoise.scan_member' Rejected.log | grep -F sorryAx >/dev/null
echo "Public noise schedule, observation, shot controller and negative checks passed"
