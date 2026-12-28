#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || (${1-} != source && ${1-} != probe && $# -gt 0) ]]; then
    echo "usage: $0 [source|probe]" >&2
    exit 2
fi
if [[ -n ${QULOMB_NUMERICS_OUT-} ]]; then
    mkdir -- "$QULOMB_NUMERICS_OUT"
    out=$(realpath "$QULOMB_NUMERICS_OUT")
else
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
fi
src=../../crates/qulomb-core/src/kernels/trajectory.rs
python3 -B ../noise-source/lower_gpu_trajectory.py "$src" > "$out/NativeTrajectory.lean"
python3 -B - "$src" > "$out/probe.rs" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "../noise-source")
from lower_gpu_trajectory import lower
from lower_gpu_density import extract
from lower_trajectory_tree_geometry import _project

_project(Path("../.."), False, False)
sim = Path("../../crates/qulomb-core/src/simulator").resolve()
cpu = (sim / "cpu/sampling.rs").read_text()
print(f'#[path = "{sim / "reduction.rs"}"] mod reduction;')
print("use reduction::CompensatedSum;")
print("#[derive(Debug)] enum CoreError { BackendExecutionFailed(String) }")
measurement = (sim / "cpu/measurement.rs").read_text()
for name in ("select_measurement_outcome", "collapse_scale_f64", "advance_distribution", "scan_distribution"):
    print(extract(measurement, name).removeprefix("pub(super) "))
trajectory = (sim / "trajectory.rs").read_text()
for name in ("invalid_branch_probability", "sample_terminal", "select_branch"):
    print(extract(trajectory, name).removeprefix("pub(super) "))
print(extract(cpu, "advance_rng"))
print(extract(cpu, "next_random"))
source = Path(sys.argv[1]).read_text()
# Execute the extracted operations as Rust, with explicit lanes and host casts.
print("""
pub trait Float: Copy + Into<f64> + std::ops::Mul<Output=Self> + std::ops::Add<Output=Self> + std::ops::AddAssign {
    fn cast_from<T: Into<f64>>(v: T) -> Self;
    fn new(v: f32) -> Self { Self::cast_from(v) }
}
impl Float for f32 { fn cast_from<T: Into<f64>>(v: T) -> Self { v.into() as f32 } }
impl Float for f64 { fn cast_from<T: Into<f64>>(v: T) -> Self { v.into() } }
fn select(cond: bool, a: f64, b: f64) -> f64 { if cond { a } else { b } }
struct Lanes<'a, F> { re: &'a [F], im: &'a [F] }
impl<F: Float> Lanes<'_, F> {
""")
print(extract((sim / "trajectory/cpu.rs").read_text(), "probability"))
print("}")
kernels = sim.parent / "kernels"
print(extract((kernels / "pauli_expectation.rs").read_text(), "compensated_add"))
print(extract((kernels / "probability.rs").read_text(), "marginal_probability"))
measurement_kernel = (kernels / "measurement.rs").read_text()
for name in ("projected_outcome", "amplitude_weight", "cpu_measurement_norm_kernel", "collapsed_component"):
    print(extract(measurement_kernel, name))
for text, name in [(measurement_kernel, "cpu_measurement_collapse_kernel"),
                   (source, "normalize_trajectory_state_kernel")]:
    print(extract(text, name).replace(" + LaunchArg", "").replace("terminate!();", "return;")
          .replace("ABSOLUTE_POS", "lane").replace(">(", ">(lane: usize, ", 1))
print("""
fn collapse<F: Float>(re: &mut [F], im: &mut [F], targets: &[u32], outcome: usize) -> Result<(), CoreError> {
    let len = re.len();
    let mut norm = [0.];
    cpu_measurement_norm_kernel(re, im, targets, &mut norm, len, targets.len(), outcome);
    let scale = collapse_scale_f64(norm[0])?;
    for lane in 0..=len {
        cpu_measurement_collapse_kernel(lane, re, im, targets, len, targets.len(), outcome, scale);
    }
    Ok(())
}
fn normalize<F: Float>(re: &mut [F], im: &mut [F], norm: f64) {
    let len = re.len();
    for lane in 0..=len {
        normalize_trajectory_state_kernel(lane, re, im, len, norm.sqrt().recip());
    }
}
fn check_gather<F: Float>(re: &[F], im: &[F]) {
    let lanes = Lanes { re, im };
    for targets in [&[2, 0][..], &[0, 2], &[1], &[2, 1, 0]] {
        let mut bins = vec![0.0; 1 << targets.len()];
        for i in 0..re.len() {
            bins[projected_outcome(i, targets, targets.len())] += lanes.probability(i);
        }
        for (key, want) in bins.into_iter().enumerate() {
            let got = marginal_probability::<F, f64>(re, im, targets, re.len(), targets.len(), key);
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
}
""")
# Run the single active lane on the host. CubeCL uses a different infinity predicate.
print("const ABSOLUTE_POS: usize = 0;")
print(extract(source, "sample_trajectory_outcome_kernel")
      .replace("terminate!();", "return;").replace(".is_inf()", ".is_infinite()"))
print("""
fn main() {
    let re = [1., 0.3, 0.1, 2.0_f64.powi(-30), 0.5, 1e-12, 1e-9, 0.];
    let im = [0., 1e-9, 0.2, 0.1, -0.25, 0., 0.4, 0.5];
    check_gather(&re, &im);
    check_gather(&re.map(|x| x as f32), &im.map(|x| x as f32));
    let h = std::f64::consts::FRAC_1_SQRT_2 as f32;
    let mass = 2.0 * f64::from(h).powi(2);
    assert_eq!(mass * 2.0_f64.powi(53), 9007198946437696.0);
    for (mut rng, key) in [(0, 0), (2, 1)] {
        let lanes = Lanes { re: &[h, h], im: &[0., 0.] };
        assert_eq!(sample_terminal(2, &mut rng, |i| lanes.probability(i)).unwrap(), key);
    }
    let grid = 1u64 << 53;
    let boundary = grid - (1 << 28);
    let mut rng = 17317393868464969563;
    assert_eq!(next_random(&mut rng), boundary as f64 / grid as f64);
    for q in [boundary - 1, boundary, boundary + 1, grid - 1] {
        let cast = (q as f64 / grid as f64) as f32;
        assert_eq!(cast == 1.0, q >= boundary);
        for amp in [2.0_f32.powi(-30), 0.0] {
            let right = amp * amp;
            assert_eq!(right > 0.0, amp > 0.0);
            assert_eq!(1.0 + right, 1.0);
            let mut key = [2];
            sample_trajectory_outcome_kernel(&[0., 1. + right, 1., right], &mut key, 2, cast);
            assert_eq!(key[0], u64::from(amp > 0.0 && q >= boundary));
        }
    }
    let seed = 0x7ed0_20f1_9ac3_aeb6;
    let mut state = seed;
    let draw = next_random(&mut state);
    assert_eq!(draw, 1.0 - f64::EPSILON / 2.0);
    assert_eq!(draw as f32, 1.0);
    for sample in [select_measurement_outcome, select_branch, |ws: &[f64], rng: &mut u64| {
        sample_terminal(ws.len(), rng, |i| ws[i])
    }] {
        let mut half = seed;
        assert_eq!(sample(&[0.5, 0.5], &mut half).unwrap(), 1);
        assert_eq!(half, state);
        for invalid in [&[0.0, 0.0], &[1.0, -1.0], &[1.0, f64::NAN], &[f64::MAX, f64::MAX]] {
            let mut cursor = seed;
            let CoreError::BackendExecutionFailed(message) = sample(invalid, &mut cursor).unwrap_err();
            assert!(!message.is_empty());
            assert_eq!(cursor, seed);
        }
        // Exact crossing skips the zero bin. At the least subnormal the
        // product rounds back to the total, so the last positive bin wins.
        for (ws, key) in [([draw, 0.0, 1.0-draw], 2), ([0.0, f64::from_bits(1), 0.0], 1)] {
            let mut cursor = seed;
            assert_eq!(sample(&ws, &mut cursor).unwrap(), key);
            assert_eq!(cursor, state);
        }
    }
    let tiny = f64::MIN_POSITIVE * 0.25;
    assert!((1.0 / tiny).is_infinite());
    assert_eq!(collapse_scale_f64(tiny).unwrap(), tiny.sqrt().recip());
    let (mut x, mut y) = ([0., 0.], [1., tiny.sqrt()]);
    collapse(&mut x, &mut y, &[0], 1).unwrap();
    assert_eq!((x, y), ([0., 0.], [0., 1.]));
    for bad in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(collapse_scale_f64(bad).is_err());
    }
    let (mut x, mut y) = ([0.3_f64, 0.1], [0.4_f64, 0.2]);
    collapse(&mut x, &mut y, &[0], 0).unwrap();
    assert_eq!((x,y), ([0.6,0.], [0.8,0.]));
    normalize(&mut x, &mut y, 0.25);
    assert_eq!((x[0], y[0]), (1.2,1.6));
    let (mut x, mut y) = ([0.3_f32, 0.1], [1e-9_f32, 0.2]);
    let m = f64::from(x[0]).powi(2) + f64::from(y[0]).powi(2);
    let want = (f64::from(y[0]) * (1.0 / m).sqrt()) as f32;
    collapse(&mut x, &mut y, &[0], 0).unwrap();
    assert_eq!((x,y), ([1.,0.], [want,0.]));
    normalize(&mut x, &mut y, 0.25);
    assert_eq!(y[0], 2.0 * want);
    let small = 2.0_f32.powi(-70);
    assert!(small * small > 0.0 && (small * small).is_subnormal());
    let x = 1.0_f32 + f32::EPSILON;
    let y = 1.0_f32 + 3.0 * 2.0_f32.powi(-13) + f32::EPSILON;
    let (x, y) = (x / 2.0, y / 2.0);
    assert_ne!(x.mul_add(x, y*y), x*x + y*y);
}
""")

for old, new in [
    ("right_probability <= 0.0 || ", ""),
    ("threshold < left_probability", "threshold <= left_probability"),
    ("threshold -= left_probability", "threshold -= right_probability"),
    ("real * real + imaginary * imaginary", "real * real - imaginary * imaginary"),
]:
    try:
        lower(source.replace(old, new))
    except ValueError:
        continue
    raise SystemExit(f"mutant survived: {new}")
PY
compiler=(rustc)
if [[ -n ${RUSTC_WRAPPER-} ]]; then
    compiler=("$RUSTC_WRAPPER" "$(command -v rustc)")
fi
"${compiler[@]}" --edition=2021 "$out/probe.rs" -o "$out/probe"
"$out/probe"
if [[ ${1-} == source || ${1-} == probe ]]; then
    PYTHONPATH=../pauli-egress:../pair-index:../noise-source python3 -B project.py "$out"
fi
if [[ ${1-} == probe ]]; then exit 0; fi
: "${LEAN_PATH:?use the existing Mathlib build}"
export LEAN_PATH="$out:$LEAN_PATH"
lean --version | grep '^Lean (version 4\.36\.0,'
check_lean() {
    local file=$1 name
    name=$(basename "$file" .lean)
    lean -DwarningAsError=true --root="$(dirname "$file")" -o "$out/$name.olean" "$file" | tee "$out/$name.log"
    if grep -q sorryAx "$out/$name.log"; then exit 1; fi
}
for file in Gather.lean "$out"/NativeTrajectory.lean ../pair-index/MeasurementProbability.lean \
    ../measurement-source/{MidFloat,MidSamplingLaw}.lean FiniteTree.lean \
    ../gate-roundoff/GateRoundoff.lean Arithmetic.lean; do
    check_lean "$file"
done

if [[ ${1-} == source ]]; then
    : "${PRODUCTS:?set PRODUCTS to the reviewed Products.txt}"
    {
        echo 'import FloatMeasurement'
        python3 -B ../measurement-source/lower_compensated.py "$PRODUCTS"
    } > "$out/ActualAccumulator.lean"
    for file in ../measurement-source/FloatMeasurement.lean "$out"/ActualAccumulator.lean \
        ../measurement-source/FloatSourceLink.lean "$out"/NativeCpu{KrausWeight,Trajectory}.lean \
        ../pair-index/MeasurementSeed.lean "$out"/ActualGpuTrajectorySeed.lean \
        ../noise-source/{ConditionalPath,TrajectoryTerminal,GpuTrajectorySeeded,CpuShotController}.lean \
        Cpu.lean Cursor.lean CpuRoundoff.lean "$out"/NativeTrajectorySelector.lean \
        "$out"/NativeHost.lean Accumulate.lean HostScan.lean HostDraw.lean \
        ../noise-source/TrajectoryNormalizationBound.lean Normalize.lean; do
        check_lean "$file"
    done
fi
