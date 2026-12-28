"""Project the Qulomb trajectory leaves, draw sites and terminal scan."""

import hashlib
import sys
from pathlib import Path

from extract import KERNEL, _lower
from extract_reductions import _contractions, _cpu_marginal_owner, _marginal_scans
from lower_cpu_trajectory import lower, lower_kraus_weights
from lower_gpu_density import extract, squash
from lower_gpu_density_host import kernel_call
from lower_trajectory_selector import lower as lower_selector
from trajectory_terminal_probe import _seed_projection

ROOT = Path(__file__).resolve().parents[2]


# Pin complete functions, including code between the projected operations.
# Unmodified entries are the original bodies.
FUNCTIONS = {
    "cpu/sampling.rs": "advance_rng next_random",
    "cpu/measurement.rs": (
        "sample collapse select_measurement_outcome scan_distribution "
        "advance_distribution collapse_scale_f64"
    ),
    "reduction.rs": "add finish",
    "trajectory.rs": "select_branch select_and_collapse sample_terminal",
    "cpu/reduction.rs": (
        "prepared_marginal_probabilities reduce reduce_parts reduce_on_client marginal_into "
        "mask_words z_expectation_from_state z_expectations pauli_expectations expectation_batch"
    ),
    "../kernels/measurement.rs": (
        "projected_outcome amplitude_weight cpu_measurement_norm_kernel "
        "collapsed_component cpu_measurement_collapse_kernel"
    ),
    "../kernels/probability.rs": "marginal_probability cpu_marginal_probabilities_kernel",
    "../kernels/pauli_expectation.rs": (
        "restore_logical_index parity_sign_lanes parity_sign pauli_contribution compensated_add "
        "cpu_pauli_expectations_kernel"
    ),
    "trajectory/cpu.rs": "run probability terminal_outcome apply_channel apply_kraus normalize",
    "metal/trajectory.rs": "run_trajectory apply_channel launch_terminal_sample launch_normalize",
    "runtime/cuda/trajectory.rs": "run_cuda_trajectory apply_channel",
    "runtime/cuda/kernels.rs": "launch_sample_trajectory_outcome launch_normalize_trajectory_state",
    "../kernels/trajectory.rs": (
        "normalize_trajectory_state_kernel sample_trajectory_outcome_kernel"
    ),
}


def _complete(sim: Path) -> None:
    manifest = Path(__file__).with_name("sources.sha256").read_text().splitlines()
    reviewed = {key: digest for digest, key in (line.split() for line in manifest)}
    expected = {f"{path}:{name}" for path, names in FUNCTIONS.items() for name in names.split()}
    if set(reviewed) != expected or len(manifest) != len(expected):
        raise ValueError("incomplete numerical source manifest")
    if any(path not in FUNCTIONS for path, _, _ in MUTANTS):
        raise ValueError("mutation targets an unchecked file")

    def check(rel: str, text: str) -> None:
        for name in FUNCTIONS[rel].split():
            actual = hashlib.sha256(extract(text, name).encode()).hexdigest()
            if actual != reviewed[f"{rel}:{name}"]:
                raise ValueError(f"changed numerical path in {rel}:{name}")

    for path in FUNCTIONS:
        src = (sim / path).read_text()
        check(path, src)
        for target, old, new in MUTANTS:
            if path != target:
                continue
            if src.count(old) != 1:
                raise ValueError(f"ambiguous mutation: {old}")
            try:
                check(path, src.replace(old, new))
            except ValueError:
                print(f"rejected {path}: {new.strip()}")
                continue
            raise ValueError(f"accepted mutation: {new}")


MUTANTS = (
    (
        "cpu/measurement.rs",
        "let mut threshold = next_random(rng) * total;",
        "if total == 1.0 { return Ok(0); } let mut threshold = next_random(rng) * total;",
    ),
    (
        "metal/trajectory.rs",
        "let threshold = next_random(&mut rng) as f32;",
        "let threshold = (next_random(&mut rng) as f32).min(0.99999994);",
    ),
    (
        "runtime/cuda/trajectory.rs",
        "let threshold = next_random(&mut rng) as f32;",
        "let threshold = next_random(&mut rng) as f32 * 0.0;",
    ),
    (
        "runtime/cuda/trajectory.rs",
        "                threshold,",
        "                threshold * 0.0,",
    ),
    (
        "metal/trajectory.rs",
        "scratch_im, len, inverse_norm)?;",
        "scratch_im, len, inverse_norm * 0.5)?;",
    ),
    (
        "runtime/cuda/trajectory.rs",
        "scratch, len, inverse_norm)",
        "scratch, len, inverse_norm * 0.5)",
    ),
    ("runtime/cuda/trajectory.rs", "probabilities[selected];", "probabilities[0];"),
    ("../kernels/measurement.rs", "im[basis]), scale, keep", "re[basis]), scale, keep"),
    ("runtime/cuda/kernels.rs", "            inverse_norm,", "            inverse_norm * 0.5,"),
    ("../kernels/probability.rs", "sum += amplitude_weight", "sum = amplitude_weight"),
    ("../kernels/probability.rs", "(basis | selected) + 1usize", "(basis | selected) + 2usize"),
    ("cpu/reduction.rs", "CubeCount::new_1d(1),", "CubeCount::new_1d(2),"),
    (
        "cpu/reduction.rs",
        "client.properties().hardware.max_units_per_cube as usize",
        "values.len()",
    ),
    (
        "../kernels/pauli_expectation.rs",
        "let mut term = UNIT_POS as usize;",
        "let mut term = 0usize;",
    ),
    (
        "../kernels/pauli_expectation.rs",
        "term += CUBE_DIM as usize;",
        "term += CUBE_COUNT_X as usize;",
    ),
    ("../kernels/pauli_expectation.rs", "source += 1usize;", "source += 2usize;"),
    ("../kernels/pauli_expectation.rs", "correction + residual", "correction - residual"),
    (
        "../kernels/pauli_expectation.rs",
        "im[target]) * transformed_im",
        "re[target]) * transformed_im",
    ),
    ("trajectory/cpu.rs", "self.im[index].into()", "self.re[index].into()"),
    ("trajectory/cpu.rs", "norm.sqrt().recip()", "(norm * 2.0).sqrt().recip()"),
    (
        "trajectory.rs",
        "let mut threshold = next_random(rng) * total;\n    let mut last_positive",
        "let mut threshold = next_random(rng) * total + next_random(rng);\n"
        "    let mut last_positive",
    ),
)


def _check_host(sim: Path) -> None:
    measurement = (sim / "cpu/measurement.rs").read_text()
    reduction = (sim / "cpu/reduction.rs").read_text()

    def require(src: str, name: str, *steps: str) -> None:
        body = squash(extract(src, name))
        for step in steps:
            part = squash(step)
            if body.count(part) != 1:
                raise ValueError(f"unexpected {name} operation: {step}")
            body = body.split(part)[1]

    guard = "if !norm.is_finite() || norm <= 0.0 {"
    require(
        measurement,
        "collapse_scale_f64",
        guard,
        "Ok(if norm <= f64::MIN_POSITIVE * 0.25 {"
        "norm.sqrt().recip() } else { (1.0 / norm).sqrt() })",
    )
    require(
        measurement,
        "select_measurement_outcome",
        "if !probability.is_finite() || *probability < 0.0 {",
        "total.add(*probability);",
        "let total = total.finish();",
        "if !total.is_finite() || total <= 0.0 {",
        "let mut threshold = next_random(rng) * total;",
        "advance_distribution(&mut threshold, probability)",
    )
    require(
        measurement,
        "sample",
        "targets: super::reduction::marginal_into::<F>("
        "self.client, &self.re, &self.im, self.len, targets, probabilities,)?",
        "let outcome = select_measurement_outcome(probabilities, rng)?;",
        "Ok((outcome, descriptor))",
    )
    require(
        measurement,
        "collapse",
        "cpu_measurement_norm_kernel::launch_unchecked::<F>(",
        "host::read_into(self.client, norm, &mut weight)?;",
        "let scale = collapse_scale_f64(weight[0])?;",
        "cpu_measurement_collapse_kernel::launch_unchecked::<F>(",
    )
    kernel = (sim / "../kernels/measurement.rs").read_text()
    require(
        kernel,
        "cpu_measurement_norm_kernel",
        "if projected_outcome(basis, targets, target_count) == outcome {",
        "amplitude_weight::<f64>(f64::cast_from(re[basis]), f64::cast_from(im[basis]))",
        "compensated_add(sum, correction, weight)",
        "norm[0] = sum + correction;",
    )
    require(kernel, "collapsed_component", "if keep { value * scale } else { 0.0f64 }")
    require(
        kernel,
        "cpu_measurement_collapse_kernel",
        "let keep = projected_outcome(basis, targets, target_count) == outcome;",
        "re[basis] = F::cast_from(collapsed_component(f64::cast_from(re[basis]), scale, keep));",
        "im[basis] = F::cast_from(collapsed_component(f64::cast_from(im[basis]), scale, keep));",
    )
    _cpu_marginal_owner(ROOT)
    _marginal_scans(sim.parent)
    # The reduction extractor also accepts deliberate mutations for negative Lean checks.
    require(
        (sim / "../kernels/probability.rs").read_text(),
        "marginal_probability",
        "sum += amplitude_weight::<A>(real, imag);",
        "let next = (basis | selected) + 1usize;",
    )
    _contractions(sim.parent)
    require(reduction, "reduce_on_client", "cpu_pauli_expectations_kernel::launch_unchecked::<T>(")
    scale32 = "let inverse_norm = (1.0 / measured_probability.sqrt()) as f32;"
    require(
        (sim / "metal/trajectory.rs").read_text(),
        "apply_channel",
        "if !probability.is_finite() || probability < 0.0 {",
        "total += probability; probabilities.push(probability);",
        "if !total.is_finite() || total <= 0.0 {",
        "let threshold = next_random(rng) * total;",
        "let measured_probability = f64::from(device_norm(",
        "if !measured_probability.is_finite() || measured_probability <= 0.0 {",
        scale32,
    )
    require(
        (sim / "runtime/cuda/trajectory.rs").read_text(),
        "apply_channel",
        "let selected = select_branch(probabilities, rng)?;",
        "let measured_probability = probabilities[selected];",
        scale32,
    )


def _calls(sim: Path) -> str:
    """Lower the call arguments after the complete control flow has matched."""
    device = []
    for metal in (True, False):
        host = (sim / ("metal" if metal else "runtime/cuda") / "trajectory.rs").read_text()
        wrappers = host if metal else (sim / "runtime/cuda/kernels.rs").read_text()
        run = squash(extract(host, "run_trajectory" if metal else "run_cuda_trajectory"))
        channel = squash(extract(host, "apply_channel"))
        launch = "launch_terminal_sample" if metal else "launch_sample_trajectory_outcome"
        norm = "launch_normalize" if metal else "launch_normalize_trajectory_state"
        client = "client" if metal else "context.client()"
        tree = "tree_elements" if metal else "tree_len"
        planes = ("state_re", "state_im") if metal else ("state.real", "state.imag")
        for name, kernel, buffers, scalar in (
            (
                launch,
                "sample_trajectory_outcome_kernel",
                (("probability_tree.clone()", tree), ("outcome.clone()", "1")),
                "threshold",
            ),
            (
                norm,
                "normalize_trajectory_state_kernel",
                tuple((f"{p}.clone()", "len") for p in planes),
                "inverse_norm",
            ),
        ):
            params = "" if name == launch else "::<f32,f32>"
            call = kernel_call(kernel, client, buffers, ("len", scalar), params)
            if squash(extract(wrappers, name)).count(call) != 1:
                raise ValueError(f"wrong launch: {name}")
        args = (
            "&client,&state_re,&state_im,&probability_tree,&outcome,len,tree_elements,"
            if metal
            else "&context,&probability_tree,&outcome,len,"
        )
        norm_args = "client,scratch_re,scratch_im,len," if metal else "context,scratch,len,"
        _, tail = run.split("letthreshold=next_random(&mutrng)asf32;")
        if (
            f"{launch}({args}threshold,)" not in tail
            or "increment_count(&mutcounts,selected)?;" not in tail
        ):
            raise ValueError("terminal draw/readback")
        mass, apply = channel.split("letinverse_norm=(1.0/measured_probability.sqrt())asf32;")
        if f"{norm}({norm_args}inverse_norm)" not in apply:
            raise ValueError("normalization scalar")
        _, operand = mass.split("letmeasured_probability=")
        if operand.startswith("f64::from(device_norm(client,scratch_re,scratch_im,"):
            device.append("remeasured")
        elif operand == "probabilities[selected];":
            device.append("preview selected")
        else:
            raise ValueError("unknown normalization denominator")
    kernel_source = (ROOT / KERNEL).read_text()
    name = "cpu_pauli_expectations_kernel"
    _, scans = _lower(KERNEL, name, extract(kernel_source, name))
    walks = "\n".join(scans)
    return f"""import FiniteTree
import Cursor
import Gather
import NativeTrajectorySelector
namespace NativeHost
open GpuTrajectorySeeded NativeCpuKrausWeight CpuGrid

def select (metal : Bool) (r : Int → Int) (mul : Nat → Nat → Nat)
    (ws : List Nat) (seed : Word) :=
  let add := fun x y : Nat => (r (↑x + ↑y)).toNat
  let total := if metal then ws.foldl add 0 else (reduce r (ws.map term)).toNat
  if total = 0 then (none,seed) else
    let next := sourceDraw seed
    let t := mul next.1 total
    let pos := fun w : Nat => decide (0 < w)
    let lt := fun x y : Nat => decide (x < y)
    let hit := if metal then NativeTrajectorySelector.metalFirst add pos lt t 0 ws
      else NativeTrajectorySelector.cudaFirst (subtract r) pos lt t ws
    (hit <|> ((ws.zipIdx).reverse.find? (fun row => decide (0 < row.1))).map Prod.snd, next.2)

def gpu (cast read : Nat → Nat) (mul sub : Nat → Nat → Nat) (k : Nat) (seed : Word) :=
  let next := sourceDraw seed
  let start := fun q => (NativeTrajectory.terminalStart mul (cast q) read).2
  let node := (FiniteTree.walk read sub start next.1 k).1
  let key := if read 1 = 0 then 2^k else NativeTrajectory.terminalKey node (2^k)
  (if key < 2^k then some key else none, next.2)

def denominator {{F : Type}} (backend : Backend) (preview : Nat → F) (selected : Nat)
    (remeasured : F) := match backend with
  | .metal => {device[0]}
  | .cuda => {device[1]}

def normalize {{F : Type}} (root inv cast : F → F) (mul : F → F → F)
    (backend : Backend) (preview : Nat → F) (selected : Nat) (remeasured : F)
    (len i : Nat) (scratch : Nat → Prod F F) :=
  let m := denominator backend preview selected remeasured
  NativeTrajectory.normalize len i mul (cast (inv (root m))) scratch

def cpuLane {{F : Type}} (root inv narrow : F → F) (mul : F → F → F)
    (trajectory single tiny : Bool) (m : F) (lane : Prod F F) :=
  let s := if trajectory || tiny then inv (root m) else root (inv m)
  NativeCpuTrajectory.lanes (fun x y => if single then narrow (mul x y) else mul x y) s lane

def products (x y : Prod Int Int) := (x.1*y.1,x.2*y.2)

def value (r : Int → Int) (p : Prod Int Int) (negative : Bool) :=
  let v := r (r p.1 + r p.2)
  if negative then -v else v

{walks}
inductive Kind where | z32 | z64 | pauli

def basis : Kind → Nat → List Nat
  | .z32 => retainedZBasis32
  | .z64 => retainedZBasis64
  | .pauli => retainedPauliBasis

def expectation (kind : Kind) (r : Int → Int) (leaf : Nat → Int) (len : Nat) :=
  Accumulation.sourceFinish r ((basis kind len).foldl
    (fun s i => Accumulation.sourceStep r s ⟨0,leaf i,0,0,0,0⟩) ⟨0,0⟩)
end NativeHost
"""


if __name__ == "__main__":
    out = Path(sys.argv[1])
    sim = ROOT / "crates/qulomb-core/src/simulator"
    _complete(sim)
    _check_host(sim)
    (out / "NativeHost.lean").write_text(_calls(sim))
    (out / "NativeTrajectorySelector.lean").write_text(lower_selector(ROOT))
    _seed_projection(ROOT, out)
    (out / "NativeCpuKrausWeight.lean").write_text(lower_kraus_weights(ROOT))
    src = (sim / "trajectory.rs").read_text()
    (out / "NativeCpuTrajectory.lean").write_text(lower(src))
    try:
        lower(
            src.replace("next_random(rng) * total", "next_random(rng) * total + next_random(rng)")
        )
    except ValueError:
        pass
    else:
        raise ValueError("accepted extra draw")
