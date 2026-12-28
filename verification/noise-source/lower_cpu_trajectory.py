"""Project the native CPU trajectory interfaces used by the independent Born refinement."""

import hashlib
import re
import sys
from pathlib import Path

from lower_gpu_density import extract, squash
from lower_gpu_trajectory import kraus_signs

TERMINAL = """fn sample_terminal(
    len: usize, rng: &mut u64, mut probability: impl FnMut(usize) -> f64,
) -> Result<usize, CoreError> {
    let mut total = CompensatedSum::default();
    for index in 0..len {
        let value = probability(index);
        if !value.is_finite() || value < 0.0 {
            return Err(CoreError::BackendExecutionFailed(
                "trajectory terminal probabilities are invalid".to_owned(),
            ));
        }
        total.add(value);
    }
    let total = total.finish();
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "trajectory terminal probability mass is not positive and finite".to_owned(),
        ));
    }
    let mut threshold = next_random(rng) * total;
    let mut last_positive = None;
    for index in 0..len {
        let value = probability(index);
        if value > 0.0 {
            last_positive = Some(index);
            if threshold @CMP@ value {
                return Ok(index);
            }
        }
        threshold -= value;
    }
    last_positive.ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "trajectory terminal distribution has no positive outcome".to_owned(),
        )
    })
}"""

BRANCH = """let mut total = CompensatedSum::default();
for &probability in probabilities {
    if !probability.is_finite() || probability < 0.0 {
        return Err(invalid_branch_probability());
    }
    total.add(probability);
}
let total = total.finish();
if !total.is_finite() || total <= 0.0 {
    return Err(invalid_branch_probability());
}
let mut threshold = next_random(rng) * total;
scan_distribution(probabilities, &mut |&probability| {
    advance_distribution(&mut threshold, probability)
})
.ok_or_else(invalid_branch_probability)
"""


CPU = Path(__file__).resolve().parents[2] / "crates/qulomb-core/src/simulator/trajectory/cpu.rs"

TERMINAL_ENTRY = """host::read_into(self.client, self.state.re.clone(), self.re)?;
        host::read_into(self.client, self.state.im.clone(), self.im)?;
        let outcome = sample_terminal(self.re.len(), rng, |index| self.probability(index))?;
        u64::try_from(outcome).map_err(|_| CoreError::ResourceSizeOverflow {
            operation: "trajectory terminal basis index conversion",
        })"""

RUN_SHOTS = """let mut rng = initialize_rng(request.seed)?;
    for _ in 0..shots {
        shot.restore(&initial)?;
        try_schedule(
            request.circuit.gates(),
            &prepared,
            |(application, _)| application.after_gate(),
            &mut |step| match step {
                Scheduled::Channel((application, channel)) => shot.apply_channel(
                    channel,
                    application.channel().targets(),
                    probabilities,
                    &mut rng,
                ),
                Scheduled::Gate(operation) => gate(
                    client,
                    &mut shot.state.re,
                    &mut shot.state.im,
                    len,
                    operation,
                ),
            },
        )?;
        let outcome = shot.terminal_outcome(&mut rng)?;
        increment_count(&mut counts, outcome)?;
    }
    Ok(StochasticResult { counts })"""


def lower_selector(root: Path) -> str:
    """Project the source bodies paired with the retained Controller.llbc checks."""
    from lower_trajectory_selector import BEFORE, SCAN

    core = root / "crates/qulomb-core/src/simulator"
    measurement = (core / "cpu/measurement.rs").read_text()
    sampling = (core / "cpu/sampling.rs").read_text()
    trajectory = (core / "trajectory.rs").read_text()
    draw = """{
        *state = advance_rng(*state);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }"""
    for source, name, expected in (
        (trajectory, "select_branch", "{" + BRANCH + "}"),
        (measurement, "scan_distribution", SCAN),
        (measurement, "advance_distribution", BEFORE),
        (sampling, "next_random", draw),
    ):
        function = extract(source, name)
        if squash(function[function.index("{") :]) != squash(expected):
            raise ValueError(f"unsupported CPU selector body: {name}")

    return """def scan (p : Primitives Payload \u211a \u211a E) :
    List \u211a → \u211a → Nat → Option Nat → Option Nat
  | [], _, _, last => last
  | w :: ws, t, i, last =>
    if p.positive w && p.less t w then some i
    else scan p ws (p.sub t w) (i+1) (if p.positive w then some i else last)

def scanWord (p : Primitives Payload \u211a \u211a E) (word : U64) (ws : List \u211a) :
    Except E Nat \xd7 BitVec 64 :=
  let total := p.sum ws
  if ws.any (fun w => !p.finite w || !p.nonnegative w) then (.error p.invalidBranch,word.bv)
  else if !p.finite total || !p.positive total then (.error p.invalidBranch,word.bv)
  else
    let after := MeasurementSeed.advance word.bv
    let draw : \u211a := (after.toNat / 2^11 : Nat) / (2^53 : \u211a)
    (match scan p ws (p.mul draw total) 0 none with
     | none => .error p.invalidBranch
     | some i => .ok i,after)"""


def lower(source: str, cpu: Path = CPU) -> str:
    """Require the recognized native path and project its checked value flow."""
    work = cpu.read_text()

    def body(name: str) -> str:
        return squash(
            extract(source if name in ("sample_terminal", "select_branch") else work, name)
        )

    def require(name: str, ending: str) -> None:
        if not body(name).endswith(squash(ending) + "}"):
            raise ValueError(f"unsupported CPU trajectory path: {name}")

    terminal = re.fullmatch(
        re.escape(squash(TERMINAL)).replace("@CMP@", "(<|<=)"),
        body("sample_terminal"),
    )
    if not terminal:
        raise ValueError("unsupported CPU trajectory terminal scan")
    comparator = "less" if terminal[1] == "<" else "lessEqual"
    require("select_branch", BRANCH)
    require("terminal_outcome", TERMINAL_ENTRY)
    require("run", RUN_SHOTS)
    require(
        "restore",
        """unsafe {
            restore_trajectory_state_kernel::launch_unchecked::<F>(
                self.client, count, dim, address,
                BufferArg::from_raw_parts(initial.re.clone(), len),
                BufferArg::from_raw_parts(initial.im.clone(), len),
                BufferArg::from_raw_parts(self.state.re.clone(), len),
                BufferArg::from_raw_parts(self.state.im.clone(), len),
                len,
            );
        }
        Ok(())""",
    )
    require(
        "probability",
        """let real: f64 = self.re[index].into();
        let imaginary: f64 = self.im[index].into();
        real * real + imaginary * imaginary""",
    )
    require(
        "normalize",
        """if !norm.is_finite() || norm <= 0.0 {
            return Err(invalid_branch_probability());
        }
        let len = self.re.len();
        let (count, dim, address) = self.grid(0)?;
        unsafe {
            normalize_trajectory_state_kernel::launch_unchecked::<F, f64>(
                self.client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(self.scratch.re.clone(), len),
                BufferArg::from_raw_parts(self.scratch.im.clone(), len),
                len,
                norm.sqrt().recip(),
            );
        }
        Ok(())""",
    )
    require(
        "apply_channel",
        """select_and_collapse(
            weights,
            |weights| select_branch(weights, rng),
            &mut |visit| {
                let (index, collapse) = match visit {
                    BranchVisit::Weight(index) => (index, false),
                    BranchVisit::Collapse(index) => (index, true),
                };
                let norm = self.apply_kraus(channel, &channel.operators[index], targets)?;
                if collapse {
                    self.normalize(norm)?;
                    std::mem::swap(&mut self.state, &mut self.scratch);
                }
                Ok(norm)
            },
        )""",
    )
    require(
        "apply_kraus",
        """unsafe {
            apply_kraus_statevector_kernel::launch_unchecked::<F>(
                self.client, count, dim, address,
                BufferArg::from_raw_parts(self.state.re.clone(), len),
                BufferArg::from_raw_parts(self.state.im.clone(), len),
                BufferArg::from_raw_parts(self.scratch.re.clone(), len),
                BufferArg::from_raw_parts(self.scratch.im.clone(), len),
                BufferArg::from_raw_parts(operator.real.clone(), matrix_len),
                BufferArg::from_raw_parts(operator.imaginary.clone(), matrix_len),
                BufferArg::from_raw_parts(channel.targets.clone(), channel.target_count),
                len, dimension, channel.target_count,
            );
        }
        host::read_into(self.client, self.scratch.re.clone(), self.re)?;
        host::read_into(self.client, self.scratch.im.clone(), self.im)?;
        let mut norm = CompensatedSum::default();
        let mask = targets
            .iter()
            .fold(0usize, |mask, &bit| mask | (1usize << bit));
        for base in 0..len {
            if base & mask == 0 {
                for row in 0..dimension {
                    norm.add(self.probability(embed_local(base, row, targets)));
                }
            }
        }
        let norm = norm.finish();
        if !norm.is_finite() || norm < 0.0 {
            return Err(invalid_branch_probability());
        }
        Ok(norm)""",
    )

    # Only the sampled positive hit before fallback. Arithmetic operations,
    # mutable scratch, the finite checks and transport are supplied at the seams.
    return f"""import Std
namespace NativeCpuTrajectory

-- The accepted select_branch body scales the draw by the sum of *this*
-- branch list, before the scanner. The accumulator and product are supplied.
def branchThreshold {{F : Type}} (sum : List F → F) (mul : F → F → F)
    (draw : F) (weights : List F) : F := mul draw (sum weights)

def first {{F : Type}} (sub : F → F → F) (positive : F → Bool)
    (less lessEqual : F → F → Bool) : F → List F → Option Nat
  | _, [] => none
  | t, p :: ps =>
    if positive p && {comparator} t p then some 0
    else (first sub positive less lessEqual (sub t p) ps).map Nat.succ

def key {{E : Type}} (overflow : E) (i : Nat) : Except E Nat :=
  if i < 2^64 then .ok i else .error overflow

def resolve {{E : Type}} (overflow noPositive : E) (hit last : Option Nat) : Except E Nat :=
  match hit.orElse (fun _ => last) with
  | none => .error noPositive
  | some i => key overflow i

def terminal {{E F : Type}} (finite nonnegative positive : F → Bool)
    (mul sub : F → F → F) (less lessEqual : F → F → Bool)
    (sum : List F → F) (invalidLeaf invalidRoot noPositive overflow : E)
    (draw : F) (weights : List F) : Except E Nat :=
  if weights.any (fun p => !finite p || !nonnegative p) then .error invalidLeaf
  else
    let total := sum weights
    if !finite total || !positive total then .error invalidRoot
    else
      let last := ((weights.zipIdx).reverse.find? (fun row => positive row.1)).map Prod.snd
      resolve overflow noPositive (first sub positive less lessEqual (mul draw total) weights) last

def lanes {{F : Type}} (mulCast : F → F → F) (s : F) (lane : Prod F F) : Prod F F :=
  (mulCast lane.1 s,mulCast lane.2 s)

def collapse {{S F E : Type}} (reapply : Nat → Except E (Prod S F))
    (normalize : S → F → Except E S) (pick : Except E Nat) : Except E S := do
  let index ← pick
  let (scratch,mass) ← reapply index
  normalize scratch mass

def shot {{S E : Type}} (schedule : S → Except E S)
    (terminal : S → Except E Nat) (reset : Except E S) : Except E Nat := do
  let initial ← reset
  let committed ← schedule initial
  terminal committed

def collect {{E Rows : Type}} (shotAt : Nat → Except E Nat)
    (insert : Rows → Nat → Except E Rows) : Rows → List Nat → Except E Rows
  | rows, [] => .ok rows
  | rows, id :: tail => do
    let outcome ← shotAt id
    let next ← insert rows outcome
    collect shotAt insert next tail

end NativeCpuTrajectory
"""


def check_callback_roles(trajectory: str, statevector: str) -> None:
    """Bind the admitted allocation/precision and mutable callback roles."""

    def require(source: str, name: str, expected: str) -> None:
        if squash(extract(source, name)).count(squash(expected)) != 1:
            raise ValueError(f"unsupported CPU trajectory callback ownership: {name}")

    require(
        trajectory,
        "run_cpu",
        """
        let mut state = StateVector::try_zero_with_validated_len(len, request.options.precision)?;
        initialize_state(&mut state, request.options.initial_state)?;
        let mut branch_probabilities = try_reserve_vec::<f64>(max_operator_count)?;
        branch_probabilities.resize(max_operator_count, 0.0);
    """,
    )
    require(
        trajectory,
        "select_and_collapse",
        """
        let mut operator = 0;
        while operator < probabilities.len() {
            probabilities[operator] = visit(BranchVisit::Weight(operator))?;
            operator += 1;
        }
        let selected = pick(probabilities)?;
        visit(BranchVisit::Collapse(selected))?;
        Ok(())
    """,
    )
    for bits in (32, 64):
        require(
            trajectory,
            "run_cpu",
            f"""StateVectorPartsMut::F{bits} {{ re, im }} => cpu::run(
                client, &request, shots, (re, im), &mut branch_probabilities,
                launch_f{bits},
                {"|value| value as f32" if bits == 32 else "std::convert::identity"},
            ),""",
        )
        require(
            statevector,
            "try_zero_with_validated_len",
            f"""
            Precision::F{bits} => {{
                let mut re = try_zeroed_vec::<f{bits}>(len)?;
                re[0] = 1.0;
                Ok(Self {{
                    storage: StateVectorStorage::F{bits} {{
                        re,
                        im: try_zeroed_vec::<f{bits}>(len)?,
                    }},
                }})
        """,
        )
        require(
            statevector,
            "parts_mut",
            f"""
            StateVectorStorage::F{bits} {{ re, im }} => StateVectorPartsMut::F{bits} {{ re, im }},
        """,
        )
    require(
        statevector,
        "try_zeroed_vec",
        """
        let mut values = try_reserve_vec::<T>(len)?;
        values.resize(len, T::default());
        Ok(values)
    """,
    )
    require(
        statevector,
        "try_reserve_vec",
        """
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: bytes,
            message: error.to_string(),
        })?;
        Ok(values)
    """,
    )


def lower_kraus_weights(root: Path) -> str:
    """Project both CPU precisions from the shared launch and ordered reduction."""
    here = root / "verification/noise-source"
    # Share the existing full-source admission rows, rather than add another manifest.
    roots = {
        "trajectory-state-live.sha256": (
            "simulator/trajectory.rs",
            "simulator/trajectory/cpu.rs",
            "kernels/trajectory.rs",
            "simulator/mod.rs",
            "simulator/cpu.rs",
            "lib.rs",
        ),
        "bounded-kraus-source.sha256": ("simulator/reduction.rs", "simulator/cpu/kernels.rs"),
        "thermal_native.sha256": ("simulator/density.rs",),
        "density_host.sha256": ("statevector.rs",),
    }
    src = "crates/qulomb-core/src/"
    for manifest, paths in roots.items():
        rows = (here / manifest).read_text().splitlines()
        for path in paths:
            relative = src + path
            contents = (root / relative).read_bytes()
            pin = hashlib.sha256(contents).hexdigest() + "  " + relative
            if rows.count(pin) != 1:
                raise ValueError(f"unreviewed active producer: {relative}")

    trajectory = (root / (src + "simulator/trajectory.rs")).read_text()
    check_callback_roles(trajectory, (root / (src + "statevector.rs")).read_text())

    lower(trajectory, root / src / "simulator/trajectory/cpu.rs")
    action = kraus_signs((root / src / "kernels/trajectory.rs").read_text())
    if action != ("-", "+"):
        raise ValueError("changed shared Kraus multiplication")
    return """import ActualAccumulator

namespace NativeCpuKrausWeight

-- Mask test, loop dimensions and nest follow the shared Rust host traversal.
-- The actual embed branch is handled separately by existing LayoutProof.
def addresses (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat) : List Nat :=
  (List.range len).flatMap fun base =>
    if targets.any (fun target => base.testBit target) then []
    else (List.range dim).map (place base)

-- On each completed scratch cell the f32 path widens *before* both
-- products, while f64 supplies the existing represented values directly.
-- mul/add/widen are primitive evaluations, not ideal field operations.
def leaf32 {W V : Type} (mul64 add64 : V → V → V) (widen : W → V) (re im : W) : V :=
  add64 (mul64 (widen re) (widen re)) (mul64 (widen im) (widen im))

def leaf64 {V : Type} (mul64 add64 : V → V → V) (re im : V) : V :=
  add64 (mul64 re re) (mul64 im im)

def fromLeaf (leaf : Nat → Int) (budget : Nat → Accumulation.Contribution)
    (i : Nat) : Accumulation.Contribution :=
  { budget i with stored := leaf i }

def terms (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (leaf : Nat → Accumulation.Contribution) : List Accumulation.Contribution :=
  (addresses len dim targets place).map leaf

def reduce (round : Int → Int) (terms : List Accumulation.Contribution) : Int :=
  Accumulation.sourceFinish round (terms.foldl (Accumulation.sourceStep round) ⟨0, 0⟩)

def preview {E : Type} (error : E) (norm : Option Int) : Except E Int :=
  match norm with
  | none => .error error
  | some value => if value < 0 then .error error else .ok value

end NativeCpuKrausWeight"""


if __name__ == "__main__":
    if sys.argv[1] == "--selector":
        print(lower_selector(Path(sys.argv[2])), end="")
    elif sys.argv[1] == "--kraus-weights":
        print(lower_kraus_weights(Path(sys.argv[2])), end="")
    else:
        parent = Path(sys.argv[1])
        print(lower(parent.read_text(), parent.parent / "trajectory/cpu.rs"), end="")
