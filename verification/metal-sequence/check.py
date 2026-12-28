"""Replay the actual Metal host coordinator with typed recording boundaries."""

import argparse
import ast
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from lower_gpu_density import extract, squash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = Path("crates/qulomb-core/src")
METAL = CORE / "simulator/metal"
EXECUTION = METAL / "execution.rs"
DISPATCH = METAL / "dispatch.rs"
EXECUTOR = (
    "run_with_options_and_metrics_inner",
    "execute_to_device_with_fusion",
    "execute_to_device_with_fusion_and_extra",
    "execute_plan_to_device",
    "execute_plan_to_device_with_lifecycle",
    "execute_plan_to_device_with_lifecycle_and_allocation",
)
CHUNKS = ("cost_bounded_fused_dispatch_count", "launch_cost_bounded_single_qubit_run")
SEAMS = {
    EXECUTION: (*EXECUTOR, "run_with_options_and_metrics", "run_unfused_with_options_and_metrics"),
    DISPATCH: (
        *CHUNKS,
        "launch_gate",
        "launch_gate_with_offset",
        "launch_unitary_with_offset",
        "launch_fused_single_qubit_chunk",
        "launch_single_qubit",
    ),
    CORE / "gate.rs": ("kernel_entries",),
    CORE / "simulator/plan.rs": (
        "new_with_readback",
        "build",
        "largest_unitary",
        "device_allocations",
    ),
    CORE / "simulator/fusion/planner.rs": ("plan_next", "plan_operations"),
    CORE / "simulator/fusion/assembly.rs": ("lower_operations", "assemble_single_qubit_run"),
    Path("crates/qulomb-python/src/simulator/core.rs"): ("run_statevector",),
    METAL / "device.rs": ("sync_client",),
    METAL / "runtime.rs": (
        "enter_lifecycle_allocation",
        "map_lifecycle_work_result",
        "launch_kernel",
        "backend_panic_error",
    ),
    METAL / "resource.rs": ("preflight_execution_buffers", "preflight_then_work"),
}


def _read(path: Path) -> str:
    return (ROOT / path).read_bytes().decode()


def _functions(path: Path, names: tuple[str, ...]) -> str:
    return "\n\n".join(extract(_read(path), name) for name in names)


def receipt() -> str:
    """Bind complete named bodies around the compiled and recording boundaries."""
    rows = [
        f"{hashlib.sha256(_functions(path, (name,)).encode()).hexdigest()}  {path}:{name}\n"
        for path, names in SEAMS.items()
        for name in names
    ]
    return "".join(rows)


def _check_serial_facade() -> None:
    # A separate proof binds the normal facade and shared selector. Reuse the exact
    # independent serial entry as well; both branches return the same values
    # on a correct device, so a numeric test need not detect a route swap.
    path = Path("python/qulomb/simulator.py")
    module = ast.parse(_read(path))
    (simulator,) = (
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Simulator"
    )
    (method,) = (
        node
        for node in simulator.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_unfused"
    )
    label = f"{path}:_run_unfused"
    (expected,) = (
        line
        for line in _read(Path("verification/gate-roundoff/source.sha256")).splitlines()
        if line.endswith(f"  {label}")
    )
    current = hashlib.sha256(ast.dump(method).encode()).hexdigest()
    if f"{current}  {label}" != expected:
        raise ValueError("changed public Metal serial entry")


def _unitary_tail() -> str:
    # Use the production tail only after the mocked enqueue succeeds.
    launch = _functions(DISPATCH, ("launch_unitary_with_offset",))
    after = launch.rsplit("    )?;\n", 1)[1].rstrip().removesuffix("}")
    if not after.rstrip().endswith("Ok(())"):
        raise ValueError("unexpected post-launch Metal unitary boundary")
    return after


def _chunk_limit() -> str:
    (limit,) = re.findall(
        r"^pub\(super\) const MAX_FUSED_TARGETS_PER_DISPATCH: usize = (\d+);$",
        _read(DISPATCH),
        flags=re.M,
    )
    return f"const MAX_FUSED_TARGETS_PER_DISPATCH: usize = {limit};"


def _lower_pairs(fused: str, unitary: str) -> str:
    chunks = re.search(
        r"launch_fused_single_qubit_chunk\([\s\S]*?\)\?;([\s\S]*?)\n        \}", fused
    )
    if chunks is None:
        raise ValueError("unexpected post-launch Metal fused boundary")

    def fields(tail: str, pattern: str, rest: str) -> list[str]:
        matches = re.findall(pattern, tail)
        if len(matches) != len(set(matches)) or re.sub(pattern, "", tail).strip() != rest:
            raise ValueError("unrecognized Metal post-launch handle update")
        return matches

    fused_planes = fields(chunks[1], r"std::mem::swap\((re|im)_handle, scratch_\1\);", "")
    unitary_planes = fields(
        unitary, r"std::mem::swap\((re|im)_handle, &mut scratch\.\1\);", "Ok(())"
    )
    rows = ("namespace NativeMetal",)
    for family, names in (("Fused", fused_planes), ("Unitary", unitary_planes)):
        for name, symbol in (("Real", "re"), ("Imag", "im")):
            rows += (f"def native{family}{name} := {str(symbol in names).lower()}",)
    return "\n".join((*rows, "end NativeMetal", ""))


def _compile(out: Path, trace: str, expect: str | None) -> None:
    out.mkdir()
    src = out / "trace.rs"
    src.write_text(trace)
    binary = out / "trace"
    subprocess.run(
        ["rustc", "--edition=2024", "-A", "dead_code", str(src), "-o", str(binary)], check=True
    )
    run = subprocess.run([binary], capture_output=True, text=True, check=False)
    (out / "trace.log").write_text(run.stdout + run.stderr)
    if expect is None:
        run.check_returncode()
    elif run.returncode == 0 or expect not in run.stderr:
        raise ValueError(f"wrong semantic result for source mutant {out.name}: {run.stderr}")
    print(f"{out.name}: {'PASS' if expect is None else 'rejected'}", flush=True)


def _prove(out: Path, source: str, positive: bool) -> None:
    (out / "ActualMetalSchedule.lean").write_text(source)
    command = ["lean", "-DwarningAsError=true"]
    subprocess.run(
        [*command, "-o", "ActualMetalSchedule.olean", "ActualMetalSchedule.lean"],
        cwd=out,
        check=True,
    )
    result = subprocess.run(
        [*command, "-o", str(out / "Schedule.olean"), "Schedule.lean"],
        cwd=HERE,
        env=os.environ | {"LEAN_PATH": str(out)},
        capture_output=True,
        text=True,
        check=False,
    )
    (out / "lean.log").write_text(result.stdout + result.stderr)
    if positive:
        result.check_returncode()
        if "sorryAx" in result.stdout:
            raise ValueError("incomplete Metal schedule theorem")
    elif (
        result.returncode == 0
        or "realSwap Stage.fused = imagSwap Stage.fused" not in result.stdout + result.stderr
    ):
        raise ValueError("the source-derived single-plane mutant did not fail for pairing")


def _archived_claims() -> dict[str, str]:
    # The same exact sealed compiler archive, not two
    # independently editable copies of a role table. We keep the original
    # metadata bytes, not the MSL bodies, in this source repository.
    manifest = (HERE / "claim-captures/archive.sha256").read_bytes()
    archive = "497d2d28b69c8267a03fc114df7364fd6a9eaa07af347d5a53a7b8490317e1b4"
    if hashlib.sha256(manifest).hexdigest() != archive:
        raise ValueError("changed sealed claim compiler archive manifest")
    return {
        path: digest
        for digest, path in (line.split("  ", 1) for line in manifest.decode().splitlines())
    }


def _actual_io(data: str, field: str) -> list[str]:
    names = {"ReadOnly": "r", "WriteOnly": "w", "ReadWrite": "rw"}
    (line,) = re.findall(rf"^{field}=\[([^\]]+)\]$", data, re.M)
    return [names[tag] for tag in line.split(", ")]


def _claim_lean() -> dict[str, list[int]]:
    # The last audited compiler inputs must still match, not merely contain
    # similarly named Rust bodies after a module/launch rebinding.
    for row in (HERE / "claim-source.sha256").read_text().splitlines():
        want, path = row.split("  ", maxsplit=1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != want:
            raise ValueError(f"changed native claim compiler input: {path}")

    receipt = tomllib.loads((HERE / "claim-io.toml").read_text())
    digits = {"r": 1, "w": 2, "rw": 3}
    archive = _archived_claims()
    variants = {
        "fused": (
            "real_single_qubit::apply_fused_single_qubit_run_kernel::ApplyFusedSingleQubitRunKernel",
            4,
        ),
        "unitary": ("real_unitary::apply_unitary_kernel::ApplyUnitaryKernel", 8),
        "pair": ("real_single_qubit::apply_single_qubit_kernel::ApplySingleQubitKernel", 2),
    }
    if receipt.keys() != variants.keys():
        raise ValueError("missing, duplicate, or unrecognized claim kernel")
    roles = {}
    for kernel, (kind, size) in variants.items():
        row = receipt[kernel]
        capture = (HERE / f"claim-captures/{kernel}.txt").read_bytes()
        entry = f"io/evidence/final-exact/{kernel}"
        if (
            row.keys() != {"compiled", "declared", "msl_sha256", "capture_sha256"}
            or hashlib.sha256(capture).hexdigest() != archive[f"{entry}.txt"]
            or row["capture_sha256"] != archive[f"{entry}.txt"]
            or row["msl_sha256"] != archive[f"{entry}.msl"]
        ):
            raise ValueError(f"claim compiler capture does not match the sealed {kernel} entry")
        data = capture.decode()
        expected_name = f"qulomb_metal_claim_io_pilot::{kind}"
        lines = data.splitlines()
        if (
            lines[0] != f"name={expected_name}"
            or f"    type: {expected_name}," not in lines
            or "    address_type: U32," not in lines
            or "    mode: Unchecked," not in lines
        ):
            raise ValueError(f"unexpected claim compiler kernel identity: {kernel}")
        for field, captured, name in (
            ("compiled", "compiled_io", kernel),
            ("declared", "macro_declared_io", f"fallback{kernel.title()}"),
        ):
            actual = _actual_io(data, captured)
            if row[field] != actual or len(actual) != size:
                raise ValueError(f"ordered {field} roles disagree with {kernel} compiler capture")
            roles[name] = [digits[role] for role in actual]
    return roles


def _prove_claim(out: Path) -> None:
    # ActualMetalSchedule.olean comes from the already-checked ordinary
    # caller projection. The claim proof uses the same generated swaps.
    command = ["lean", "-DwarningAsError=true"]
    env = os.environ | {"LEAN_PATH": str(out)}

    def run(args: list[str], log: str, fail: tuple[Path, str] | None = None) -> None:
        result = subprocess.run(
            [*command, *args], cwd=out, env=env, capture_output=True, text=True, check=False
        )
        data = result.stdout + result.stderr
        (out / log).write_text(data)
        if fail is None:
            result.check_returncode()
            if "sorryAx" in data:
                raise ValueError("incomplete causal claim theorem")
        elif result.returncode == 0 or f"{fail[0]}:" not in data or fail[1] not in data:
            raise ValueError(f"claim mutation did not break the expected proof: {log}")

    def stage_roles(roles: dict[str, list[int]], stage: str) -> None:
        layer = ["namespace NativeClaims"]
        for name, masks in roles.items():
            layer.append(f"def {name} : List Nat := {masks}")
        source = "\n".join((*layer, "end NativeClaims", ""))
        (out / f"claim-{stage}-io.lean.txt").write_text(source)
        (out / "ActualMetalClaims.lean").write_text(source)
        run(
            ["-o", "ActualMetalClaims.olean", "ActualMetalClaims.lean"],
            f"claim-{stage}-extract.log",
        )

    run([f"--root={HERE}", "-o", "Schedule.olean", str(HERE / "Schedule.lean")], "claim-owners.log")
    roles = _claim_lean()
    proof = HERE / "CausalClaim.lean"
    stage_roles(roles, "stock")
    run([f"--root={HERE}", "-o", "CausalClaim.olean", str(proof)], "claim-lean.log")
    run([str(HERE / "ClaimContract.lean")], "claim-contract.log")
    # In the real host check, using the genuine macro fallback after a
    # successful compile caused a spurious typed failure when U4 could have
    # repaired stale output. Feed those same valid roles to the proof.
    stage_roles(roles | {"unitary": roles["fallbackUnitary"]}, "declared")
    run([str(proof)], "claim-declared-after-compile.log", fail=(proof, "case unitary"))
    for slot, mask, label in ((0, 3, "writable-input"), (4, 2, "writable-coefficient")):
        unitary = roles["unitary"].copy()
        unitary[slot] = mask
        stage_roles(roles | {"unitary": unitary}, label)
        run([str(proof)], f"claim-{label}.log", fail=(proof, "roles true Stage.unitary"))
    stage_roles(roles, "restored")
    run([f"--root={HERE}", "-o", "CausalClaim.olean", str(proof)], "claim-restored.log")
    run([str(HERE / "ClaimContract.lean")], "claim-contract-restored.log")
    print(
        "compiled claim proof: PASS; declared and unauthorized buffer writes rejected; restored",
        flush=True,
    )


def _changed(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"missing unique actual defer/swap term: {old}")
    return source.replace(old, new, 1)


def _target_order() -> None:
    """Check the host operations represented by remember and groupsOf."""
    fusion = CORE / "simulator/fusion"

    def body(path: str, name: str) -> str:
        return squash(_functions(fusion / path, (name,))).partition("{")[2]

    if (
        body("planner/order.rs", "remember")
        != "if!targets.contains(&target){targets.push(target);}}"
    ):
        raise ValueError("changed first-seen Metal target order")
    if body("assembly.rs", "target_matrices") != "&self.target_matrices}":
        raise ValueError("changed Metal descriptor slice")
    if body("assembly/order.rs", "compose_target") != (
        "letmutindex=0;letmutinvalid=false;letmutcomposed=None;"
        "whileindex<gates.len()&&!invalid{matchgate_matrix(&gates[index]){"
        "Some((gate_target,matrix))ifgate_target==target=>{composed=Some(matchcomposed{"
        "Some(previous)=>multiply(matrix,previous),None=>matrix,});}"
        "Some(_)=>{}None=>invalid=true,}index+=1;}ifinvalid{Err(())}else{Ok(composed)}}"
    ):
        raise ValueError("changed per-target subsequence or composition order")


def _prove_origin(out: Path, diagonal: str, coordinator: str, planner: Path | None = None) -> None:
    """Consume the same extracted planner and table cursor in the ordinary gate."""
    _target_order()
    plan = ROOT / "verification/heterogeneous-plan-source"
    gpu = ROOT / "verification/gpu-diagonal-source"
    native_plan = (
        planner.read_text()
        if planner
        else subprocess.check_output(
            [sys.executable, "-B", str(plan / "lower.py"), str(ROOT)], text=True
        )
    )

    def lean(directory: Path, name: str, *, positive: bool = True) -> None:
        build = subprocess.run(
            ["lean", "-DwarningAsError=true", "-o", f"{name}.olean", f"{name}.lean"],
            cwd=directory,
            env=os.environ | {"LEAN_PATH": str(directory)},
            capture_output=True,
            text=True,
            check=False,
        )
        log = build.stdout + build.stderr
        (directory / f"{name}.log").write_text(log)
        (directory / f"{name}.status").write_text(f"{build.returncode}\n")
        if positive:
            build.check_returncode()
            if "sorryAx" in log:
                raise ValueError(f"incomplete Metal origin proof: {name}")
        elif (
            build.returncode != 1
            or log.count("error:") != 1
            or "case cons.run" not in log
            or "(sent.length + 0) tail" not in log
        ):
            raise ValueError("source-derived stale offset did not fail the typed origin theorem")

    def origin(directory: Path, source: str, *, positive: bool) -> None:
        directory.mkdir()
        (directory / "NativeDiagonal.lean").write_text(source)
        lean(directory, "NativeDiagonal")
        shutil.copyfile(gpu / "DiagonalProof.lean", directory / "DiagonalProof.lean")
        lean(directory, "DiagonalProof", positive=positive)
        # The common 1/sqrt(2) scale is omitted. The independent small witness
        # is (|10>+|11>), followed by S(q0), CNOT(q1,q0), Z(q0).
        # Reuse the actual producer/selector definitions even for the rejected module.
        selector = (
            (gpu / "DiagonalProof.lean").read_text().split("theorem host_dispatch_exact", 1)[0]
        )
        expected = "((0, 1), (-1, 0))" if positive else "((0, 1), (0, 1))"
        (directory / "OriginPhaseWitness.lean").write_text(
            selector
            + f"""
end DiagonalProof
namespace OriginPhaseWitness
open DiagonalProof
abbrev Amp := Prod Int Int
def diagonal (v : Amp) (s : Bool) : Amp :=
  if s then (-v.2, v.1) else (-v.1, -v.2)
def act (v : Prod Amp Amp) : Op Bool Unit → Prod Amp Amp
  | .run gs => (v.1, gs.foldl diagonal v.2)
  | .barrier () => (v.2, v.1)
def program : List (Op Bool Unit) := [.run [true], .barrier (), .run [false]]
example : (dispatch (upload program) 0 program).foldl act ((1, 0), (1, 0)) =
    {expected} := by decide
end OriginPhaseWitness
"""
        )
        lean(directory, "OriginPhaseWitness")
        if positive:
            (directory / "NativePlan.lean").write_text(native_plan)
            for slug in ("PlanModel", "Refinement"):
                shutil.copyfile(plan / f"{slug}.lean", directory / f"{slug}.lean")
            for slug in ("PlanModel", "NativePlan", "Refinement"):
                lean(directory, slug)
            for slug in ("Schedule", "ActualMetalSchedule"):
                shutil.copyfile(out / "stock" / f"{slug}.olean", directory / f"{slug}.olean")
            shutil.copyfile(HERE / "MixedOrigin.lean", directory / "MixedOrigin.lean")
            lean(directory, "MixedOrigin")
            # Share the existing slice::chunks proof without the device arithmetic modules.
            order = (HERE.parent / "gate-roundoff/MetalFusedOrder.lean").read_text()
            groups = order[order.index("def groups ") : order.index("-- A singleton runs")]
            width = int(_chunk_limit().split("=")[1].removesuffix(";"))
            (directory / "MetalChunks.lean").write_text(
                f"import Schedule\nnamespace ActualMetalFusedOrder\ndef width : Nat := {width}\n"
                "end ActualMetalFusedOrder\nnamespace MetalFusedOrder\nvariable {D : Type}\n"
                + groups
                + "end MetalFusedOrder\n"
            )
            lean(directory, "MetalChunks")
            shutil.copyfile(HERE / "MetalInterval.lean", directory / "MetalInterval.lean")
            lean(directory, "MetalInterval")
            (directory / "ActualSubmittedBanks.lean").write_text(witness)
            lean(directory, "ActualSubmittedBanks")

    trace = (out / "stock" / "trace.log").read_text()
    slots = re.findall(r"^metal-bank-slot (\d+)$", trace, re.M)
    edges = re.findall(
        r"^metal-bank-submit (fused|unitary|inPlace) (\d+) (\d+) (\d+) (\d+)$", trace, re.M
    )
    fences = re.findall(r"^metal-bank-fence (\d+) (\d+)$", trace, re.M)
    reads = re.findall(r"^metal-bank-read (\d+)$", trace, re.M)
    if len(slots) != 6 or len(edges) != 7 or len(fences) != 1 or len(reads) != 2:
        raise ValueError("unexpected reached Metal submitted bank record")
    initial = "(⟨" + ", ".join(slots[::2]) + "⟩, ⟨" + ", ".join(slots[1::2]) + "⟩)"
    chunks = re.findall(r"^metal-chunk (\[[0-9, ]+\])$", trace, re.M)
    recorded = ", ".join(f"(.{k}, {r}, {i}, {o}, {p})" for k, r, i, o, p in edges)
    fence_r, fence_i = fences[0]
    read_r, read_i = reads
    issued = ", ".join(f"({re}, {im})" for re, im in zip(slots[::2], slots[1::2], strict=True))

    witness = f"""import MetalInterval
open MetalSchedule MetalOrigin
def initial : Owners Nat := {initial}
-- Independent stage order in the existing mixed fixture: two fused chunks
-- (4+2), diagonal, generic, diagonal, then a fused chunk and singleton (4+1).
def originStages : List Stage := [.fused,.fused,.inPlace,.unitary,.inPlace,.fused,.inPlace]
def fixture : List (PlanModel.Block Nat) :=
  [⟨.fused, [0,1,2,3,4,5]⟩, ⟨.diagonal, [6]⟩, ⟨.otherBarrier, [7]⟩,
   ⟨.diagonal, [8,9]⟩, ⟨.fused, [0,1,3,4,5]⟩]
def attempts := MetalInterval.jobs (fun g => MetalInterval.View.unitary g) id fixture
def sentTargets : List (List Nat) := attempts.filterMap fun
  | .chunk ds => some ds.flatten
  | _ => none
theorem agreement : attempts.map MetalInterval.Job.stage = originStages ∧
    sentTargets = [{", ".join(chunks)}] := by
  simp only [sentTargets, attempts, MetalInterval.jobs, selected_origin, fixture,
    List.map_cons, List.map_nil, List.flatMap_cons, List.flatMap_nil, command,
    MetalInterval.dispatch, MetalFusedOrder.actual_four_schedule]
  decide
def receipt := sourceSubmissions initial originStages
example : SourceTrace initial (attempts.map MetalInterval.Job.stage) receipt := by
  rw [agreement.1]
  exact trace_source _ _
example : receipt.map (fun e =>
    (e.stage, e.before.1.active, e.before.2.active, e.after.1.active, e.after.2.active)) =
    [{recorded}] := by decide
example : let final := submittedOwners initial receipt
    (final.1.active, final.2.active) = ({fence_r}, {fence_i}) ∧
    (final.1.active, final.2.active) = ({read_r}, {read_i}) := by decide
-- Use the actual captured allocated and returned raw handles as premises to
-- the same publication handoff used by the arbitrary-input composition.
def allocations : List (Prod Nat Nat) := [{issued}]
theorem initialOwned : Owns allocations initial := by
  constructor <;> simp [initial, Banks.distinct, allocations, issuedPair]
-- The normalized label theorem is not a raw-handle precondition.
example : Not (MetalSchedule.paired initial) := by
  simp [initial, MetalSchedule.paired, Banks.distinct]
example (read : Nat → Nat → V → Except E (Prod (List C) (List C))) (v : V) :
    (({read_r}, {read_i}) ∈ allocations ∧ {read_r} ≠ {read_i}) ∧
    publish read ⟨v, submittedOwners initial receipt⟩ =
      (read {read_r} {read_i} v).map (fun (re, im) => re.zip im) :=
  submitted_public read v initialOwned (trace_source initial originStages)
"""
    origin(out / "origin-stock", diagonal, positive=True)
    # This real Rust cursor operand is an already supported semantic alternative
    # in the diagonal lowerer, not a repinned receipt or disabled source guard.
    stale = out / "origin-stale-source"
    files = (
        EXECUTION,
        DISPATCH,
        CORE / "simulator/fusion/planner.rs",
        CORE / "statevector.rs",
        CORE / "kernels/diagonal.rs",
    )
    for file in files:
        dest = stale / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / file, dest)
    mutant = _changed(
        coordinator,
        "diagonal_gate_offset\n                            .checked_add(run.gates().len())",
        "diagonal_gate_offset\n                            .checked_add(0)",
    )
    original = _read(EXECUTION)
    executor = extract(original, "execute_plan_to_device_with_lifecycle_and_allocation")
    mutant_body = extract(mutant, "execute_plan_to_device_with_lifecycle_and_allocation")
    (stale / EXECUTION).write_text(_changed(original, executor, mutant_body))
    lower = [sys.executable, "-B", str(gpu / "lower.py")]
    stale_diagonal = subprocess.check_output([*lower, str(stale)], text=True)
    origin(out / "origin-stale-offset", stale_diagonal, positive=False)
    (stale / EXECUTION).write_text(original)
    restored = subprocess.check_output([*lower, str(stale)], text=True)
    if restored != diagonal:
        raise ValueError("restored Metal diagonal projection differs from stock")
    origin(out / "origin-restored", restored, positive=True)
    print(
        "mixed origin: stock/stale-offset/restored 0/1/0; exact phase witnesses checked", flush=True
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--trace-only", action="store_true", help="only the host trace and pairing proof"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir()
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("pinned Lean 4.36.0 required")
    (out / "lean-version.txt").write_text(version)
    (out / "source.txt").write_text(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%H %T %P"], text=True
        )
    )
    _check_serial_facade()
    if receipt() != (HERE / "host.sha256").read_text():
        raise ValueError("changed Metal mixed execution/plan/error source")
    # Preserve the established producer, diagonal cursor, and final owner checks.
    planner = INTERVAL_PLAN
    paths = ["gpu-diagonal-source/lower.py"]
    if planner is None:
        paths.append("pair-index/extract_host_state_numbers.py")
    for path in paths:
        result = subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "verification" / path), str(ROOT)], text=True
        )
        (out / f"{Path(path).stem}.lean").write_text(result)

    fused = _functions(DISPATCH, CHUNKS)
    unitary = _unitary_tail()
    coordinator = _functions(EXECUTION, EXECUTOR)
    runtime = _functions(METAL / "runtime.rs", ("launch_kernel", "backend_panic_error"))
    single_launch = _functions(DISPATCH, ("launch_single_qubit",))
    entries = _functions(CORE / "gate.rs", ("kernel_entries",))
    template = (
        (HERE / "trace.rs.in")
        .read_text()
        .replace(
            "// GRID_FIXTURE", (HERE.parent / "raw-gpu-geometry/grid_fixture.rs.in").read_text()
        )
        .replace(
            "// ACTUAL_GATE_GRID",
            _functions(CORE / "simulator/runtime.rs", ("gate_axes", "gate_grid")).replace(
                "pub(super) fn ", "fn "
            ),
        )
        .replace(
            "// ACTUAL_WIDTH",
            _functions(METAL / "resource.rs", ("required_address_type",)).replace(
                "pub(super) fn ", "fn "
            ),
        )
        .replace(
            "// ACTUAL_NO_READBACK",
            _functions(EXECUTION, ("run_no_readback_with_options",)).removeprefix("pub "),
        )
        .replace("// ACTUAL_UNITARY_TAIL", unitary)
        .replace("// ACTUAL_SCALAR_ORDER", entries)
    )

    def probe(
        chunk_source: str, execution: str, error_wrapper: str = runtime, pair: str = single_launch
    ) -> str:
        # Remove only module visibility; both real bodies stay intact.
        chunks = _chunk_limit() + "\n" + chunk_source.replace("pub(super) fn ", "fn ")
        return (
            template.replace("// ACTUAL_CHUNKS", chunks)
            .replace("// ACTUAL_EXECUTOR", execution.replace("pub(super) fn ", "fn "))
            .replace("// ACTUAL_RUNTIME", error_wrapper.replace("pub(super) fn ", "fn "))
            .replace("// ACTUAL_SINGLE_LAUNCH", pair.replace("pub(super) fn ", "fn "))
        )

    _compile(out / "stock", probe(fused, coordinator), None)
    if planner is not None:
        _prove(out / "stock", _lower_pairs(fused, unitary), True)
        # Keep the actual fused launch but discard its error before the handle swaps.
        tail = "scratch_re, scratch_im, len, chunk,\n            )?;"
        swallowed = _changed(fused, tail, tail.replace(")?;", ").ok();"))
        _compile(out / "lost-chunk-error", probe(swallowed, coordinator), "first failure")
        traversal = "target_matrices.chunks(MAX_FUSED_TARGETS_PER_DISPATCH)"
        reversed_chunks = _changed(fused, traversal, traversal + ".rev()")
        _compile(
            out / "reversed-chunks", probe(reversed_chunks, coordinator), "Metal two-plane trace"
        )
        stale = _changed(
            coordinator,
            "state_im.copy_from_slice(im);",
            "let _ = im; state_im.copy_from_slice(re);",
        )
        _compile(out / "wrong-public-plane", probe(fused, stale), "public planes")
        _prove_origin(out, (out / "lower.lean").read_text(), coordinator, planner)
        return
    _prove(out / "stock", _lower_pairs(fused, unitary), True)
    if not args.trace_only:
        _prove_claim(out / "stock")
        _prove_origin(out, (out / "lower.lean").read_text(), coordinator)
    full = _changed(single_launch, "gate_grid(client, pair_count,", "gate_grid(client, len,")
    _compile(out / "full-pair-grid", probe(fused, coordinator, pair=full), "Metal pair grid")
    mutant = _changed(fused, "            std::mem::swap(im_handle, scratch_im);\n", "")
    _compile(out / "drop-fused-imag", probe(mutant, coordinator), "Metal two-plane trace")
    _prove(out / "drop-fused-imag", _lower_pairs(mutant, unitary), False)
    lost_fence = _changed(
        coordinator,
        "    sync_client(",
        "    let _ = sync_client(",
    )
    lost_fence = _changed(
        lost_fence,
        "        &[&execution.re_handle, &execution.im_handle],\n    )?;",
        "        &[&execution.re_handle, &execution.im_handle],\n    );",
    )
    _compile(out / "swallowed-fence", probe(fused, lost_fence), "first failure")
    caught = "catch_unwind(AssertUnwindSafe(launch)).map_err(|_| backend_panic_error(message))"
    lost_panic = _changed(
        _changed(runtime, "fn launch_kernel<T, F>", "fn launch_kernel<T: Default, F>"),
        caught,
        f"{caught}.or(Ok(T::default()))",
    )
    _compile(
        out / "swallowed-host-panic",
        probe(fused, coordinator, lost_panic),
        "typed host launch panic",
    )

    re_buffer = "BufferArg::from_raw_parts(re_handle.clone(), len),"
    im_buffer = "BufferArg::from_raw_parts(im_handle.clone(), len),"
    separate_planes = f"{re_buffer}\n            {im_buffer}"
    reversed_planes = f"{im_buffer}\n            {re_buffer}"
    swapped = _changed(single_launch, separate_planes, reversed_planes)
    _compile(
        out / "swapped-single-launch-planes",
        probe(fused, coordinator, pair=swapped),
        "Metal two-plane trace",
    )


INTERVAL_PLAN: Path | None = None

if __name__ == "__main__":
    if "--interval-only" in sys.argv:
        if len(sys.argv) != 4 or sys.argv[2] != "--interval-only":
            raise SystemExit("usage: check.py NEW_OUT --interval-only NATIVE_PLAN_LEAN")
        INTERVAL_PLAN = Path(sys.argv[3])
        del sys.argv[2:]
    _main()
