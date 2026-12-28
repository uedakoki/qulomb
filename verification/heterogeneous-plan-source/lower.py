# ruff: noqa: RUF001  # Lean uses the multiplication symbol for its product type.
"""Lower the live host planner's cursor, eligibility and error-order operands."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract, squash

CORE = Path("crates/qulomb-core/src")
FUSION = "simulator/fusion"
PLANNER = f"{FUSION}/planner.rs"
ASSEMBLY = f"{FUSION}/assembly.rs"
PLAN = "simulator/plan.rs"
OWNERS = {
    "gate": "GenericBarrier",
    "gates": "DiagonalRun",
    "source_gates": "FusedSingleQubitRun",
    "target_order": "FusedSingleQubitRun",
}
FUSED_PAYLOAD = re.compile(r"(?<=\{&self\.source_gates)(\[1\.\.\])?(?=\}$)")
WITNESSES = {
    PLANNER: (
        "plan_operations",
        "plan_next",
        "diagonal_classification",
        "strict_diagonal",
        *OWNERS,
    ),
    f"{FUSION}/planner/order.rs": ("span", "collect", "remember"),
    ASSEMBLY: ("lower_operations", "assemble_single_qubit_run"),
    "simulator/cpu/execution.rs": (
        "run_with_options",
        "run_unfused_with_options",
        "run_with_options_and_fusion",
        "run_with_options_and_fusion_and_extra",
        "execute_plan",
        "cpu_plan_backend",
    ),
    "simulator/cpu/kernels.rs": ("run_f32", "run_f64", "run", "launch_state", "resident"),
    "simulator/gpu.rs": ("execute", "launch"),
    PLAN: (
        "gate_scratch",
        "host_plan_key_with_fusion",
        "build",
        "largest_unitary",
        "cpu_gate_scratch",
        "new_with_readback",
        "new_with_readback_and_output_phase",
        "new_with_readback_and_output_phase_and_fusion",
        "validate_gate_capabilities",
    ),
    "circuit.rs": ("try_snapshot", "host_plan"),
    "gate.rs": ("single_qubit_matrix",),
}
CURSOR = re.compile(r"(?<=start\+)([12])(?=,\)\};)")
DIAGONAL = re.compile(
    r"(?<=DiagonalClassification::Eligible\))(&&|\|\|)"
    r"(?=capability\.supports_diagonal_gate\(gate\))"
)
F64 = re.compile(r"(?<=run\.source_gates\(\)\.iter\(\))(\.rev\(\))?(?=\.cloned)")
CPU_SLOTS = re.compile(
    r"letadditional=matchoperation\{PlannedOperation::FusedSingleQubitRun\(run\)=>matchcapability\{"
    r"LoweringCapability::SequentialSingleQubit=>run\.(target_order|source_gates)\(\)\.len\(\),"
    r"LoweringCapability::SequentialSingleQubitF64=>\{run\.(target_order|source_gates)\(\)\.len\(\)\}"
)
CHECK_NAMES = {
    "circuit.validate()?;": "circuit",
    "letlen=state_len(circuit.n_qubits())?;": "width",
    "letinitial_state=ValidatedInitialState::validate(options,backend,len)?;": "initial",
    "validate_gate_capabilities(circuit,backend)?;": "capability",
    "validate_extra_device_allocations(backend,extra_device_allocations)?;": "extra",
}
CHECKS = re.compile("".join(f"({re.escape(x)})|" for x in CHECK_NAMES).rstrip("|"))


CPU_RESERVE = re.compile(
    r"fntry_reserve_vec<T>\(len:usize\)->Result<Vec<T>,CoreError>\{"
    r"letbytes=len\.checked_mul\(std::mem::size_of::<T>\(\)\)"
    r'\.ok_or\(CoreError::ResourceSizeOverflow\{operation:"allocationlength\*elementsize",?\}\)\?;'
    r"letmutvalues=Vec::new\(\);values\.try_reserve_exact\(len\)"
    r"\.map_err\(\|error\|CoreError::ResourceAllocationFailed\{"
    r"requested_bytes:(bytes|len),message:error\.to_string\(\),?\}\)\?;Ok\(values\)\}"
)


def _check_owned_borrow(root: Path, dispatch: str) -> None:
    """Check the CPU and GPU plans and their borrows into the shared launch."""
    plan = (root / CORE / PLAN).read_text()
    execution = (root / CORE / "simulator/cpu/execution.rs").read_text()
    kernels = (root / CORE / "simulator/cpu/kernels.rs").read_text()
    build = squash(extract(plan, "build"))
    invocation = squash(extract(plan, "new_with_readback_and_output_phase_and_fusion"))
    backend = squash(extract(plan, "backend"))
    cold = squash(extract((root / CORE / "circuit.rs").read_text(), "host_plan"))
    seams = [
        ("CpuSequential(Vec<LoweredOperation>)", squash(dispatch)),
        ("letlowered=lower_operations(&planned,capability)?;", build),
        ("(PlanBackend::CpuSequential(lowered),planned_storage)", build),
        (
            "PlanBackend::CpuSequential(ops)|PlanBackend::MetalFused(ops)=>"
            "{lowered_storage_summary(ops)?}",
            build,
        ),
        ("Ok(Self{key,circuit,backend,", build),
        ("Arc::new(HostPlan::build(self,key)?)", cold),
        ("lethost=circuit.host_plan(host_key)?;", invocation),
        ("Ok(Self{host,options,initial_state,", invocation),
        ("->&PlanBackend{&self.host.backend}", backend),
    ]
    select = squash(extract(execution, "cpu_plan_backend"))
    run = squash(extract(execution, "execute_plan"))
    for p, suffix in (("32", ""), ("64", "F64")):
        kernel = squash(extract(kernels, f"run_f{p}"))
        seams += [
            (f"(Precision::F{p},true)=>PlanBackendKind::CpuSequential{suffix},", select),
            (
                f"(Precision::F{p},PlanBackend::CpuSequential(operations))=>"
                f"{{super::kernels::run_f{p}(circuit,&mutstate,Some(operations))}}",
                run,
            ),
            ("lowered_operations:Option<&[LoweredOperation]>", kernel),
            (f"run::<f{p}>(circuit,re,im,lowered_operations)", kernel),
        ]
    shared = squash(extract(kernels, "launch_state"))
    gpu = squash(extract((root / CORE / "simulator/gpu.rs").read_text(), "launch"))
    seams += [
        ("launch_state::<F>(client,re,im,len,circuit,lowered)", squash(extract(kernels, "run"))),
        ("Gpu(Option<Vec<LoweredOperation>>)", squash(dispatch)),
        ("PlanBackend::Gpu(Some(lower_operations(&planned,capability)?))", build),
        ("PlanBackend::Gpu(None)", build),
        ("letPlanBackend::Gpu(operations)=plan.backend()else{", gpu),
        (
            "launch_state::<F>(&client,&mutre,&mutim,real.len(),plan.circuit(),operations.as_deref(),)?;",
            gpu,
        ),
        ("letSome(mutremaining)=loweredelse{", shared),
        ("whileletSome((operation,tail))=remaining.split_first(){", shared),
        ("ifF::FUSE_ROTATIONS{ifletSome(run)=rotation_run(remaining,len){", shared),
        ("remaining=&remaining[run.count..];continue;}}remaining=tail;matchoperation{", shared),
        ("implAmplitudeforf32{constFUSE_ROTATIONS:bool=true;", squash(kernels)),
        ("implAmplitudeforf64{constFUSE_ROTATIONS:bool=false;", squash(kernels)),
    ]
    if any(body.count(expression) != 1 for expression, body in seams):
        raise ValueError("sequential owned Vec or its exact borrowed callback changed")


def checked_model(root: Path) -> tuple[str, str]:
    """Read fixed control-flow, including the payload accessors used in lowering."""
    seen = {}
    bodies = []
    for path, names in WITNESSES.items():
        source = (root / CORE / path).read_text()
        for name in names:
            owner = OWNERS.get(name) if path == PLANNER else None
            declaration = (
                source.split(f"impl {owner} {{", 1)[1].split("\n}", 1)[0] if owner else source
            )
            code = squash(extract(declaration, name))
            if name == "plan_next":
                (seen["cursor"],) = CURSOR.findall(code)
                (seen["diagonal"],) = DIAGONAL.findall(code)
                code = DIAGONAL.sub("@", CURSOR.sub("@", code))
            elif name == "source_gates":
                (seen["fused_source"],) = FUSED_PAYLOAD.findall(code)
                code = FUSED_PAYLOAD.sub("@", code)
            elif name == "lower_operations":
                (seen["f64"],) = F64.findall(code)
                ((seen["slot32"], seen["slot64"]),) = CPU_SLOTS.findall(code)
                code = F64.sub("@", code)
            elif name == "new_with_readback_and_output_phase_and_fusion":
                methods = [m[0] for m in CHECKS.finditer(code)]
                if sorted(methods) != sorted(CHECK_NAMES):
                    raise ValueError("every preflight step must appear exactly once")
                seen["checks"] = [CHECK_NAMES[m] for m in methods] + ["hostPlan"]
                code = CHECKS.sub("@", code)
            bodies.append(f"{sha256(code.encode()).hexdigest()}  {path}:{name}")
    dispatch = (root / CORE / "simulator/dispatch.rs").read_bytes()
    bodies.append(f"{sha256(dispatch).hexdigest()}  simulator/dispatch.rs:owner")
    for item in ("simulator/cpu.rs", "simulator/cpu/kernels.rs"):
        path = CORE / item
        bodies.append(f"{sha256((root / path).read_bytes()).hexdigest()}  {path}")
    _check_owned_borrow(root, dispatch.decode())
    assembly = (root / CORE / ASSEMBLY).read_text()
    reserve_types = {
        "LoweredOperation": ".loweredOperation",
        "FusedTargetMatrix": ".fusedTargetMatrix",
    }
    (outer,) = re.findall(
        r"letmutlowered=try_reserve_vec::<(\w+)>\(lowered_len\)\?;",
        squash(extract(assembly, "lower_operations")),
    )
    (inner,) = re.findall(
        r"letmuttarget_matrices=try_reserve_vec::<(\w+)>\(run.target_order\(\).len\(\)\)\?;",
        squash(extract(assembly, "assemble_single_qubit_run")),
    )
    statevector = (root / CORE / "statevector.rs").read_text()
    reserve = CPU_RESERVE.fullmatch(squash(extract(statevector, "try_reserve_vec")))
    if reserve is None:
        raise ValueError("unsupported actual Vec reservation and typed error mapping")
    allocation_bytes = {"bytes": "_requested", "len": "count"}[reserve[1]]
    guard = seen["diagonal"]
    slots = ", ".join("." + name for name in seen["checks"])
    fused = "gs.drop 1" if seen["fused_source"] else "gs"
    expansion = "(fusedSource gs).reverse" if seen["f64"] else "fusedSource gs"
    slot = {"source_gates": "_source", "target_order": "_targets"}
    slot32 = slot[seen["slot32"]]
    slot64 = slot[seen["slot64"]]
    body = f"""import PlanModel
open PlanModel
namespace NativePlan

def diagonal (f : Family) : Bool :=
  let inventory := match f with | .eligible _ => true | _ => false
  let supports := match f with | .eligible ok => ok | _ => false
  inventory {guard} supports

def next (policy : G → Family) (g : G) (tail : List G) : Block G × List G :=
  match PlanModel.contract (policy g) with
  | .diagonal =>
    (⟨.diagonal, g :: tail.takeWhile (fun x => diagonal (policy x))⟩,
      tail.dropWhile (fun x => diagonal (policy x)))
  | .fused =>
    (⟨.fused, g :: tail.takeWhile (membership policy .fused)⟩,
      tail.dropWhile (membership policy .fused))
  | k => (⟨k, [g]⟩, tail.drop ({seen["cursor"]} - 1))

def fusedSource (gs : List G) := {fused}
def f64Expansion (gs : List G) := {expansion}

-- The sizing fold in the same verified lower_operations body. The f32
-- count is the number of resolved targets, not the number of source gates.
def cpuSlots (f64 : Bool) (tag : Kind) (_source _targets : Nat) : Nat :=
  match tag with
  | .fused => if f64 then {slot64} else {slot32}
  | _ => 1

-- Rust selects the allocation element type before the standard library
-- layout and allocation calls. Byte sizes themselves are platform inputs.
inductive CpuStorageItem
  | loweredOperation
  | fusedTargetMatrix

def cpuLoweredItem : CpuStorageItem := {reserve_types[outer]}
def cpuAssemblyItem : CpuStorageItem := {reserve_types[inner]}

-- The admitted CPU subset of the checked lower_operations and
-- assemble_single_qubit_run bodies. Buffer and coefficient primitives are
-- provided by a caller; this is a source projection, not Rust translation.
inductive CpuCommand (G T M : Type)
  | diagonal (gates : List G)
  | original (gate : G)
  | packed (target : T) (matrix : M)
  | barrier (block : Block G)

def cpuReserve (max bytes count : Nat) (overflow : E)
    (alloc : Nat → Nat → Except E Unit) : Except E Unit :=
  if count * bytes ≤ max then alloc count (count * bytes) else .error overflow

-- Rust calls try_reserve_exact with len, but reports the checked
-- byte count in the typed error. The actual Vec/library effect remains
-- an explicit oracle; a successful reserve is not an initialized value.
def cpuReserveRust (max bytes count : Nat) (overflow : E)
    (denied : Nat → A → E) (tryReserveExact : Nat → Except A Unit) : Except E Unit :=
  cpuReserve max bytes count overflow (fun count _requested =>
    (tryReserveExact count).mapError (denied {allocation_bytes}))

def cpuTarget (compose : T → Except Unit (Option M)) (nonMatrix missing : E)
    (out : List (CpuCommand G T M)) (target : T) : Except E (List (CpuCommand G T M)) :=
  match compose target with
  | .error () => .error nonMatrix
  | .ok none => .error missing
  | .ok (some matrix) => .ok (out ++ [.packed target matrix])

def cpuBlock (f64 : Bool) (targets : Block G → List T)
    (reserve : Nat → Except E Unit) (compose : Block G → T → Except Unit (Option M))
    (nonMatrix missing : E) (b : Block G) : Except E (List (CpuCommand G T M)) :=
  match b.kind with
  | .fused =>
    if f64 then .ok ((f64Expansion b.payload).map CpuCommand.original)
    else do
      reserve (targets b).length
      (targets b).foldlM (cpuTarget (compose b) nonMatrix missing) []
  | .diagonal => .ok [.diagonal b.payload]
  | _ => .ok [.barrier b]

def cpuAppend (emit : Block G → Except E (List C))
    (out : List C) (block : Block G) : Except E (List C) := do
  let chunk ← emit block
  pure (out ++ chunk)

def cpuLower (count : Option Nat) (countOverflow : E) (reserve : Nat → Except E Unit)
    (emit : Block G → Except E (List C)) (blocks : List (Block G)) : Except E (List C) :=
  match count with
  | none => .error countOverflow
  | some slots => do
    reserve slots
    blocks.foldlM (cpuAppend emit) []

-- HostPlan::build preserves the CPU vector; the later storage summary
-- is a separate fallible check, not part of the vector's construction.
def cpuPublish (lowered : Except E (List C)) (storage : List C → Except E Unit) :
    Except E (List C) := do
  let ops ← lowered
  storage ops
  pure ops

def preflight : List Preflight := [{slots}]

end NativePlan
"""
    return body, "\n".join(bodies) + "\n"


if __name__ == "__main__":
    model, receipt = checked_model(Path(sys.argv[1]))
    committed = Path(__file__).resolve().with_name("host.sha256").read_text()
    if receipt != committed:
        raise ValueError("unreviewed planner, execution or preflight context")
    print(model, end="")
