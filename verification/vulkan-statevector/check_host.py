"""Bind the Vulkan model to the selected, reviewed Rust functions and Cargo pins."""

import argparse
import re
import tomllib
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash

VULKAN = "simulator/vulkan.rs"
# Keep literals as-is; removing whitespace inside a string can change a diagnosis.
BODIES = {
    VULKAN: (
        "backend_work",
        "allocate",
        "new",
        "admit_precision",
        "public_client",
        "validate_gate_capabilities",
        "request_plan",
        "admit_features",
        "checked_bytes",
        "preflight",
        "dimensions",
        "decode",
        "run",
        "execute",
    ),
    "circuit.rs": (
        "gates",
        "n_qubits",
        "validate",
        "try_snapshot",
        "try_snapshot_parts",
        "host_plan",
    ),
    "gate.rs": ("kernel_entries", "single_qubit_matrix", "single_qubit_matrix_f64"),
    "simulator/dispatch.rs": (
        "validate_precision",
        "check_gpu_precision",
        "run_vulkan",
        "prepare_vulkan",
        "run_vulkan_shots",
    ),
    "simulator/gpu.rs": (
        "check_capacity",
        "check_grid",
        "client",
        "run",
        "prepare",
        "execute",
        "launch",
        "read",
        "evaluate",
    ),
    "simulator/density.rs": ("run_cuda", "run_vulkan", "run_gpu"),
    "simulator/density/cube.rs": ("execute_gpu",),
    "simulator/trajectory.rs": ("run_vulkan",),
    "simulator/trajectory/gpu.rs": ("preflight", "run"),
    "simulator/gpu/shots.rs": ("shots",),
    "simulator/cpu/kernels.rs": ("launch_state", "launch"),
    "simulator/device_reduction.rs": ("evaluate", "allocate", "read_expectations"),
    "simulator/runtime/folded.rs": (
        "evaluate",
        "evaluate_batch",
        "reduce",
        "check_overlap_capacity",
        "check_overlap_plan",
        "inner_product",
    ),
    "kernels/pauli_expectation/folded.rs": (
        "leaf",
        "eight",
        "sum_eight",
        "first",
        "inner_product",
        "next",
        "finish_serial",
    ),
    "simulator/plan.rs": (
        "validate",
        "materialize",
        "build",
        "largest_unitary",
        "gate_scratch",
        "gate_device_storage",
        "new_with_readback_and_pre_dispatch_outputs",
        "new_with_readback_and_output_phase",
        "new_with_readback_and_output_phase_and_fusion",
        "initial_state",
        "device_allocations",
    ),
    "statevector.rs": (
        "scalar_bytes",
        "state_len",
        "parts",
        "parts_mut",
        "try_zero_with_validated_len",
        "try_basis_with_validated_len",
        "try_from_validated_f32_parts",
    ),
    "kernels/single_qubit.rs": ("@apply_single_qubit_kernel", "restore_logical_index"),
    "kernels/controlled.rs": ("@apply_cnot_kernel", "restore_logical_index"),
    "kernels/measurement.rs": ("amplitude_weight",),
    "kernels/probability.rs": ("@probabilities_kernel",),
    "kernels/pauli_expectation.rs": (
        "@z_expectation_contributions_kernel",
        "@pairwise_sum_kernel",
        "@copy_expectation_scalar_kernel",
        "pauli_contribution",
        "signed_probability",
        "parity_sign",
        "parity_sign_lanes",
    ),
}


def receipt(root: Path) -> str:
    """Fingerprint only the bodies used at this proof boundary."""
    core = root / "crates/qulomb-core"
    result = []
    for path, funcs in BODIES.items():
        text = (core / "src" / path).read_text()
        for fn in funcs:
            body = dynamic_cube(text, fn[1:]) if fn.startswith("@") else extract(text, fn)
            digest = sha256(body.encode()).hexdigest()
            result.append(f"{digest}  {path}:{fn}")
    host = (core / "src" / VULKAN).read_text()
    # The body receipt alone can name a cfg-disabled decoy instead of the live
    # inherent method. Bind both the owning file and its module declaration.
    for relative in (
        f"crates/qulomb-core/src/{VULKAN}",
        "crates/qulomb-core/src/simulator/mod.rs",
        "crates/qulomb-core/src/simulator/gpu.rs",
        "crates/qulomb-core/src/kernels/pauli_expectation/folded.rs",
        "crates/qulomb-core/src/simulator/device_reduction.rs",
        "crates/qulomb-core/src/simulator/prepared.rs",
        "crates/qulomb-core/src/simulator/runtime/host.rs",
        "crates/qulomb-python/src/simulator/core.rs",
    ):
        result.append(f"{sha256((root / relative).read_bytes()).hexdigest()}  {relative}")
    # Tie the live host width to ceil64 in Lean and LocalSize64 in the SPIR-V audit.
    if host.splitlines().count("const WORKGROUP: u32 = 64;") != 1:
        raise ValueError("Vulkan proof source changed: WORKGROUP")
    plan = (core / "src/simulator/plan.rs").read_text()
    host_plan, marker, execution_plan = plan.partition("impl<'a> ExecutionPlan<'a> {")
    if not marker:
        raise ValueError("Vulkan proof source changed: plan scope")
    for kind, body in (("HostPlan", host_plan), ("ExecutionPlan", execution_plan)):
        digest = sha256(extract(body, "circuit").encode()).hexdigest()
        result.append(f"{digest}  simulator/plan.rs:{kind}::circuit")
    request = root / "crates/qulomb-python/src/simulator/request.rs"
    digest = sha256(extract(request.read_text(), "parse_device").encode()).hexdigest()
    result.append(f"{digest}  {request.relative_to(root)}:parse_device")
    lock = tomllib.loads((root / "Cargo.lock").read_text())
    for package in lock["package"]:
        name = package["name"]
        if name in {
            "cubecl",
            "cubecl-core",
            "cubecl-ir",
            "cubecl-runtime",
            "cubecl-spirv",
            "cubecl-wgpu",
            "wgpu",
        }:
            result.append(f"{package['checksum']}  {name}@{package['version']}")
    for path, marker in (
        (
            core / "src/simulator/mod.rs",
            '#[cfg(all(feature = "vulkan", target_os = "linux"))]\n'
            "#[allow(dead_code)]\npub(crate) mod vulkan;",
        ),
        (core / "src/device.rs", '#[cfg(feature = "vulkan")]\n    Vulkan,'),
        (root / "crates/qulomb-python/src/simulator/request.rs", '"vulkan" => Ok(Device::Vulkan)'),
        (root / "python/qulomb/_protocols.py", 'VULKAN = "vulkan"'),
    ):
        body = path.read_text()
        if marker not in body:
            raise ValueError(f"missing Vulkan scope marker: {path.name}")
    return "\n".join(result) + "\n"


def lower_selection(root: Path) -> str:
    """Lower just the captured metadata predicate and original empty error."""
    body = squash(extract((root / "crates/qulomb-core/src" / VULKAN).read_text(), "new"))
    selector = re.findall(
        r"\.into_iter\(\)\.filter\(\|adapter\|\{matches!\(adapter\.get_info\(\)\.device_type,"
        r"wgpu::DeviceType::DiscreteGpu\|wgpu::DeviceType::IntegratedGpu\)\}\)"
        r"\.find\(\|adapter\|\{letinfo=adapter\.get_info\(\);"
        r"info\.backend==wgpu::Backend::Vulkan(&&info\.name==adapter_name)?\}\)"
        r'\.ok_or\(CoreError::DeviceUnavailable\("vulkan"\)\)\?;',
        body,
    )
    if len(selector) != 1:
        raise ValueError("unsupported Vulkan adapter predicate or empty-selection continuation")
    name = " && (a.name == requested)" if selector[0] else ""
    return f"""
namespace VulkanAdmission
def sourceSelect (requested : String) (adapters : List Adapter) : Except Failure Adapter :=
  finish (adapters.find? (fun a => a.isVulkan{name}))

private theorem source_matches_spec (requested : String) (adapters : List Adapter) :
    sourceSelect requested adapters = select requested adapters := rfl

theorem source_selection (requested : String) (adapters : List Adapter) (a : Adapter) :
    (sourceSelect requested adapters = .ok a →
      a ∈ adapters ∧ a.isVulkan = true ∧ a.name = requested) ∧
    (sourceSelect requested adapters = .error .unavailable ↔
      ∀ candidate ∈ adapters, ¬(candidate.isVulkan = true ∧ candidate.name = requested)) := by
  rw [source_matches_spec]
  exact ⟨selected_identity requested adapters a, unavailable_iff_no_exact_match requested adapters⟩

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let extra := (← Lean.collectAxioms ``source_selection).filter (fun name => !allowed.contains name)
  unless extra.isEmpty do
    Lean.throwError m!"unexpected adapter selection axioms: {{extra.toList}}"

-- Consume both directions; an axiom-free one-way statement is not enough.
example (requested : String) (adapters : List Adapter) (a : Adapter) :
    ((∀ candidate ∈ adapters, ¬(candidate.isVulkan = true ∧ candidate.name = requested)) →
      sourceSelect requested adapters = .error .unavailable) ∧
    (a ∈ adapters → a.isVulkan = true → a.name = requested →
      ∃ first, sourceSelect requested adapters = .ok first ∧
        adapters.find? (fun candidate => candidate.isVulkan && candidate.name == requested) =
          some first) := by
  have endpoint := (source_selection requested adapters a).2
  refine ⟨endpoint.mpr, ?_⟩
  intro member backend nameEq
  have notUnavailable : sourceSelect requested adapters ≠ .error .unavailable :=
    fun refusal => endpoint.mp refusal a member ⟨backend, nameEq⟩
  rw [source_matches_spec] at notUnavailable ⊢
  unfold select at notUnavailable ⊢
  cases found : adapters.find? (fun b => b.isVulkan && b.name == requested) with
  | none => simp [found, finish] at notUnavailable
  | some first => exact ⟨first, rfl, rfl⟩
end VulkanAdmission
"""


def transfer_source(source: str) -> str:
    """Capture publication order and plane ownership for the shared GPU execution."""
    execute = squash(extract(source, "execute"))
    launch = squash(extract(source, "launch"))
    read = squash(extract(source, "read"))
    for marker in (
        "letplane=len.checked_mul(options.precision.scalar_bytes())",
        "lettransfer=matches!(readback,PlanReadback::StateVector);",
        "StateVectorPartsMut::F32{re,im}=>{self.launch(client,limit,&plan,re,im,transfer)}",
        "StateVectorPartsMut::F64{re,im}=>{self.launch(client,limit,&plan,re,im,transfer)}",
    ):
        if execute.count(marker) != 1:
            raise ValueError("changed state allocation or plane order")
    if "ifbytes.len()!=size_of_val(dst){returnErr(" not in read or not read.endswith(
        "dst.copy_from_slice(F::from_bytes(&bytes));Ok(())})}"
    ):
        raise ValueError("incomplete readback")
    steps = {
        "letmutre=runtime::host::upload(&client,real)?;": "uploadReal",
        "letmutim=runtime::host::upload(&client,imag)?;": "uploadImag",
        (
            "launch_state::<F>(&client,&mutre,&mutim,real.len(),"
            "plan.circuit(),operations.as_deref(),)?;"
        ): "launch",
        "resident.synchronize()?;": "sync",
    }
    if any(launch.count(token) != 1 for token in steps):
        raise ValueError("changed GPU launch")
    if not launch.endswith(
        "iftransfer{resident.read(&resident.re,real)?;resident.read(&resident.im,imag)?;}Ok(resident)}"
    ):
        raise ValueError("changed readback planes")
    order = ", ".join("." + steps[token] for token in sorted(steps, key=launch.index))
    return f"""
inductive Step where
  | uploadReal | uploadImag | launch | sync | readReal | readImag
  deriving DecidableEq

def issued (transfer : Bool) : List Step :=
  [{order}] ++ if transfer then [.readReal, .readImag] else []
"""


def lower_precision(root: Path) -> str:
    """Extract the scalar selected by each reached public GPU command."""
    sim = root / "crates/qulomb-core/src/simulator"
    source = (sim / "gpu.rs").read_text()
    gpu = squash(source)
    widths = squash(extract((sim.parent / "statevector.rs").read_text(), "scalar_bytes"))
    density = squash(extract((sim / "density/cube.rs").read_text(), "execute_gpu"))
    shots = squash(extract((sim / "gpu/shots.rs").read_text(), "shots"))
    trajectory = squash(extract((sim / "trajectory/gpu.rs").read_text(), "run"))
    guard = squash(
        extract((root / "crates/qulomb-core/src" / VULKAN).read_text(), "admit_precision")
    )
    (required,) = re.findall(
        r"ifprecision==Precision::(F32|F64)&&!features.contains\(wgpu::Features::SHADER_F64\)",
        guard,
    )
    rows = []
    for path, body, pattern in (
        (
            "probabilities",
            gpu,
            r"Precision::(F32|F64)=>\{device_reduction::probabilities::<(f32|f64)>",
        ),
        ("width", widths, r"Self::(F32|F64)=>std::mem::size_of::<(f32|f64)>"),
        ("density", density, r"Precision::(F32|F64)=>run::<(f32|f64)>"),
        (
            "densityLaunch",
            density,
            r"Precision::(F32|F64)=>run::<f\d+>\(client,request,len,estimate,launch_(f32|f64)_with_offset,",
        ),
        ("overlap", gpu, r"Precision::(F32|F64)=>device_reduction::inner_product::<(f32|f64)>"),
        ("pauli", gpu, r"Precision::(F32|F64)=>device_reduction::evaluate::<(f32|f64)>"),
        ("shots", shots, r"Precision::(F32|F64)=>run.execute::<(f32|f64)>"),
        (
            "trajectory",
            trajectory,
            r"StateVectorPartsMut::(F32|F64)\{re,im\}=>\{execute\(&client,&request,shots,\(re,im\),launch_(f32|f64)\)",
        ),
    ):
        arms = re.findall(pattern, body)
        if sorted(p for p, _ in arms) != ["F32", "F64"]:
            raise ValueError(f"missing or ambiguous GPU precision arms: {path}")
        rows.extend(f"  | .{path}, .{p.lower()} => .{scalar}" for p, scalar in arms)
    return f"""
namespace VulkanRoutes
open DeviceAdmission
inductive Command where
  | probabilities | overlap | pauli | shots | trajectory | width | density | densityLaunch

{transfer_source(source)}

def scalar : Command → Precision → Precision
{chr(10).join(rows)}

def shaderAllowed (p : Precision) (enabled : Bool) : Bool :=
  !(p == .{required.lower()} && !enabled)

end VulkanRoutes
"""


def main() -> None:
    """Fail closed; updates must re-audit the source obligations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--emit-precision", action="store_true")
    parser.add_argument("--emit-selection", action="store_true")
    args = parser.parse_args()
    if args.emit_precision:
        print(lower_precision(args.root), end="")
        return
    if args.emit_selection:
        print(lower_selection(args.root), end="")
        return
    actual = receipt(args.root)
    expected = Path(__file__).with_name("host.sha256").read_text()
    if actual != expected:
        for want, got in zip(expected.splitlines(), actual.splitlines(), strict=True):
            if want != got:
                raise SystemExit(f"Vulkan proof source changed: {got.split('  ')[1]}")
        raise SystemExit("Vulkan proof source changed")
    print(actual, end="")


if __name__ == "__main__":
    main()
