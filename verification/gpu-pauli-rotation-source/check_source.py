"""Connect the QURI gate and the actual Metal and CUDA PauliRotation sources to the proof."""

import argparse
import ast
import re
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract, squash
from quri_pauli import pauli_ids

CORE = "crates/qulomb-core/src/"
DISPATCH = CORE + "simulator/metal/dispatch.rs"
CUDA = CORE + "simulator/runtime/cuda/"
METAL_EXECUTION = CORE + "simulator/metal/execution.rs"
RUN_HOST = CORE + "simulator/runtime/rotation.rs"
RUN_KERNEL = CORE + "kernels/rotation_run.rs"
PYO3_CIRCUIT = "crates/qulomb-python/src/circuit.rs"
CONVERTER = "python/qulomb_quri/convert.py"
CATALOG = "python/qulomb_quri/_generated_gate_compatibility.py"

RUST = {
    RUN_HOST: ("compose", "coefficients", "rotation_term", "rotation_run", "launch_rotation_run"),
    RUN_KERNEL: ("@apply_rotation_run_kernel",),
    DISPATCH: ("launch_gate", "launch_gate_with_offset", "launch_pauli_rotation", "offset_qubit"),
    METAL_EXECUTION: (
        "launch_rotation_run",
        "run_with_options_and_metrics",
        "run_unfused_with_options_and_metrics",
        "run_with_options_and_metrics_inner",
        "execute_to_device_with_fusion",
        "execute_to_device_with_fusion_and_extra",
        "execute_plan_to_device",
        "execute_plan_to_device_with_lifecycle",
        "execute_plan_to_device_with_lifecycle_and_allocation",
    ),
    CORE + "simulator/metal/resource.rs": ("required_address_type", "validate_address_type"),
    CUDA + "execution.rs": ("execute_to_device", "preflight_gate", "validate_gate_parameters"),
    CUDA + "kernels.rs": ("launch_gate", "pauli_rotation_masks", "launch_pauli_rotation"),
    CORE + "simulator/dispatch.rs": ("run_cuda", "run_cuda_f32"),
    CORE + "simulator/density.rs": ("run_cuda",),
    CUDA + "density.rs": ("run_cuda_density", "apply_density_operations"),
    CUDA + "trajectory.rs": ("run_cuda_trajectory",),
    CORE + "simulator/vulkan.rs": ("validate_gate_capabilities",),
    CORE + "simulator/fusion/planner.rs": ("diagonal_classification",),
    CORE + "statevector.rs": ("logical_qubit_mask",),
    PYO3_CIRCUIT: ("pauli", "pauli_rotation", "push"),
    "crates/qulomb-python/src/simulator.rs": ("run", "run_unfused"),
    "crates/qulomb-python/src/simulator/core.rs": ("run_statevector",),
    CORE + "circuit.rs": ("pauli_rotation", "validate_gate"),
    CORE + "gate.rs": (
        "pauli_rotation",
        "validate_pauli_payload",
        "single_qubit_matrix",
        "two_qubit_matrix",
        "sin_cos_to_f32",
    ),
    CORE + "kernels/pauli_rotation.rs": ("@apply_pauli_rotation_kernel",),
}
PYTHON = {
    CONVERTER: (
        "_gate_name",
        "_append_concrete_gate",
        "_convert_circuit",
        "convert_circuit",
        "convert_parametric_circuit",
        "_arity_bounds",
        "_validate_quri_qubit_arity",
        "_normalize_quri_qubit_indices",
        "_read_and_validate_targets",
        "_read_and_validate_controls",
        "_read_quri_parameters",
        "_normalize_quri_scalar_parameters",
        "_require_attr",
        "_convert_direct_gate",
    ),
    "python/qulomb/circuit.py": ("pauli_rotation", "_normalize_paulis", "_append"),
    "python/qulomb/simulator.py": ("run", "_run_unfused", "_run_with_gate_fusion"),
}


def mask_flags(host: str, name: str) -> str:
    """Lower only the actual three independent mask updates and count rule."""
    arm = re.compile(r"Pauli::([XYZ])\s*=>\s*\{([^{}]*)\}")
    block = host.split("match pauli {", 1)[1].split("\n        }", 1)[0]
    arms = arm.findall(block)
    if arm.sub("", block).strip() or [name for name, _ in arms] != ["X", "Y", "Z"]:
        raise ValueError("unrecognized PauliRotation mask arms")
    flags = (
        "flip_mask|=mask",
        "y_mask|=mask",
        "z_mask|=mask",
        "y_count_mod_four=(y_count_mod_four+1)%4",
    )
    cases = []
    for axis, body in arms:
        statements = re.sub(r"\s+", "", body).split(";")
        if (
            statements[-1]
            or len(set(statements)) != len(statements)
            or set(statements[:-1]) - set(flags)
        ):
            raise ValueError(f"unexpected PauliRotation {axis} mask statement")
        values = ", ".join(str(flag in statements).lower() for flag in flags)
        cases.append(f"  | .{axis.lower()} => ({values})")
    return "\n".join([f"def {name} : Axis → Bool \u00d7 Bool \u00d7 Bool \u00d7 Bool", *cases])


def cuda_coefficients(source: str) -> str:
    """Project the actual trig arguments, diagonal slots and rotation coefficient order."""
    dispatch = squash(extract(source, "launch_gate"))
    launch = squash(extract(source, "launch_pauli_rotation"))
    ((phase, real, imag),) = re.findall(
        r"Gate::GlobalPhase\{phi\}=>\{let\(sine,cosine\)=sin_cos_to_f32\((\*phi(?:/2\.0)?)\);"
        r"launch_pauli_pair\(context,buffers,len,0,SingleQubitMatrix\{"
        r"re:\[([^\]]+)\],im:\[([^\]]+)\],\},\)\}",
        dispatch,
    )
    (angle,) = re.findall(r"let\(sine,cosine\)=sin_cos_to_f32\((-?angle(?:/2\.0)?)\);", launch)
    ((c, s),) = re.findall(
        r"apply_pauli_rotation_kernel::launch_unchecked::<f32>\(context\.client\(\),"
        r"cube_count,cube_dim,address_type,BufferArg::from_raw_parts\(buffers\.real\.clone\(\),len\),"
        r"BufferArg::from_raw_parts\(buffers\.imag\.clone\(\),len\),len,targets\.len\(\),"
        r"flip_low,flip_high,y_low,y_high,z_low,z_high,y_count_mod_four,(\w+),(\w+),\);",
        launch,
    )
    terms = {"cosine": "cosine", "sine": "sine", "0.0": "0"}
    slots = ", ".join(
        f"({terms[r]}, {terms[i]})" for r, i in zip(real.split(","), imag.split(","), strict=True)
    )
    phi = "phi / 2" if "/" in phase else "phi"
    theta = ("-" if angle.startswith("-") else "") + ("angle / 2" if "/" in angle else "angle")
    return (
        "def cudaPhase (trig : Rat → Prod Rat Rat) (phi : Rat) :=\n"
        f"  let (sine, cosine) := trig ({phi})\n  [{slots}]\n"
        "def cudaRotation (trig : Rat → Prod Rat Rat) (angle : Rat) :=\n"
        f"  let (sine, cosine) := trig ({theta})\n  ({terms[c]}, {terms[s]})"
    )


def lower_run_writes(root: Path) -> str:
    """Project both left products and the four final complex-pair writes."""
    host = squash(extract((root / RUN_HOST).read_text(), "compose"))
    odd, even = host.split("ifodd_y{Self{", 1)[1].removesuffix("}}}").split("}}else{Self{")

    def row(branch: str) -> str:
        cells = []
        for field, statement in zip("rxyz", branch.removesuffix(",").split(","), strict=True):
            name, rhs = statement.split(":")
            if name != field or not re.fullmatch(r"c\*[rxyz][+-]s\*[rxyz]", rhs):
                raise ValueError(f"unexpected Pauli product: {statement}")
            cells.append(rhs)
        return "(" + ",".join(cells) + ")"

    shader = squash(kernel_source((root / RUN_KERNEL).read_text(), "apply_rotation_run_kernel"))
    body = shader.split("letbi=im[j];", 1)[1].removesuffix(";}")
    fields = []
    slots = ("re[i]", "im[i]", "re[j]", "im[j]")
    for slot, statement in zip(slots, body.split(";"), strict=True):
        dst, rhs = statement.split("=")
        pattern = r"base\*[ab][ri]\+\(d\*[ab][ri](?:[+-][xyz]\*[ab][ri]){3}\)"
        if dst != slot or not re.fullmatch(pattern, rhs):
            raise ValueError(f"unexpected fused Pauli write: {statement}")
        fields.append(rhs)
    ar, ai, br, bi = fields
    return (
        "def leftCompose (odd : Bool) (c s r x y z : Rat) : Prod Rat (Prod Rat (Prod Rat Rat)) :=\n"
        f"  if odd then {row(odd)} else {row(even)}\n"
        "def runWrites (base d x y z ar ai br bi : Rat) : Prod (Prod Rat Rat) (Prod Rat Rat) :=\n"
        f"  (({ar},{ai}),({br},{bi}))"
    )


def lower_masks(root: Path) -> str:
    """Use one axis type and the same independent phase law for both hosts."""
    metal = extract((root / DISPATCH).read_text(), "launch_pauli_rotation")
    source = (root / (CUDA + "kernels.rs")).read_text()
    cuda = extract(source, "pauli_rotation_masks")
    return "\n".join(
        (
            "import Std",
            "namespace MetalPauliRotation",
            "inductive Axis where | x | y | z",
            mask_flags(metal, "sourceMaskFlags"),
            mask_flags(cuda, "cudaMaskFlags"),
            cuda_coefficients(source),
            lower_run_writes(root),
            "end MetalPauliRotation",
        )
    )


def catalog_receipt(root: Path) -> list[str]:
    """Pin the complete two rows and their constructor layout, not the whole catalog."""
    module = ast.parse((root / CONVERTER).read_text())
    if not any(
        isinstance(node, ast.ImportFrom)
        and node.level == 1
        and node.module == "_generated_gate_compatibility"
        and any(item.name == "QURI_GATE_SPECS" and item.asname is None for item in node.names)
        for node in module.body
    ):
        raise ValueError("unknown QURI_GATE_SPECS import")
    nodes = ast.parse((root / CATALOG).read_text()).body
    (table,) = (
        node.value
        for node in nodes
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "QURI_GATE_SPECS" for t in node.targets)
    )
    (layout,) = (n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "QuriGateSpec")
    if not isinstance(table, ast.Dict) or not all(
        isinstance(k, ast.Constant) and isinstance(k.value, str) for k in table.keys
    ):
        raise ValueError("unknown generated QURI gate catalog")
    bindings = [(layout.name, layout)]
    for name in ("Pauli", "PauliRotation"):
        (row,) = (v for k, v in zip(table.keys, table.values, strict=True) if k.value == name)
        bindings.append((name, row))
    return [
        f"{sha256(ast.dump(node).encode()).hexdigest()}  {CATALOG}:{name}"
        for name, node in bindings
    ]


def kernel_source(text: str, name: str) -> str:
    """Check the actual CubeCL string literal without losing its whitespace."""
    body = extract(text, name)
    prefix = text[: text.index(body)]
    if not re.search(
        r'#\[cube\(\s*launch_unchecked,\s*address_type\s*=\s*"dynamic"\s*\)\]\s*'
        r"(?:///[^\n]*\n\s*)*\Z",
        prefix,
    ):
        raise ValueError("unexpected PauliRotation CubeCL dynamic address attribute")
    return body


def receipt(root: Path) -> str:
    """Pin the inspected launch, input/unsupported boundaries and actual kernel."""
    pauli_ids((root / CONVERTER).read_text())
    entries = catalog_receipt(root)
    for file, symbols in RUST.items():
        text = (root / file).read_text()
        if file == RUN_HOST:
            entries.append(f"{sha256(text.encode()).hexdigest()}  {file}:*")
        for name in symbols:
            selected = text
            if file == PYO3_CIRCUIT:
                selected = text.split("\nimpl NativeCircuitBuilder {", 1)[1]
            elif file == CORE + "gate.rs" and name != "sin_cos_to_f32":
                selected = text.split("\nimpl Gate {", 1)[1]
            body = (
                kernel_source(selected, name[1:])
                if name.startswith("@")
                else extract(selected, name)
            )
            entries.append(f"{sha256(body.encode()).hexdigest()}  {file}:{name}")
    for file, symbols in PYTHON.items():
        nodes = ast.walk(ast.parse((root / file).read_text()))
        selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in symbols]
        if sorted(n.name for n in selected) != sorted(symbols):
            raise ValueError(f"PauliRotation entrypoints changed: {file}")
        for node in selected:
            entries.append(f"{sha256(ast.dump(node).encode()).hexdigest()}  {file}:{node.name}")
    return "\n".join(entries) + "\n"


def check_run_routes(root: Path) -> None:
    """Both fused loops consume exactly the launched prefix of the remaining operations."""
    metal = (root / METAL_EXECUTION).read_text()
    cuda = (root / (CUDA + "execution.rs")).read_text()
    bridge = squash(extract(metal, "launch_rotation_run"))
    if "rotation::launch_rotation_run(client,re_handle,im_handle,len,run)" not in bridge:
        raise ValueError("unrecognized Metal rotation operands")
    for source, caller, call in (
        (
            metal,
            "execute_plan_to_device_with_lifecycle_and_allocation",
            "launch_rotation_run(&client,&re_handle,&im_handle,len,&run)?;"
            "kernel_dispatch_count+=1;",
        ),
        (
            cuda,
            "execute_to_device",
            'catch_stage("cuda",LifecycleStage::Launch,||{'
            "launch_rotation_run(context.client(),&buffers.real,&buffers.imag,len,&run,)})?;",
        ),
    ):
        loop = (
            "whileletSome((operation,tail))=remaining.split_first(){"
            "ifletSome(run)=rotation_run(remaining,len){"
            + call
            + "remaining=&remaining[run.count..];continue;}remaining=tail;matchoperation{"
        )
        if squash(extract(source, caller)).count(loop) != 1:
            raise ValueError(f"unrecognized rotation prefix in {caller}")


def check_source(root: Path) -> None:
    """Reject a known production dependency changing without proof review."""
    check_run_routes(root)
    expected = Path(__file__).with_name("host.sha256").read_text()
    actual = receipt(root)
    if actual != expected:
        diff = sorted(set(actual.splitlines()) - set(expected.splitlines()))
        raise ValueError(f"PauliRotation proof source changed: {diff}")


def main() -> None:
    """Emit Lean source only after checking its backing production code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mask-only", action="store_true", help="only for the semantic negative")
    args = parser.parse_args()
    if not args.mask_only:
        check_source(args.root)
    print(lower_masks(args.root))


if __name__ == "__main__":
    main()
