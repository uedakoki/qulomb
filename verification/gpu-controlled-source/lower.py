# ruff: noqa: RUF001  # Lean's emitted product type syntax.
"""Lower the shared controlled-matrix writes and their CPU and CUDA operands."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash

CORE = Path("crates/qulomb-core/src")
KERNEL = "kernels/multi_controlled.rs"
CPU = "simulator/cpu/kernels.rs"
CUDA = "simulator/runtime/cuda/kernels.rs"
WITNESSES = {
    KERNEL: ("restore_logical_index", "apply_multi_controlled_kernel"),
    CPU: (
        "run_f32",
        "run_f64",
        "launch_f32_with_offset",
        "launch_f64_with_offset",
        "launch_f32",
        "launch_f64",
        "run",
        "launch_state",
        "resident",
        "offset",
        "grid",
        "launch",
    ),
    "circuit.rs": ("try_snapshot", "validate_gate"),
    "gate.rs": ("multi_controlled", "single_qubit_matrix", "kernel_entries"),
    "simulator/runtime/cuda/execution.rs": ("preflight_gate",),
    CUDA: (
        "execute_prepared_gate_with_offset",
        "logical_lanes",
        "logical_lanes_u64",
        "required_address_type",
        "cuda_address_type",
        "launch_gate",
        "offset_qubit",
        "multi_controlled_geometry",
        "multi_controlled_grid",
        "checked_gate_grid",
        "launch_multi_controlled",
    ),
    "simulator/fusion/planner.rs": (
        "plan_operations",
        "plan_next",
        "diagonal_classification",
        "strict_diagonal",
    ),
    "simulator/fusion/assembly.rs": ("lower_operations",),
    "simulator/plan.rs": ("build", "largest_unitary"),
    "simulator/metal/dispatch.rs": (
        "offset_qubit",
        "launch_gate",
        "launch_gate_with_offset",
        "launch_multi_controlled",
    ),
    "simulator/metal/execution.rs": ("execute_plan_to_device_with_lifecycle_and_allocation",),
    "simulator/metal/resource.rs": (
        "logical_lanes",
        "logical_usize_lanes",
        "required_address_type",
        "validate_address_type",
    ),
    "statevector.rs": ("from_u64", "logical_qubit_mask"),
}
CONTROL_TEST = re.compile(r"(?<=if\(index&controls\)!=)(controls|0)(?=\|\|)")
WRITES = re.compile(r"(re\[index\]|im\[index\]|re\[flipped\]|im\[flipped\])=([^;]+);")
MATRIX_ENTRY = re.compile(r"m([01])([01])_(re|im)")
AMPLITUDE = re.compile(r"a([01])_(re|im)")
WRITE_ORDER = ["re[index]", "im[index]", "re[flipped]", "im[flipped]"]
CUDA_KERNEL_ARGS = re.compile(
    r"apply_multi_controlled_kernel::launch_unchecked::<f32>\("
    r"context\.client\(\),cube_count,cube_dim,address_type,"
    r"BufferArg::from_raw_parts\(buffers\.real\.clone\(\),len\),"
    r"BufferArg::from_raw_parts\(buffers\.imag\.clone\(\),len\),"
    r"controls_low,controls_high,target_low,target_high,len,"
    r"((?:[ri][01][01],){8})\);"
)
CPU_KERNEL_ARGS = re.compile(
    r"apply_multi_controlled_kernel::launch_unchecked::<F>\("
    r"client,count,dim,address,real,imag,maskasu32,\(mask>>32\)asu32,"
    r"index\(\*target\)\?asu32,0,len,((?:[ri]\[[0-3]\],){8})\)"
)


def row_source(body: str, *, cpu: bool) -> tuple[str, str]:
    """Project the actual CPU or CUDA scalar order into the shared kernel."""
    pattern = CPU_KERNEL_ARGS if cpu else CUDA_KERNEL_ARGS
    (args,) = pattern.findall(body)
    order = args.rstrip(",").split(",")
    if cpu:
        order = [f"{arg[0]}{int(arg[2]):02b}" for arg in order]

    # The independently tested SingleQubitMatrix packer and the remainder
    # of this launch are checked verbatim by the normal host receipt.
    def matrix_at(slot: int) -> str:
        fields = [
            f"(m {arg[1]} {arg[2]}).{_field('re' if arg[0] == 'r' else 'im')}"
            for arg in order[2 * slot : 2 * slot + 2]
        ]
        return "(" + ", ".join(fields) + ")"

    pairs = [matrix_at(slot) for slot in range(4)]
    definition = (
        f"def {'cpu' if cpu else 'cuda'} (m : Fin 2 → Fin 2 → Rat × Rat) (a b : Rat × Rat) : "
        "(Rat × Rat) × (Rat × Rat) :=\n"
        f"  metal (fun r c => if r = 0 then (if c = 0 then {pairs[0]} else {pairs[1]}) "
        f"else (if c = 0 then {pairs[2]} else {pairs[3]})) a b"
    )
    if cpu:
        definition += "\n\ndef cpu32 := cpu\ndef cpu64 := cpu"
    return definition, pattern.sub(lambda match: match[0].replace(args, "@"), body)


def lower_math(text: str) -> str:
    """Translate only sums/differences of expected scalar times loaded amplitude."""

    def coefficient(m: re.Match[str]) -> str:
        return f"(m {m[1]} {m[2]}).{_field(m[3])}"

    terms = re.split(r"([+-])", text)
    for index in range(0, len(terms), 2):
        left, _, right = terms[index].partition("*")
        m, a = MATRIX_ENTRY.fullmatch(left), AMPLITUDE.fullmatch(right)
        if m is None or a is None:
            raise ValueError(f"unrecognized row expression term {terms[index]}")
        terms[index] = f"{coefficient(m)} * a{a[1]}.{_field(a[2])}"
    return " ".join(terms)


def _field(plane: str) -> str:
    return "1" if plane == "re" else "2"


def checked_model(root: Path) -> tuple[list[str], str]:
    """Return lowered expressions and the checked source-context receipt."""
    definitions = []
    receipt = []
    for path, expected in (
        (
            "statevector.rs",
            ("usecrate::error::CoreError;", "pubconstLOGICAL_INDEX_BITS:usize=u64::BITSasusize;"),
        ),
        (CUDA, ("multi_controlled::apply_multi_controlled_kernel,",)),
        (
            CPU,
            (
                "multi_controlled::apply_multi_controlled_kernel,",
                "implAmplitudeforf32{constFUSE_ROTATIONS:bool=true;"
                "fncoefficient(value:f64)->Self{valueasf32}}",
                "implAmplitudeforf64{constFUSE_ROTATIONS:bool=false;"
                "fncoefficient(value:f64)->Self{value}}",
            ),
        ),
        (
            "simulator/metal/dispatch.rs",
            (
                "statevector::{logical_qubit_mask,try_reserve_vec,LogicalIndexLanes},",
                "multi_controlled::apply_multi_controlled_kernel,",
            ),
        ),
    ):
        body = squash((root / CORE / path).read_text())
        if any(body.count(marker) != 1 for marker in expected):
            raise ValueError(f"unreviewed host width or kernel binding: {path}")
    for path, names in WITNESSES.items():
        source = (root / CORE / path).read_text()
        for name in names:
            body = squash(
                (dynamic_cube if name == "apply_multi_controlled_kernel" else extract)(source, name)
            )
            if name == "apply_multi_controlled_kernel":
                (rhs,) = CONTROL_TEST.findall(body)
                # Equal-to-mask is the accepted contract. The alternative also
                # lowers, so a weak predicate must fail the Lean obligation.
                early = "c" if rhs == "controls" else "0"
                definitions.append(
                    f"def active (x c q : Nat) : Bool := decide ((x &&& c) = {early}) && "
                    "!x.testBit q"
                )
                body = CONTROL_TEST.sub("@", body)
                writes = WRITES.findall(body)
                if [dest for dest, _ in writes] != WRITE_ORDER:
                    raise ValueError(f"unexpected component write order in {name}")
                a, b, c, d = [lower_math(expr) for _, expr in writes]
                definitions.append(
                    "def metal (m : Fin 2 → Fin 2 → Rat × Rat) (a0 a1 : Rat × Rat) : "
                    f"(Rat × Rat) × (Rat × Rat) :=\n  (({a}, {b}), ({c}, {d}))"
                )
                body = WRITES.sub(lambda match: f"{match[1]}=@;", body)
            if (path, name) in ((CUDA, "launch_multi_controlled"), (CPU, "launch")):
                definition, body = row_source(body, cpu=path == CPU)
                definitions.append(definition)
            receipt.append(f"{sha256(body.encode()).hexdigest()}  {path}:{name}")
    return definitions, "\n".join(receipt) + "\n"


if __name__ == "__main__":
    exact = Path(__file__).resolve().with_name("host.sha256").read_text()
    terms, receipt = checked_model(Path(sys.argv[1]))
    if receipt != exact:
        raise ValueError("changed Rust dispatch, guard, or coefficient transport")
    print("import Std\nnamespace NativeControlled\n")
    print("\n\n".join(terms))
    print("\nend NativeControlled")
