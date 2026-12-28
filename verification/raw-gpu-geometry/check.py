# ruff: noqa: RUF001  # Lean uses the product and logical disjunction symbols.
"""Check Qulomb launch arguments, guards and failures with supplied device properties."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from lower_gpu_density import extract, squash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = Path("crates/qulomb-core/src")
METAL = CORE / "simulator/metal/dispatch.rs"
ROTATION = CORE / "simulator/runtime/rotation.rs"
CUDA = CORE / "simulator/runtime/cuda/kernels.rs"
RUNTIME = CORE / "simulator/runtime.rs"
METAL_RES = CORE / "simulator/metal/resource.rs"
CUDA_RES = CORE / "simulator/runtime/cuda/resource.rs"
STATE = CORE / "statevector.rs"
PLAN_RES = CORE / "simulator/resource.rs"
PAIR = ("single_qubit", "apply_single_qubit_kernel", "pair_count")
CNOT = ("controlled", "apply_cnot_kernel", "len")
CZ = ("controlled", "apply_cz_kernel", "len")
SWAP = ("swap", "apply_swap_kernel", "len")
TOFFOLI = ("controlled", "apply_toffoli_kernel", "len")
UNITARY = ("unitary", "apply_unitary_kernel", "len")
# Real launchers, not the supported-Gate table. Decomposed/fused entries that
# share a launcher are bound by the raw coordinators and routers below.
LAUNCHES = (
    (METAL, "launch_single_qubit", "pair_count", PAIR),
    (
        METAL,
        "launch_fused_single_qubit_chunk",
        "len",
        ("single_qubit", "apply_fused_single_qubit_run_kernel", "len"),
    ),
    (METAL, "launch_diagonal_run", "len", ("diagonal", "apply_diagonal_run_kernel", "len")),
    (METAL, "launch_cnot", "len", CNOT),
    (METAL, "launch_cz", "len", CZ),
    (METAL, "launch_swap", "len", SWAP),
    (METAL, "launch_toffoli", "len", TOFFOLI),
    (METAL, "launch_two_qubit", "len", ("two_qubit", "apply_two_qubit_kernel", "len")),
    (
        METAL,
        "launch_multi_controlled",
        "len",
        ("multi_controlled", "apply_multi_controlled_kernel", "len"),
    ),
    (
        METAL,
        "launch_pauli_rotation",
        "len",
        ("pauli_rotation", "apply_pauli_rotation_kernel", "len"),
    ),
    (ROTATION, "launch_rotation_run", "len", ("rotation_run", "apply_rotation_run_kernel", "len")),
    (METAL, "launch_unitary_with_offset", "len", UNITARY),
    (CUDA, "launch_single_qubit", "pair_count", PAIR),
    (CUDA, "launch_pauli_pair", "pair_count", PAIR),
    (CUDA, "launch_controlled", "len", CNOT),
    (CUDA, "launch_controlled", "len", CZ),
    (CUDA, "launch_swap", "len", SWAP),
    (CUDA, "launch_toffoli", "len", TOFFOLI),
    (
        CUDA,
        "launch_multi_controlled",
        "len",
        ("multi_controlled", "apply_multi_controlled_kernel", "len"),
    ),
    (
        CUDA,
        "launch_pauli_rotation",
        "len",
        ("pauli_rotation", "apply_pauli_rotation_kernel", "len"),
    ),
    (CUDA, "launch_unitary", "len", UNITARY),
    (CUDA, "launch_h", "pair_count", PAIR),
    (CUDA, "launch_cnot", "TWO_QUBIT_STATE_LEN", CNOT),
)
SEAMS = {
    RUNTIME: ("gate_axes", "gate_grid"),
    METAL: ("launch_gate", "launch_gate_with_offset", "launch_cost_bounded_single_qubit_run"),
    CORE / "simulator/metal/execution.rs": (
        "run_with_options_and_metrics_inner",
        "execute_plan_to_device_with_lifecycle_and_allocation",
    ),
    ROTATION: ("rotation_term", "rotation_run"),
    METAL_RES: (
        "preflight_execution_buffers",
        "required_address_type",
        "validate_address_type",
    ),
    CUDA: (
        "execute_prepared_gate",
        "execute_prepared_gate_with_offset",
        "launch_gate",
        "required_address_type",
        "cuda_address_type",
        "multi_controlled_grid",
        "checked_gate_grid",
    ),
    CORE / "simulator/runtime/cuda/execution.rs": (
        "execute_to_device",
        "run_h_baseline_with_context",
        "run_cnot_baseline_with_context",
    ),
}


def _read(path: Path) -> str:
    return (ROOT / path).read_bytes().decode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


def _args(call: str) -> list[str]:
    # These launch calls have no commas in type parameters. Only nested
    # buffer/clone calls and array args need grouping; reject other shapes.
    items = []
    depth = 0
    start = 0
    for idx, char in enumerate(call):
        depth += (char in "([{") - (char in ")]}")
        if char == "," and depth == 0:
            items.append(call[start:idx].strip())
            start = idx + 1
    _need(depth == 0, "unbalanced launch arguments")
    if call[start:].strip():
        items.append(call[start:].strip())
    return items


def _fused_arity(members: list[str], args: list[str], shader: str) -> int:
    """Bind the fixed host wire to the actual ordered shader field/branch slots."""
    low = re.findall(r"^target(\d+)_low$", "\n".join(members), re.M)
    n = len(low)
    _need(n != 0 and low == list(map(str, range(n))), "unexpected fused target ABI slots")
    for i in range(n):
        for part in ("low", "high"):
            offset = members.index(f"target{i}_{part}")
            _need(args[4 + offset] == f"target_lanes[{i}].{part}", "fused target slot transfer")
        for j, term in enumerate(("00", "01", "10", "11")):
            for k, part in enumerate(("re", "im")):
                offset = members.index(f"m{term}_{part}{i}")
                _need(
                    args[4 + offset] == f"matrix_entries[{i}][{2 * j + k}]",
                    "fused matrix slot transfer",
                )
    branches = re.findall(r"\bif target_count > (\d+) \{", shader)
    _need(branches == low, "unexpected fused target branches")
    _need(args[-2:] == ["target_count", "combination_count"], "fused active-slot metadata")
    return n


def _shape(
    host: str, kernel: str, fn: str, work: str, guard: str, backend: str
) -> tuple[str, int | None]:
    client = "context.client()" if backend == "cuda" else "client"
    host_grid = host
    if backend == "cuda" and fn in ("launch_pauli_pair", "launch_pauli_rotation"):
        operands = (
            'len.max(stride), stride_high, "Pauli pair",'
            if fn == "launch_pauli_pair"
            else 'targets.len(),mask_high,"PauliRotation"'
        )
        grid = (
            "let (cube_count, cube_dim, address_type) = "
            f"checked_gate_grid(context,{work},{operands})?;"
        )
        coord = (squash(grid),)
        host_grid = squash(host)
    elif backend == "cuda" and fn == "launch_multi_controlled":
        coord = (
            "let (cube_count, cube_dim, address_type) =\n"
            f"        multi_controlled_grid(context, {work}, controls_high, target)?;",
        )
    elif fn == "launch_h" or work == "TWO_QUBIT_STATE_LEN":
        coord = (
            f"let cube_dim = CubeDim::new({client}, {work});",
            f"let cube_count = calculate_cube_count_elemwise({client}, {work}, cube_dim);",
        )
    else:
        error = ".map_err(CoreError::BackendExecutionFailed)" if backend == "metal" else ""
        coord = (
            f"let(cube_count,cube_dim,address_type)=gate_grid({client},{work},address_type){error}?;",
        )
        host_grid = squash(host)
    for line in coord:
        _need(host_grid.count(line) == 1, f"{fn}: wrong actual work for launch")
    # Leading guard must terminate the actual shader entry, not a comment or later branch.
    entry = re.search(r"\)\s*\{\s*if\s+ABSOLUTE_POS\s*>=\s*(\w+)\s*\{\s*terminate!\(\);", kernel)
    _need(entry is not None and entry[1] == guard, f"{fn}: missing entry comparison")
    sig = kernel.partition("(")[2].partition(")")[0]
    members = [arg.partition(":")[0] for arg in _args(sig)]
    _need(members.count(guard) == 1, f"{fn}: no live guard argument")

    # Rustfmt emits the call and its closing parenthesis at the same indent.
    declaration = kernel.partition("(")[0].removeprefix("pub fn ")
    name, _, bounds = declaration.partition("<")
    if name in ("apply_fused_single_qubit_run_kernel", "apply_rotation_run_kernel"):
        _need(not bounds, f"{fn}: changed fixed-precision kernel")
        name = f"{name}::launch_unchecked"
    else:
        expected = (
            "F: Float + LaunchArg>"
            if name
            in (
                "apply_single_qubit_kernel",
                "apply_two_qubit_kernel",
                "apply_multi_controlled_kernel",
                "apply_pauli_rotation_kernel",
            )
            else "F: Float>"
        )
        _need(bounds == expected, f"{fn}: changed shared kernel precision")
        name = f"{name}::launch_unchecked::<f32>"
    (call,) = re.finditer(rf"^( +){name}\(\n(.*?)^\1\)", host, flags=re.M | re.S)
    args = _args(call[2])
    width = (
        "AddressType::U32" if fn == "launch_h" or work == "TWO_QUBIT_STATE_LEN" else "address_type"
    )
    _need(args[:4] == [client, "cube_count", "cube_dim", width], f"{fn}: geometry or width bypass")
    _need(args[4 + members.index(guard)] == work, f"{fn}: wrong live shader extent")
    fused_arity = (
        _fused_arity(members, args, kernel) if fn == "launch_fused_single_qubit_chunk" else None
    )
    if work == "pair_count":
        _need("let pair_count = len / 2;" in host, f"{fn}: not half-state work")
        return "pair", None
    return ("fixedFour" if work == "TWO_QUBIT_STATE_LEN" else "full"), fused_arity


def _host() -> tuple[str, list[dict[str, str]], int]:
    bodies = {
        (path, name): extract(_read(path), name) for path, fns in SEAMS.items() for name in fns
    }
    # Resolve the named launch/grid imports too, not just calls with the right spelling.
    for path in (METAL, ROTATION, CUDA):
        boundary = "\nconst MAX_ROTATIONS:" if path == ROTATION else "\npub(super) "
        bodies[path, "imports"] = _read(path).split(boundary, 1)[0]
    rows = []
    fused_abis = []
    for path, fn, work, (module, kernel, guard) in LAUNCHES:
        kpath = CORE / "kernels" / f"{module}.rs"
        shader_src = _read(kpath)
        host = bodies.setdefault((path, fn), extract(_read(path), fn))
        shader = bodies.setdefault((kpath, kernel), extract(shader_src, kernel))
        attrs = shader_src[: shader_src.index(shader)].rsplit("#[cube", 1)[-1]
        _need('(launch_unchecked, address_type = "dynamic")]' in attrs, f"{kernel}: static ABI")
        backend = {METAL: "metal", CUDA: "cuda", ROTATION: "shared"}[path]
        task, fused_arity = _shape(host, shader, fn, work, guard, backend)
        if fused_arity is not None:
            fused_abis.append(fused_arity)
        rows.append(
            {"backend": backend, "host": fn, "kernel": kernel, "task": task, "guard": guard}
        )
    # Both pair launchers must feed the identical packed matrix and stride slots.
    start = "let [r00, i00,"
    pair = bodies[CUDA, "launch_pauli_pair"]
    single = bodies[CUDA, "launch_single_qubit"]
    _need(pair[pair.index(start) :] == single[single.index(start) :], "CUDA pair wire order")
    names = _read(CORE / "simulator/runtime/cuda.rs")
    for name, n in (("ONE", 2), ("TWO", 4)):
        _need(
            re.search(rf"^const {name}_QUBIT_STATE_LEN: usize = {n};$", names, re.M) is not None,
            "CUDA diagnostic extent",
        )
    receipt = "".join(f"{_sha(s.encode())}  {p}:{n}\n" for (p, n), s in bodies.items())
    (fused_abi,) = fused_abis
    return receipt, rows, fused_abi


def _admission(out: Path) -> None:
    # Verify whole files before selecting bodies. An inactive look-alike
    # declaration, altered import, or return before preflight must not pass.
    paths = {
        STATE,
        PLAN_RES,
        CORE / "simulator/mod.rs",
        CORE / "kernels/mod.rs",
        CORE / "simulator/plan.rs",
        RUNTIME,
        CORE / "simulator/runtime/cuda.rs",
        CORE / "simulator/metal.rs",
        CORE / "simulator/metal/device.rs",
        CORE / "simulator/metal/readback.rs",
        CORE / "simulator/metal/runtime.rs",
        CUDA_RES,
        *SEAMS,
        *(CORE / "kernels" / f"{item[3][0]}.rs" for item in LAUNCHES),
    }
    receipt = "".join(f"{_sha(_read(p).encode())}  {p}\n" for p in sorted(paths))
    _need(
        receipt == (HERE / "admission.sha256").read_text(), "changed raw allocation/launch source"
    )
    (out / "admission.sha256").write_text(receipt)

    def cut(path: Path, first: str, last: str) -> str:
        source = _read(path)
        seek = source.index(first)
        begin = source.rfind("#[derive", 0, seek)
        return source[begin : source.index(last, seek)]

    def functions(path: Path, *names: str) -> str:
        return "\n".join(extract(_read(path), name) for name in names)

    align = functions(METAL_RES, "checked_aligned_bytes")
    _need(
        all(
            leaf in align
            for leaf in (
                "alignment <= 1",
                "remainder = bytes % alignment",
                "remainder == 0",
                ".checked_add(alignment - remainder)",
            )
        ),
        "unsupported Metal alignment projection",
    )

    # Compile the actual work expressions and grid calls, stopping before any device launch.
    def pauli_grid(name: str, inputs: str, first: str) -> str:
        host = functions(CUDA, f"launch_pauli_{name}")
        start = host.index(first)
        end = host.index(")?;", host.index("checked_gate_grid(", start)) + 3
        return (
            f"pub(super) fn {name}(context: &CudaContext, len: usize, {inputs})"
            " -> Result<(CubeCount, CubeDim, AddressType), String> {\n"
            + host[start:end]
            + "\nOk((cube_count, cube_dim, address_type))\n}\n"
        )

    def controlled(path: Path, name: str, args: str, error: str) -> str:
        host = functions(path, name)
        start = host.index("let address_type =")
        end = host.index("?;", host.index("gate_grid(", start)) + 2
        return (
            f"pub(super) fn controlled({args}, len: usize) -> Result<CubeCount, {error}> {{"
            + host[start:end]
            + "let _ = (cube_dim, address_type); Ok(cube_count)}\n"
        )

    admission = (
        functions(RUNTIME, "gate_axes", "gate_grid").replace(
            "pub(super) fn gate_grid", "fn gate_grid"
        )
        + "\n"
        + functions(STATE, "state_len")
        + cut(STATE, "struct LogicalIndexLanes", "/// Split a logical u64 value into low/high")
        + cut(STATE, "pub enum Precision", "#[cfg(all(kani")
        + cut(STATE, "pub(crate) struct ResourceEstimate", "#[cfg(all(kani")
        + cut(PLAN_RES, "enum DeviceAllocationMember", "impl DeviceAllocationMember {\n    fn kind")
        + "mod metal { use super::*;\n"
        + cut(
            METAL_RES, "struct MetalResourceLimits", "#[derive(Clone, Copy, Debug, PartialEq, Eq)]"
        )
        + functions(
            METAL_RES,
            "resource_limits",
            "checked_aligned_bytes",
            "preflight_allocation",
            "preflight_execution_buffers",
            "required_address_type",
            "validate_address_type",
        )
        + controlled(
            METAL,
            "launch_cnot",
            "client: &Client, control_lanes: LogicalIndexLanes, target_lanes: LogicalIndexLanes",
            "CoreError",
        )
        + "\n}\nmod resource { use super::*;\n"
        + functions(
            CUDA_RES,
            "state_component_bytes",
            "state_buffers_bytes",
            "checked_device_bytes",
            "unitary_resource_allocation_bytes",
            "max_allocation_bytes",
            "preflight_allocation",
        )
        + "\n}\nmod cuda { use super::*;\n"
        + functions(CORE / "simulator/runtime/cuda/execution.rs", "preflight_device_allocations")
        + functions(CUDA, "required_address_type")
        + "\n"
        + functions(CUDA, "cuda_address_type")
        + controlled(
            CUDA,
            "launch_controlled",
            "context: &CudaContext, control: usize, target: usize",
            "String",
        )
        + functions(CUDA, "checked_gate_grid")
        + "\npub(super) "
        + functions(CUDA, "multi_controlled_grid")
        + pauli_grid("pair", "stride: usize, stride_high: u32", "let pair_count =")
        + pauli_grid(
            "rotation",
            "targets: &[usize], flip_high: u32, y_high: u32, z_high: u32",
            "let mask_high =",
        )
        + "\n}\nmod runtime { use super::*;\n"
        + cut(RUNTIME, "enum LifecycleStage", "\n}")
        + "\n}\nimpl LifecycleStage {\n"
        + functions(RUNTIME, "label")
        + "\n}\n"
        + functions(RUNTIME, "stage_error", "catch_stage")
        + "\n}\nuse runtime::{LifecycleStage, catch_stage};\n"
    )
    (out / "admission.rs").write_text(admission)


def _prior_routes(out: Path, fused_abi: int) -> None:
    """Reuse established live route receipts without rebuilding their probes."""
    stages = ROOT / "verification"
    sources = (
        ("device-admission", "check_source", "fingerprints()", "admission_source.sha256"),
        ("cuda-schedule-source", "check_trace", "receipt(Path.cwd())", "host.sha256"),
        ("metal-sequence", "check", "receipt()", "host.sha256"),
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path; from check_host import check_pair_launch; "
            "check_pair_launch(Path('crates/qulomb-core/src'))",
        ],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": str(stages / "gpu-pair-source")},
        check=True,
    )
    lines = []
    for stage, module, call, expected in sources:
        source = f"from pathlib import Path; from {module} import {call.split('(')[0]};"
        if stage == "metal-sequence":
            source += (
                "from check import _check_serial_facade, _chunk_limit;"
                "_check_serial_facade(); print(_chunk_limit());"
            )
        source += f"print({call}, end='')"
        env = os.environ | {
            "PYTHONPATH": os.pathsep.join(
                str(stages / s) for s in (stage, "noise-source", "pair-index")
            )
        }
        current = subprocess.check_output([sys.executable, "-B", "-c", source], cwd=ROOT, env=env)
        if stage == "metal-sequence":
            limit, _, current = current.partition(b"\n")
            expected_limit = f"const MAX_FUSED_TARGETS_PER_DISPATCH: usize = {fused_abi};".encode()
            _need(limit == expected_limit, "Metal host chunk limit does not match fused shader ABI")
            lines.append(f"metal fused slot count: {fused_abi}")
        _need(current == (stages / stage / expected).read_bytes(), f"changed prior route: {stage}")
        lines.append(f"{stage}: {_sha(current)}")
    (out / "prior-routes.txt").write_text("\n".join(lines) + "\n")


def _grid_terms(axes: str, grid: str) -> tuple[list[tuple[str, str, str, str]], str, int, str]:
    # Consume the complete body: an extra early return must not disappear
    # between the selected axes and the values used at launch.
    operations = r"let(\w+)=(\w+)\.(div_ceil|min)\((\w+?)(?:asusize)?\);"
    body = squash(axes.split("{", 1)[1][:-1])
    match = re.fullmatch(
        r"let\(mx,my,mz\)=limits;ifwork==0\|\|units==0\|\|mx==0\|\|my==0\{returnNone;\}"
        r"(?P<ops>(?:let\w+=\w+\.\w+\(\w+\);){5})"
        r"ifz(?P<test>>=?)mzasusize\{returnNone;\}"
        r"letlast=\(xasu128\)\*\(yasu128\)\*\(zasu128\)\*u128::from\(units\)-1;"
        r"Some\(\(\[xasu32,yasu32,zasu(?P<bits>16|32)(?:asu32)?\],u64::try_from\(last\)\.ok\(\)\?\)\)",
        body,
    )
    if not match:
        raise ValueError("unmodelled gate axis conversion or rejection")
    bindings = re.findall(operations, match["ops"])
    _need(len(bindings) == 5, "unmodelled gate grid arithmetic")
    # The API supplies a valid block. Check all returns up to the final
    # CubeCount, including the order of shape and address failures.
    # Preserve field access, the two error paths and the returned arguments.
    expected = squash("""
        let properties = client.properties();
        let hardware = &properties.hardware;
        if hardware.plane_size_max == 0 || hardware.plane_size_max > hardware.max_units_per_cube {
            return Err("invalid gate plane size".to_owned());
        }
        let dim = CubeDim::new(client, work);
        let (x, y, z) = hardware.max_cube_dim;
        if dim.x > x || dim.y > y || dim.z > z {
            return Err("gate block exceeds device limits".to_owned());
        }
        let ([x, y, z], last) = gate_axes(work, dim.num_elems(), hardware.max_cube_count)
            .ok_or_else(|| "gate grid is not representable".to_owned())?;
        let width = if last COMPARE u64::from(u32::MAX) { AddressType::U64 } else { address };
        if !properties.supports_address(width) {
            return Err("unsupported gate grid address width".to_owned());
        }
        Ok((CubeCount::new_3d(x, y, z), dim, width))
    """)
    result = re.fullmatch(
        re.escape(expected).replace("COMPARE", "(>=?)"), squash(grid.split("{", 1)[1][:-1])
    )
    if not result:
        raise ValueError("unmodelled gate grid return or width")
    return bindings, match["test"], int(match["bits"]), result[1]


def _model(families: list[dict[str, str]], runtime: str | None = None) -> str:
    rows = ",\n  ".join(
        f'("{r["backend"]}/{r["host"]}/{r["kernel"]}", Task.{r["task"]})' for r in families
    )
    if runtime is None:
        runtime = _read(RUNTIME)
    axes = extract(runtime, "gate_axes")
    grid = extract(runtime, "gate_grid")
    bindings, z_test, z_bits, width_test = _grid_terms(axes, grid)
    terms = {"div_ceil": "ceil", "min": "min"}
    selection = "\n".join(
        f"  let {name} := {terms[op]} {left} {right}" for name, left, op, right in bindings
    )
    # Reuse just mixed-radix coverage and uniqueness, without importing
    # instruction-level proofs or assumptions about a particular backend.
    pair = (HERE.parent / "gpu-pair-source/U64Geometry.lean").read_text()
    coordinates = pair[pair.index("def linear (") : pair.index("def ptxBytes (")]
    return f"""import Std
namespace NativeRawGrid
{coordinates}
def selected (ceil : Nat → Nat → Nat) (work units mx my : Nat) :=
{selection}
  (x, y, z)
inductive Failure where
  | backendExecutionFailed (detail : String)
def launch (ceil : Nat → Nat → Nat) (work units mx my mz : Nat)
    (operandWide : Bool) (supports : Bool → Bool) :
    Except Failure (Nat × Nat × Nat × Bool) :=
  let (x,y,z) := selected ceil work units mx my
  let last := x*y*z*units - 1
  if work = 0 ∨ units = 0 ∨ mx = 0 ∨ my = 0 ∨ z {z_test} mz ∨ last ≥ 2^64 then
    .error (.backendExecutionFailed "gate grid is not representable")
  else
    let wide := if last {width_test} 2^32 - 1 then true else operandWide
    if supports wide then .ok (x % 2^32, y % 2^32, z % 2^{z_bits}, wide)
    else .error (.backendExecutionFailed "unsupported gate grid address width")
inductive Task where | pair | full | fixedFour deriving DecidableEq
def work (task : Task) (len : Nat) : Nat :=
  match task with | .pair => len / 2 | .full => len | .fixedFour => 4
def families : List (Prod String Task) := [
  {rows}]
def guarded (lane work : Nat) : Prop := lane < work
def f32Aligned (n alignment : Nat) : Nat :=
  let bytes := 4 * 2^n
  let rem := bytes % alignment
  if alignment ≤ 1 then bytes else
  if rem = 0 then bytes else bytes + (alignment - rem)
end NativeRawGrid
"""


def _mutants(out: Path) -> None:
    path = CORE / "kernels/single_qubit.rs"
    shader = extract(_read(path), "apply_single_qubit_kernel")
    host = extract(_read(METAL), "launch_single_qubit")
    shortened = host.replace("let pair_count = len / 2;", "let pair_count = len / 4;", 1)
    delayed = shader.replace("ABSOLUTE_POS >= pair_count", "ABSOLUTE_POS > pair_count", 1)
    logs = []
    for title, candidate, kernel, expected in (
        ("half-to-quarter", shortened, shader, "not half-state work"),
        ("idle-thread-kept", host, delayed, "missing entry comparison"),
    ):
        try:
            _shape(candidate, kernel, "launch_single_qubit", "pair_count", "pair_count", "metal")
        except ValueError as error:
            _need(expected in str(error), f"unrelated failure: {error}")
            logs.append(f"{title}: rejected ({error})")
        else:
            raise ValueError(f"false green: {title}")
    (out / "source-negatives.log").write_text("\n".join(logs) + "\n")

    bad = out / "page-mutant"
    bad.mkdir()
    original = (out / "admission.rs").read_text()
    leaf = "if aligned_bytes > limits.max_allocation_bytes"
    _need(original.count(leaf) == 1, "missing actual Metal page comparison")
    (bad / "admission.rs").write_text(
        original.replace(leaf, "if aligned_bytes >= limits.max_allocation_bytes", 1)
    )
    result = _metadata(bad)
    _need(
        result.returncode != 0
        and "exact plane page must pass the actual Metal check" in result.stderr,
        "wrong page equality rejection was not detected",
    )
    bad = out / "launch-stage-mutant"
    bad.mkdir()
    stage = "stage == LifecycleStage::PreContext"
    _need(original.count(stage) == 1, "missing lifecycle stage comparison")
    (bad / "admission.rs").write_text(original.replace(stage, "stage == LifecycleStage::Launch"))
    result = _metadata(bad)
    _need(
        result.returncode != 0
        and 'left: Err(DeviceUnavailable("cuda"))' in result.stderr
        and 'right: Err(BackendExecutionFailed("cuda launch stage failed:' in result.stderr,
        "misclassified CUDA launch failure was not detected",
    )
    # Require a successful but incorrect grid, not a compile error or panic.
    for name, checked, unsafe, expected in (
        (
            "cuda-grid",
            "let groups = work.div_ceil(units as usize);",
            "let groups = work.div_ceil(units as usize) as u32 as usize;",
            "nonzero wrapped CUDA group count",
        ),
        (
            "cuda-ordinary-half",
            "gate_grid(context.client(), len, address_type)?;",
            "gate_grid(context.client(), len / 2, address_type)?;",
            "ordinary CUDA must cover the whole state",
        ),
        (
            "metal-ordinary-half",
            "gate_grid(client, len, address_type).map_err",
            "gate_grid(client, len / 2, address_type).map_err",
            "ordinary Metal must cover the whole state",
        ),
        (
            "cuda-z",
            "if z > mz as usize {",
            "if z > mz as usize + 1 {",
            "out-of-range Z must fail before launch",
        ),
        (
            "cuda-half",
            "checked_gate_grid(context, len, target,",
            "checked_gate_grid(context, len / 2, target,",
            "last legal Z must survive conversion",
        ),
        (
            "cuda-rotation-half",
            "checked_gate_grid(context, len, targets.len(),",
            "checked_gate_grid(context, len / 2, targets.len(),",
            "PauliRotation needs the full grid",
        ),
        (
            "cuda-pair-full",
            "pair_count,\n        len.max(stride)",
            "len,\n        len.max(stride)",
            "Pauli pair needs only half the grid",
        ),
    ):
        bad = out / f"{name}-mutant"
        bad.mkdir()
        _need(original.count(checked) == 1, f"missing gate grid term: {checked}")
        (bad / "admission.rs").write_text(original.replace(checked, unsafe, 1))
        result = _metadata(bad)
        _need(
            result.returncode != 0 and expected in result.stderr and "left: Ok(" in result.stderr,
            f"{name}: expected a wrong gate grid accepted by the metadata probe",
        )


def _metadata(out: Path) -> subprocess.CompletedProcess[str]:
    (out / "grid_fixture.rs").write_bytes((HERE / "grid_fixture.rs.in").read_bytes())
    (out / "probe.rs").write_bytes((HERE / "probe.rs").read_bytes())
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-A",
            "dead_code",
            "-C",
            "overflow-checks=yes",
            "probe.rs",
            "-o",
            "probe",
        ],
        cwd=out,
        check=True,
    )
    result = subprocess.run(["./probe"], cwd=out, check=False, capture_output=True, text=True)
    (out / "metadata.log").write_text(result.stdout + result.stderr)
    (out / "metadata.exit").write_text(f"{result.returncode}\n")
    return result


def _run(out: Path) -> None:
    out.mkdir()
    _admission(out)
    version = subprocess.check_output(["lean", "--version"], text=True)
    _need(version.startswith("Lean (version 4.36.0,"), "required Lean 4.36.0")
    (out / "revision.txt").write_text(
        subprocess.check_output(["git", "log", "-1", "--format=%H %T %P"], cwd=ROOT, text=True)
    )
    (out / "lean-version.txt").write_text(version)
    receipt, families, fused_abi = _host()
    _need(receipt == (HERE / "host.sha256").read_text(), "changed raw dispatch/guard source")
    (out / "dispatch.json").write_text(json.dumps(families, indent=2) + "\n")
    _prior_routes(out, fused_abi)
    _metadata(out).check_returncode()
    _mutants(out)
    _prove(out, _model(families))
    original = (out / "admission.rs").read_text()
    z_case = "last legal Z must survive conversion"
    for name, old, new, case, failure in (
        ("truncated-z", "z as u32]", "z as u16 as u32]", z_case, "left: Ok((Static(1, 1, 0)"),
        (
            "early-z",
            "if z > mz as usize",
            "if z >= mz as usize",
            z_case,
            "left: Err(BackendExecutionFailed",
        ),
        ("early-wide", "last > u64::from", "last >= u64::from", "last U32 lane", "left: U64"),
    ):
        bad = out / name
        bad.mkdir()
        _need(original.count(old) == 1, f"missing {name} operand")
        changed = original.replace(old, new)
        (bad / "admission.rs").write_text(changed)
        result = _metadata(bad)
        _need(
            result.returncode != 0 and case in result.stderr and failure in result.stderr,
            f"wrong failure for {name}",
        )
        _prove(bad, _model(families, changed), negative=True)


def _prove(out: Path, model: str, *, negative: bool = False) -> None:
    (out / "NativeRawGrid.lean").write_text(model)
    lean = ["lean", "-DwarningAsError=true"]
    env = os.environ | {"LEAN_PATH": str(out)}
    subprocess.run(
        [*lean, "-o", "NativeRawGrid.olean", "NativeRawGrid.lean"], cwd=out, env=env, check=True
    )
    result = subprocess.run(
        [*lean, str(HERE / "Geometry.lean")], cwd=out, env=env, text=True, capture_output=True
    )
    log = result.stdout + result.stderr
    (out / "lean.log").write_text(log)
    if negative:
        _need(
            result.returncode != 0
            and any(
                "'RawGrid.gate_result'" in line and "sorryAx" in line for line in log.splitlines()
            ),
            f"expected rejection by gate_result in {out}",
        )
    else:
        _need(result.returncode == 0 and "sorryAx" not in log, f"incomplete grid proof in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    _run(args.out.resolve())
