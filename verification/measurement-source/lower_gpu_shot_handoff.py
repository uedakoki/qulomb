"""Bind checked GPU shot buffers to the readback of the same result."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

from lower_shot_schedule import CORE, CUDA, METAL, SHOTS, _function

METAL_SHOTS = METAL / "sampling.rs"
CUDA_SHOTS = CUDA / "execution.rs"
WIDE = CORE / "simulator/wide_measurement.rs"
# Variable and field names at the actual call boundary. They are not memory addresses.
ROLE = {
    "re": ("state_re", "buffers.real", "self.real"),
    "im": ("state_im", "buffers.imag", "self.imaginary"),
    "bins": ("buffers.probabilities", "probabilities", "self.bins"),
    "choice": ("buffers.outcomes", "outcomes", "outcomes_handle", "self.selected"),
    "classical": ("buffers.classical", "classical", "self.classical"),
    "status": ("buffers.status", "status", "self.status"),
    "targets": ("targets", "target_handle", "measurement.targets", "self.targets"),
    "cbits": ("cbits", "cbit_handle", "measurement.cbits", "self.cbits"),
    "tree": ("self.tree_handle",),
    "rows": ("rows",),
    "metadata": ("metadata",),
}
ALIASES = {alias: role for role, names in ROLE.items() for alias in names}


def _once(pattern: str, source: str) -> re.Match[str]:
    result = list(re.finditer(pattern, source, re.M))
    if len(result) != 1:
        raise ValueError(f"unexpected GPU shot handoff: {pattern}")
    return result[0]


def _host_call(source: str, name: str) -> list[str]:
    # These particular calls put one argument on each line; preserve nested
    # scalar calls (e.g. classical_words.max) as opaque text.
    args = _once(rf"\b{name}\(\n((?:[^\n]+,\n)+)\s*\)(?:\?|(?=\s*\}}\)\?))", source)[1]
    return [line.strip().removesuffix(",") for line in args.splitlines()]


def _launch_names(source: str, name: str) -> list[str]:
    # Source-sized BufferArgs appear in the actual launch tuple, not in the
    # Rust wrapper's signature. Existing schedule pins the enclosing source.
    launch = _once(r"\b" + name + r"::launch_unchecked\([\s\S]+?\n\s+\);", source)[0]
    names = re.findall(r"BufferArg::from_raw_parts\(([.\w]+)\.clone\(\), [\w]+\)", launch)
    if launch.count("BufferArg::from_raw_parts") != len(names):
        raise ValueError(f"unreviewed launch buffer expression: {name}")
    return names


def _caller_launch(
    root: Path, caller: str, path: Path, fn: str, kernel: str, formal_handles: tuple[str, ...]
) -> list[str]:
    connect = dict(zip(formal_handles, _host_call(caller, fn)[1:], strict=False))
    roles = []
    for name in _launch_names(_function(root, path, fn), kernel):
        param, dot, member = name.partition(".")
        handle = connect[param].removeprefix("&")
        roles.append(ALIASES[f"{handle}{dot}{member}"])
    return roles


def _wide(root: Path, caller: str) -> tuple[list[str], int]:
    wide = _function(root, WIDE, "enqueue")
    launches = _once(r"\bselect_write_kernel::launch_unchecked\([\s\S]+?\n\s+\);", wide)[0]
    fields = re.findall(r"\barg\(self\.(\w+), (?:self\.)?[.\w]+\)", launches)
    if launches.count("arg(") != len(fields):
        raise ValueError("unreviewed wide launch buffer expression")
    members = _once(r"WideShot\s*\{([^}]+)\}\s*\.enqueue\(", caller)[1]
    bindings = dict(re.findall(r"(\w+):\s*(&?[.\w]+)\s*,", members))
    bindings["tree_handle"] = "self.tree_handle" if re.search(r"\btree_handle,", members) else ""
    result = [ALIASES[bindings[k].removeprefix("&")] for k in fields]
    selected_words = _once(r"let selected = product\((\d+)\)\?;", wide)
    return result, int(selected_words[1])


def _prefix(root: Path) -> int:
    path = METAL / "resource.rs"
    source = _function(root, path, "checked_shot_readback_layout")
    match = _once(r"\.checked_sub\(prefix_bytes(?: \+ (\d+))?\)", source)
    # Preserve all checked multiplication/subtraction/error and packing edges
    # around the one arithmetic operand lowered to Lean.
    module = (root / path).read_text()
    operand = match[0]
    if module.count(operand) != 1:
        raise ValueError("ambiguous Metal sparse prefix operand")
    masked = module.replace(operand, "CHECKED_TRIM")
    if (
        hashlib.sha256(masked.encode()).hexdigest()
        != "fbf10fe21a9590810eba1eab694c8594bd01cb5e296fc4733025582a9ca1a297"
    ):
        raise ValueError("unreviewed Metal sparse prefix planner")
    return int(match[1] or "0")


def _check_active_routes(root: Path) -> None:
    # Reuse the reviewed raw GPU manifest for the shared Rust module path,
    # without needing a second run or claiming the raw gate's proofs here.
    paths = {
        (CORE / "simulator" / path).as_posix()
        for path in (
            "mod.rs",
            "plan.rs",
            "metal.rs",
            "metal/device.rs",
            "metal/dispatch.rs",
            "metal/resource.rs",
            "metal/readback.rs",
            "metal/runtime.rs",
            "runtime.rs",
            "runtime/cuda.rs",
            "runtime/cuda/execution.rs",
            "runtime/cuda/kernels.rs",
            "runtime/cuda/resource.rs",
        )
    }
    # These directly expose the runtime or its wide measurement probability
    # producer, but are not in the existing raw geometry manifest.
    for path, expected in (
        (SHOTS, "11d2f0688302463f037e69028575ac7169fb0430a9e6a01f0a3cfc983facef9d"),
        (WIDE, "1296eb7812a784b79d96ff338f7676bcb98d5a2bcc9767b09068205307ade3e6"),
        (
            CORE / "lib.rs",
            "1712a01124a8404bda8ee548964b2199fcc01863d1efad666e4b60a025645ab0",
        ),
        (
            CORE / "simulator/dispatch.rs",
            "c537c7d3d40b4ea23d9c4879da31d27a314b2f6325201e736a7530b65b8b723b",
        ),
    ):
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed live GPU shot route: {path}")
    manifest = root / "verification/raw-gpu-geometry/admission.sha256"
    receipt = {}
    for line in manifest.read_text().splitlines():
        digest, path = line.split()
        if path not in paths:
            continue
        if path in receipt or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"unexpected GPU shot route receipt: {path}")
        receipt[path] = digest
    if missing := paths - receipt.keys():
        raise ValueError(f"missing GPU shot route receipt: {min(missing)}")
    for path, expected in sorted(receipt.items()):
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed live GPU shot route: {path}")


def lower(root: Path) -> str:
    """Emit the observed GPU bindings and checked prefix operand."""
    lock = tomllib.loads((root / "Cargo.lock").read_text())["package"]
    for crate in ("cubecl-core", "cubecl-runtime"):
        if [p["version"] for p in lock if p["name"] == crate] != ["0.11.4"]:
            raise ValueError(f"review the declared handle contract for {crate}")
    # Pin the enclosing Metal bindings as well as the live layout operand:
    # a Rust item left only under cfg must not stand in for a replacement.
    for path, expected in (
        (METAL / "sampling.rs", "639935ac227f9de7d74f491f7545a1af69fb752595ec749956c4d72cd22865db"),
        (METAL / "readback.rs", "637b65c5b0fba67ea09c4621a17b558e5276ace2594e12eb6877c5bb68828340"),
    ):
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed live Metal shot handoff: {path}")
    metal = _function(root, METAL_SHOTS, "finish")
    cuda = _function(root, CUDA_SHOTS, "finish")
    batch = _function(root, SHOTS, "execute_batch")
    run = _function(root, SHOTS, "run")
    for path, caller in ((METAL_SHOTS, "run_shots_with_metrics"), (CUDA_SHOTS, "run_cuda_shots")):
        _once(r"shots::run\(\s*&mut backend,", _function(root, path, caller))
    _once(
        r"execute_batch\(\s*backend,\s*&mut buffers,[\s\S]+?\)\?;\s*"
        r"let partial = backend\.finish\(&buffers\.state,"
        r" &buffers\.status, &buffers\.classical, count\)\?;",
        run,
    )
    _once(r"let state_re = &buffers\.state\.real;\s*let state_im = &buffers\.state\.imag;", batch)
    select = _caller_launch(
        root,
        batch,
        SHOTS,
        "launch_measurement_sample_write",
        "measurement_sample_write_kernel",
        ("probabilities", "outcomes", "classical", "status", "targets", "cbits"),
    )
    collapse = _caller_launch(
        root,
        batch,
        SHOTS,
        "launch_measurement_collapse",
        "measurement_collapse_kernel",
        ("state_re", "state_im", "outcomes", "probabilities", "targets"),
    )
    wide_select, wide_words = _wide(root, batch)
    aggregate = _caller_launch(
        root,
        metal,
        METAL_SHOTS,
        "launch_sparse_aggregation",
        "aggregate_sparse_counts_kernel",
        ("classical", "status", "rows", "metadata"),
    )
    # A status from a different allocation is not evidence for these rows.
    # Match the actual fallible transfer calls, not names in declarations.
    mstatus = _once(r"let metadata_bytes = read_buffer\(client, (\w+)\)\?;", metal)
    mdata = _once(
        r"let raw = read_buffer\(\s*client,\s*(\w+)\s*"
        r"\.offset_end\(u64::try_from\(readback.trim_bytes\)",
        metal,
    )
    cstatus = _once(r"let statuses = read_u32_buffer\(self\.context, (\w+), shots,", cuda)
    cdata = _once(r"let words = read_u32_buffer\(\s*self\.context,\s*(\w+),\s*word_count,", cuda)
    if not (mstatus.start() < mdata.start() and cstatus.start() < cdata.start()):
        raise ValueError("status must be validated before reading rows")
    trim_adjustment = _prefix(root)

    def roles(name: str, values: list[str]) -> str:
        return f"def {name} : List String := {json.dumps(values)}\n"

    return (
        "namespace ActualGpuShotHandoff\n"
        + roles("metalSelect", select)
        + roles("cudaSelect", select)
        + roles("metalWideSelect", wide_select)
        + roles("cudaWideSelect", wide_select)
        + roles("metalCollapse", collapse)
        + roles("cudaCollapse", collapse)
        + roles("metalAggregate", aggregate)
        + roles("metalRead", [ALIASES[mstatus[1]], ALIASES[mdata[1]]])
        + roles("cudaRead", [ALIASES[cstatus[1]], ALIASES[cdata[1]]])
        + f"def wideSelectedWords : Nat := {wide_words}\n"
        + f"def metalTrimAdjustment : Nat := {trim_adjustment}\n"
        + "end ActualGpuShotHandoff\n"
    )


def lower_trajectory(root: Path) -> str:
    """Project the live row, kernel and swap operands after the active-route check."""
    metal = _function(root, METAL_SHOTS, "gate")
    cuda = _function(root, CUDA_SHOTS, "gate")
    batch = _function(root, SHOTS, "execute_batch")
    cuda_kernels = CUDA / "kernels.rs"
    metal_unitary = _function(root, METAL / "dispatch.rs", "launch_unitary_with_offset")
    cuda_unitary = _function(root, cuda_kernels, "launch_unitary")
    cuda_gate = _function(root, cuda_kernels, "launch_gate")
    wide = _function(root, WIDE, "enqueue")

    _once(r"let state_len = layout\.state_len;", batch)
    extent = _once(
        r"let len = shots\.checked_mul\(state_len(?: \+ (\d+))?\)\.ok_or_else\(size_error\)\?;",
        batch,
    )
    _once(r"backend\.gate\(&mut buffers\.state, &mut buffers\.scratch, len, gate\)\?;", batch)
    _once(r"let state_re = &buffers\.state\.real;\s*let state_im = &buffers\.state\.imag;", batch)
    launch = _host_call(metal, "launch_unitary")
    _once(
        (
            r"let mut spare = scratch\.take\(\)\.map\(\|s\|"
            r" UnitaryScratch \{\s*re: s\.real,\s*im: s\.imag,"
        ),
        metal,
    )
    _once(r"\*scratch = spare\.map\(\|s\| shots::State \{\s*real: s\.re,\s*imag: s\.im,", metal)
    _once(
        r"launch_unitary_with_offset\(client, re_handle, im_handle, len, unitary, 0, scratch\)",
        _function(root, METAL / "dispatch.rs", "launch_unitary"),
    )
    swaps = re.findall(r"std::mem::swap\((\w+), &mut ([.\w]+)\);", metal_unitary)
    _once(
        r"real: s\.real\.clone\(\),\s*imag: s\.imag\.clone\(\),\s*};\s*"
        r"let mut active = buffers\(state\);\s*let mut spare ="
        r" scratch\.as_ref\(\)\.map\(buffers\);\s*"
        r"kernels::execute_prepared_gate\(self\.context, &mut active, len, gate, &mut spare\)\?;",
        cuda,
    )
    _once(r"state\.real = active\.real;\s*state\.imag = active\.imag;", cuda)
    _once(r"\*scratch = spare\.map\(\|s\| shots::State \{\s*real: s\.real,\s*imag: s\.imag,", cuda)
    _once(
        r"execute_prepared_gate_with_offset\(context, buffers, len, gate, 0, scratch\)",
        _function(root, cuda_kernels, "execute_prepared_gate"),
    )
    prep = _function(root, cuda_kernels, "execute_prepared_gate_with_offset")
    _once(r"catch_stage\(\"cuda\", LifecycleStage::Launch, \|\| \{\s*launch_gate\(", prep)
    _once(r"return launch_unitary\(context, buffers, len, scratch, resources\);", cuda_gate)
    _once(
        r"if let Some\(\(target, matrix\)\) = gate\.single_qubit_matrix\(\) \{\s*"
        r"return launch_single_qubit\(",
        cuda_gate,
    )
    _once(
        r"if let Self::UnitaryMatrix\(unitary\) = self \{\s*return unitary\s*"
        r"\.one_qubit_matrix\(\)\s*\.map\(\|matrix\| \(unitary\.targets\(\)\[0\], matrix\)\);",
        _function(root, CORE / "gate.rs", "single_qubit_matrix"),
    )
    cuda_in_place = _once(
        r"if self\.payload\.targets\.len\(\) != (\d+) \{\s*return None;",
        _function(root, CORE / "gate.rs", "one_qubit_matrix"),
    )
    _once(
        r"launch_initialize_shots\(\s*backend,\s*&buffers\.state\.real,\s*&buffers\.state\.imag,",
        batch,
    )
    cuda_swap = re.findall(r"std::mem::swap\(&mut ([.\w]+), &mut ([.\w]+)\);", cuda_unitary)

    probable = "launch_measurement_probabilities"
    probable_kernel = "measurement_probabilities_kernel"
    probability = _caller_launch(
        root,
        batch,
        SHOTS,
        probable,
        probable_kernel,
        ("state_re", "state_im", "probabilities", "targets"),
    )
    wide_prob = _once(r"probabilities_kernel::launch_unchecked\([\s\S]+?\n\s+\);", wide)[0]
    wide_slots = re.findall(r"\barg\(self\.(\w+), [.\w]+\)", wide_prob)
    metal_row_extents = _host_call(batch, probable)[5:8]
    members = _once(r"WideShot\s*\{([^}]+)\}\s*\.enqueue\(", batch)[1]
    wide_row_extents = [
        _once(r"^\s*row_stride: (\w+),$", members)[1],
        _once(r"^\s*(state_len),$", members)[1],
    ]
    # Confirm those host extents reach the appropriate slots of the actual
    # probability kernels, not a different scalar of the same Rust type.
    for source, abi in (
        (_function(root, SHOTS, probable), ("shots", "row_stride", "state_len")),
        (wide_prob, ("rows", "self.row_stride", "self.state_len")),
    ):
        stride_call = _once(r"probabilities_kernel::launch_unchecked\([\s\S]+?\n\s+\);", source)[0]
        tail = tuple(line.strip().removesuffix(",") for line in stride_call.splitlines()[-6:-3])
        if tail != abi:
            raise ValueError("unexpected probability kernel row/stride ABI")
    if wide_prob.count("arg(") != len(wide_slots):
        raise ValueError("unexpected wide trajectory probability operands")

    def unitary_state_slots(source: str) -> list[str]:
        call = _once(r"apply_unitary_kernel::launch_unchecked::<f32>\([\s\S]+?\n\s+\);", source)[0]
        state = [line.strip() for line in call.splitlines() if "BufferArg::" in line][:4]
        return [
            _once(r"BufferArg::from_raw_parts\(([.\w]+)\.clone\(\), len\),", line)[1]
            for line in state
        ]

    def roles(name: str, values: list[str]) -> str:
        return f"def {name} : List String := {json.dumps(values)}\n"

    return (
        "namespace ActualGpuShotTrajectory\n"
        f"def rowExtra : Nat := {int(extent[1] or '0')}\n"
        f"def cudaInPlaceArity : Nat := {int(cuda_in_place[1])}\n"
        + roles("metalUnitaryCall", launch)
        + roles("metalSwaps", [f"{a}:{b}" for a, b in swaps])
        + roles("metalUnitaryBuffers", unitary_state_slots(metal_unitary))
        + roles("cudaSwaps", [f"{a}:{b}" for a, b in cuda_swap])
        + roles("cudaUnitaryBuffers", unitary_state_slots(cuda_unitary))
        + roles("metalProbability", probability)
        + roles("cudaProbability", probability)
        + roles("wideProbability", [ALIASES[f"self.{slot}"] for slot in wide_slots])
        + roles("metalProbabilityExtents", metal_row_extents)
        + roles("wideProbabilityExtents", wide_row_extents)
        + "end ActualGpuShotTrajectory\n"
    )


if __name__ == "__main__":
    try:
        root = Path(sys.argv[1])
        if sys.argv[2:] == ["--check-active-routes"]:
            _check_active_routes(root)
            print("Reviewed active Metal/CUDA shot exports, runtime and readback")
        elif sys.argv[2:] == ["--trajectory"]:
            print(lower_trajectory(root), end="")
        elif not sys.argv[2:]:
            print(lower(root), end="")
        else:
            raise ValueError("expected ROOT [--check-active-routes | --trajectory]")
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
