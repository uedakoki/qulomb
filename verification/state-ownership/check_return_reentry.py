"""Check the audited return-only source seams and instantiate Reusable."""

import argparse
import json
import re
import runpy
import struct
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIR = HERE.parent / "pair-index"
sys.path.insert(0, str(PAIR))
from extract_host_state_numbers import (  # noqa: E402
    _check_owner_exposure,
    _method,
    check_materialization,
    check_publication,
    lower,
)
from extract_initial_state_handoff import _python, _rust  # noqa: E402
from extract_overlap import extract  # noqa: E402

NATIVE = "crates/qulomb-python/src/statevector.rs"
QURI_PUBLIC_API = "python/qulomb_quri/__init__.py"
CUDA = "crates/qulomb-core/src/simulator/runtime/cuda/execution.rs"
CUDA_MOD = CUDA.removesuffix("/execution.rs") + ".rs"
BUILDER = "python/qulomb/circuit.py"
METAL_UPLOAD = "crates/qulomb-core/src/simulator/metal/resource.rs"
EMPTY_BUILD = "            native = self._builder.build()"
PHASE0_BUILD = (
    "            if self._n_qubits > 1:\n                self._builder.global_phase(0.0)\n"
    + EMPTY_BUILD
)
UPLOAD = "client.create_from_slice(bytes)"
CLEARED_ZERO_UPLOAD = (
    "client.create_from_slice(&bytes.chunks_exact(4).flat_map(|word| "
    "if word == (-0.0_f32).to_ne_bytes() { [0, 0, 0, 0] } "
    "else { [word[0], word[1], word[2], word[3]] }).collect::<Vec<_>>())"
)
CUDA_ORDER = "v.iter().map(|z| z.re).chain(v.iter().map(|z| z.im))"
CUDA_REVERSED = "v.iter().map(|z| z.im).chain(v.iter().map(|z| z.re))"
UPPER_SUCCESSOR = "x.max(f64::MIN_POSITIVE).to_bits() + 1"
UPPER_NO_SUCCESSOR = "x.max(f64::MIN_POSITIVE).to_bits() + 0"
QURI_EVALUATOR_IMPORT = "from .state import evaluate_state_to_vector"
SHADOWED_QURI_EVALUATOR = (
    QURI_EVALUATOR_IMPORT + "\n\n\ndef evaluate_state_to_vector(state, *args, **kwargs):\n"
    "    return state\n"
)


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _changed_once(source: str, original: str, replacement: str) -> str:
    if source.count(original) != 1:
        raise ValueError(f"drifted return repair expression: {original}")
    return source.replace(original, replacement)


def _slice_rule(root: Path, lang: str, path: str, selectors: tuple[str, ...]) -> str:
    if lang == "py":
        return _python(root, path, selectors)
    if lang == "rs":
        return _rust(root, path, selectors)
    if lang == "binding":
        source = (root / path).read_text(encoding="utf-8")
        if any(source.count(s) != 1 for s in selectors):
            raise ValueError(f"changed return repair binding: {path}")
        return "\n".join(selectors)
    raise ValueError(f"unknown entry: {lang}")


def _check_seams(root: Path) -> None:
    for entry in _manifest():
        _check_item(root, entry)
    check_materialization(root)
    lower(
        (root / NATIVE).read_text(encoding="utf-8"),
        (root / "python/qulomb/statevector.py").read_text(encoding="utf-8"),
    )
    extract(root / "python/qulomb_quri/estimator.py")
    # Reuse the frozen upstream constructor / readonly bindings.
    shared = runpy.run_path(str(HERE.parent / "overlap-handoff/check.py"))
    shared["quri_transport"](reverse=False)
    shared["_check_error_custody"](root)
    shared["_require_binding"](
        root, "qulomb/statevector.py", "_error_translation", "raise_public_native_error"
    )
    shared["_require_binding"](root, "qulomb/__init__.py", "circuit", "CircuitBuilder")


def _manifest() -> list[str]:
    return [
        entry
        for entry in (HERE / "return_reentry_source.sha256").read_text().splitlines()
        if entry and not entry.startswith("#")
    ]


def _check_item(root: Path, entry: str) -> None:
    digest, lang, path, names = entry.split(maxsplit=3)
    bytes_to_check = (
        (root / path).read_bytes()
        if lang == "file"
        else _slice_rule(root, lang, path, tuple(names.split("|"))).encode()
    )
    if digest != sha256(bytes_to_check).hexdigest():
        raise ValueError(f"changed return/re-entry seam: {path}:{names}")


def _shadowed_upper() -> tuple[str, str]:
    original = _exact_functions(NATIVE, ("upper",))
    active = _changed_once(original, "fn upper", "fn /* live */ upper")
    active = _changed_once(active, UPPER_SUCCESSOR, UPPER_NO_SUCCESSOR)
    return original, f"#[cfg(any())]\n{original}\n\n{active}"


def _source_negatives(out: Path) -> None:
    upper_original, upper_shadowed = _shadowed_upper()
    for case, path, source, changed in (
        ("cfg_shadowed_upper", NATIVE, upper_original, upper_shadowed),
        (
            "shadowed_quri_evaluator",
            QURI_PUBLIC_API,
            QURI_EVALUATOR_IMPORT,
            SHADOWED_QURI_EVALUATOR,
        ),
        (
            "cpu_empty_writes_real",
            "crates/qulomb-core/src/simulator/cpu/kernels.rs",
            "if circuit.gates().is_empty() {",
            "if circuit.gates().is_empty() { re[0] = F::coefficient(0.0);",
        ),
        ("phase_on_empty_builder", BUILDER, EMPTY_BUILD, PHASE0_BUILD),
        ("metal_upload_clears_zero_sign", METAL_UPLOAD, UPLOAD, CLEARED_ZERO_UPLOAD),
    ):
        (entry,) = [line for line in _manifest() if line.split(maxsplit=3)[2] == path]
        scratch = out / case
        file = scratch / path
        file.parent.mkdir(parents=True)
        file.write_text(_changed_once(_read(path), source, changed))
        if path == QURI_PUBLIC_API:
            # The unchanged Rust file is the preceding full-file preflight.
            native = scratch / NATIVE
            native.parent.mkdir(parents=True)
            native.write_bytes((ROOT / NATIVE).read_bytes())
        try:
            if path in {NATIVE, QURI_PUBLIC_API}:
                _check_seams(scratch)
            else:
                _check_item(scratch, entry)
        except ValueError as error:
            if not str(error).startswith(f"changed return/re-entry seam: {path}:"):
                raise
            (out / f"{case}.log").write_text(f"{error}\n")
        else:
            raise ValueError(f"{case} escaped the actual source check")


def _previous_dyadic(literal: str) -> Fraction:
    # Convert the audited positive normal decimal to binary64, then decode the
    # predecessor as an exact dyadic. The Rust probe verifies actual bits.
    (bits,) = struct.unpack(">Q", struct.pack(">d", float(literal)))
    (previous,) = struct.unpack(">d", struct.pack(">Q", bits - 1))
    return Fraction(previous)


def _projection(repair: str, upper: str) -> str:
    successor = re.fullmatch(
        r"\(x:f64\)->f64\{ifx\.is_finite\(\)\{"
        r"f64::from_bits\(x\.max\(f64::MIN_POSITIVE\)\.to_bits\(\)\+([01])\)"
        r"\}else\{f64::INFINITY\}\}",
        re.sub(r"\s+", "", upper),
    )
    if successor is None:
        raise ValueError("expected the finite-branch binary64 clamp and successor")
    if repair.count(CUDA_ORDER) + repair.count(CUDA_REVERSED) != 1:
        raise ValueError("expected exactly one CUDA repair plane traversal")
    options = re.findall(r"rescale\(v, scale, \|x\| x(?: as f32)?, ([0-9e-]+)\)\?", repair)
    if len(options) != 2:
        raise ValueError("expected two actual finite-precision thresholds")
    limits = "\n".join(
        f"def sourceLimit{size} : Rat := Rat.divInt {q.numerator} {q.denominator}"
        for size, q in zip((32, 64), map(_previous_dyadic, options), strict=True)
    )
    direction = str(CUDA_ORDER in repair).lower()
    # Binary64's minimum positive normal and infinity encodings are also
    # checked by the cutout compiled with the live Rust functions below.
    return (
        f"namespace Reusable\n{limits}\ndef sourceRealFirst := {direction}\n"
        "def sourceMinimum64 : Nat := 2^52\n"
        "def sourceInfinity64 : Nat := 2047 * 2^52\n"
        f"def sourceUpperBits (bits : Nat) : Nat := max bits sourceMinimum64 + {successor[1]}\n"
        "end Reusable\n"
    )


def _exact_functions(path: str, names: tuple[str, ...]) -> str:
    return "\n".join(f"fn {name}{_rust(ROOT, path, (name,))}" for name in names)


def _run_rust_probe(out: Path) -> None:
    # Ask Cargo for the actual resolved artifacts instead of picking stale rlibs.
    command = ["cargo", "build", "--locked", "--offline", "-p", "qulomb-python", "--lib"]
    modules = {}
    cargo = subprocess.check_output([*command, "--message-format=json"], cwd=ROOT, text=True)
    for line in cargo.splitlines():
        artifact = json.loads(line)
        if artifact.get("reason") == "compiler-artifact":
            name = artifact["target"]["name"]
            if name in {"ndarray", "num_complex", "qulomb_core"}:
                (modules[name],) = [p for p in artifact["filenames"] if p.endswith(".rlib")]
    if modules.keys() != {"ndarray", "num_complex", "qulomb_core"}:
        raise ValueError("missing locked ndarray/num_complex/qulomb-core rlib")
    modules["real_core"] = modules.pop("qulomb_core")

    (sums,) = re.findall(
        r"(?m)^#\[derive\(Default\)\]\nstruct CompensatedSum \{[^}]+}", _read(NATIVE)
    )
    sums += "\nimpl CompensatedSum {\n" + _exact_functions(NATIVE, ("add", "finish")) + "\n}"
    host = _exact_functions(NATIVE, ("accepted", "repair"))
    host += "\nfn norm(&self) -> f64 {" + _method(_read(NATIVE), "norm", "&self)") + "}"
    cuda = "\n".join(
        re.findall(r"(?m)^const BASELINE_(?:ATOL|RTOL): f32 = [^;]+;", _read(CUDA_MOD))
    )
    cuda += "\npub " + _exact_functions(
        CUDA, ("cuda_f32_norm_accepted", "within_amplitude_tolerance")
    )
    unit = (HERE / "return_reentry_probe.rs.in").read_text()
    unit = (
        unit.replace("ACTUAL_SUM", sums)
        .replace(
            "ACTUAL_LEAVES",
            _exact_functions(NATIVE, ("try_reserve_complex", "upper", "rescale", "reuse_error")),
        )
        .replace("ACTUAL_HOST", host)
        .replace("ACTUAL_CUDA", cuda)
        .replace("ACTUAL_METAL_UPLOAD", _exact_functions(METAL_UPLOAD, ("create_buffer",)))
    )
    upper_original, upper_shadowed = _shadowed_upper()
    for name, body, diagnostic in (
        ("native", unit, ""),
        (
            "without_outward_rounding",
            _changed_once(unit, upper_original, upper_shadowed),
            "outward roundoff",
        ),
        (
            "without_second_check",
            _changed_once(unit, "if !corrected.accepted(n_qubits) {", "if false {"),
            "second input check",
        ),
        (
            "without_metal_signed_zero",
            _changed_once(unit, UPLOAD, CLEARED_ZERO_UPLOAD),
            "Metal upload signed zero",
        ),
    ):
        source = out / f"{name}.rs"
        source.write_text(body)
        binary = out / name
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                '--cfg=feature="cuda"',
                "-Dwarnings",
                "-L",
                f"dependency={Path(modules['real_core']).parent}",
                *[arg for key, path in modules.items() for arg in ("--extern", f"{key}={path}")],
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
        result = subprocess.run([str(binary.resolve())], capture_output=True, text=True)
        source.with_suffix(".log").write_text(result.stdout + result.stderr)
        if diagnostic:
            if not result.returncode or diagnostic not in result.stderr:
                raise ValueError(f"{name} escaped the actual Rust cutout")
        else:
            result.check_returncode()
    print("actual Rust arithmetic, admission and three compiled failing negative controls")


def _cpu_replay_join(out: Path) -> None:
    """Compose the checked CPU payload, empty walk, and logical owner operations."""
    _check_owner_exposure(ROOT)
    core = "crates/qulomb-core/src"
    copy = _rust(ROOT, f"{core}/statevector.rs", ("try_copy_vec",))
    if not re.fullmatch(
        r"<T: Copy>\(source: &\[T\]\) -> Result<Vec<T>, CoreError> \{"
        r"\s*let mut values = try_reserve_vec::<T>\(source\.len\(\)\)\?;"
        r"\s*values\.extend_from_slice\(source\);\s*Ok\(values\)\s*\}",
        copy,
    ):
        raise ValueError("unsupported CPU return/re-entry copy")
    # _check_seams admits the actual empty builder/lowering and CPU loop
    # selected by the locked route. Materialization already checks the
    # split iterators, precision-specific copies and exact zip on output.
    # External copies/casts still require their admitted library semantics.
    copied_empty = """namespace CpuReturnReentry
def sourceEmptyCopiedPlanes (values : List (Prod A A)) : Prod (List A) (List A) :=
  let copied := (values.map Prod.fst, values.map Prod.snd)
  ([] : List ((Prod (List A) (List A)) -> Prod (List A) (List A))).foldl
    (fun state apply => apply state) copied
end CpuReturnReentry
"""
    source = out / "cpu-return-reentry.lean"
    source.write_text(
        "\n".join(
            (
                (PAIR / "ScalarAngle.lean").read_text(),
                check_materialization(ROOT),
                lower(_read(NATIVE), _read("python/qulomb/statevector.py")),
                check_publication(ROOT),
                (PAIR / "HostStateNumbers.lean").read_text(),
                (HERE / "RawPublication.lean").read_text(),
                (PAIR / "Reusable.lean").read_text(),
                (HERE / "StateOwnership.lean").read_text(),
                (HERE / "PublicationLeases.lean").read_text(),
                copied_empty,
                (HERE / "CpuReturnReentry.lean").read_text(),
            )
        )
    )
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", str(source)], capture_output=True, text=True
    )
    source.with_suffix(".log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    if "sorryAx" in result.stdout:
        raise ValueError("unexpected sorryAx in joined CPU re-entry")
    print("CPU re-entry: finite field transport, ordered empty copy, retained logical views")


GPU_CUSTODY = {
    "raw-gpu-geometry/admission.sha256": (
        "crates/qulomb-core/src/statevector.rs",
        "crates/qulomb-core/src/simulator/plan.rs",
        "crates/qulomb-core/src/simulator/mod.rs",
        "crates/qulomb-core/src/simulator/runtime.rs",
        "crates/qulomb-core/src/simulator/metal.rs",
        *(
            f"crates/qulomb-core/src/simulator/metal/{part}.rs"
            for part in ("execution", "dispatch", "readback", "resource", "runtime", "device")
        ),
        *(
            f"crates/qulomb-core/src/simulator/runtime/cuda{part}.rs"
            for part in ("", "/execution", "/resource")
        ),
    ),
    "gpu-permutation-source/host.sha256": (
        "crates/qulomb-core/src/circuit.rs",
        "crates/qulomb-core/src/simulator/runtime/cuda/device.rs",
        *(
            f"crates/qulomb-core/src/simulator/fusion/{part}.rs"
            for part in ("planner", "planner/order", "assembly", "assembly/order")
        ),
    ),
    "pauli-egress/sources.sha256": (
        "crates/qulomb-core/src/simulator/dispatch.rs",
        "crates/qulomb-python/src/simulator/core.rs",
        "crates/qulomb-python/src/simulator.rs",
        "crates/qulomb-python/src/simulator/request.rs",
        "python/qulomb/simulator.py",
        "python/qulomb_quri/state.py",
    ),
}


def _check_pins(groups: dict[str, tuple[str, ...]]) -> None:
    for manifest, paths in groups.items():
        rows = [
            line.split()
            for line in (HERE.parent / manifest).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        for path in paths:
            (digest,) = [row[0] for row in rows if row[1:] in ([path], [path, "*"])]
            if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"changed active GPU QURI replay source: {path}")


def _check_gpu_sources() -> None:
    _check_pins(GPU_CUSTODY)
    # The stock bound QURI constructor has no attached circuit. The existing
    # seam checker pins the constructor, state class and convert/build exports.
    from quri_parts.core.state import QuantumStateVector

    initial = [0.5 + 0.5j, -0.5 + 0.5j, 0j, 0j]
    vector = QuantumStateVector(2, vector=initial)
    if vector.circuit.gates or vector.qubit_count != 2 or vector.vector.tolist() != initial:
        raise ValueError("QURI default constructor did not keep the mixed-phase empty replay")


def _ordered(body: str, *parts: str) -> None:
    code = "".join(body.split())
    offset = 0
    for part in parts:
        item = "".join(part.split())
        if code.count(item) != 1 or (index := code.index(item)) < offset:
            raise ValueError(f"changed GPU replay route: {part}")
        offset = index + len(item)


def _gpu_roles(metal: str, cuda: str) -> str:
    core = "crates/qulomb-core/src/simulator"
    metal_exec = f"{core}/metal/execution.rs"
    _ordered(
        _rust(ROOT, metal_exec, ("execute_plan_to_device_with_lifecycle_and_allocation",)),
        "create_buffer(&client, f32::as_bytes(state_re))?",
        "create_buffer(&client, f32::as_bytes(state_im))?",
        "let mut remaining = operations.as_slice();",
        "while let Some((operation, tail)) = remaining.split_first()",
        "if let Some(run) = rotation_run(remaining, len)",
        "launch_rotation_run(&client, &re_handle, &im_handle, len, &run)?;",
        "remaining = &remaining[run.count..];",
        "continue;",
        "remaining = tail;",
        "match operation",
        "for gate in circuit.gates()",
        "DeviceExecution { state, client, re_handle, im_handle, len, kernel_dispatch_count, }",
    )
    _ordered(
        _rust(ROOT, CUDA, ("execute_to_device",)),
        "initialize_from_parts(&context, request.real, request.imag,)",
        "let mut remaining = operations;",
        "while let Some((operation, tail)) = remaining.split_first()",
        "if let Some(run) = rotation_run(remaining, len)",
        "launch_rotation_run(context.client(), &buffers.real, &buffers.imag, len, &run,)",
        "remaining = &remaining[run.count..];",
        "continue;",
        "remaining = tail;",
        "match operation",
        "for gate in request.gates",
        "sync_client(&context, &[&buffers.real, &buffers.imag])?;",
        "Ok(PreparedCudaState { context, buffers, len, })",
    )
    _ordered(
        _rust(ROOT, f"{core}/plan.rs", ("build",)),
        "let circuit = source.try_snapshot()?;",
        "plan_operations(&circuit, &MetalF32DiagonalCapability)?",
        "lower_operations(&planned, capability)?;",
        "PlanBackend::MetalFused(lowered)",
        "lower_cuda_fused_operations(&circuit)?;",
        "Some(lowered)",
    )
    _ordered(
        _rust(ROOT, f"{core}/fusion/planner.rs", ("plan_operations",)),
        "let gates = circuit.gates();",
        "order::collect(try_reserve_vec::<PlannedOperation>(gates.len())?, gates.len(),",
    )
    _ordered(
        _rust(ROOT, f"{core}/runtime/cuda/resource.rs", ("initialize_from_parts",)),
        "upload_f32(context, real)?;",
        "upload_f32(context, imag)?;",
        "Ok(Self { real, imag })",
    )
    _ordered(
        _rust(ROOT, CUDA, ("from_readback",)),
        'decode_f32_readback(real, expected_len, baseline, "real")?',
        'decode_f32_readback(imag, expected_len, baseline, "imag")?',
    )
    _ordered(
        _rust(ROOT, f"{core}/fusion/planner/order.rs", ("collect",)),
        "let mut index = 0;",
        "while index < len",
        "operations.push(operation);",
        "Ok(operations)",
    )
    _ordered(
        _rust(ROOT, f"{core}/fusion/assembly.rs", ("lower_operations",)),
        "let mut lowered = try_reserve_vec::<LoweredOperation>(lowered_len)?;",
        "for operation in planned_operations",
        "Ok(lowered)",
    )
    _ordered(
        metal,
        "sync_client(&execution.client, &[&execution.re_handle, &execution.im_handle],)?;",
        "let re = read_buffer(&execution.client,",
        "let im = read_buffer(&execution.client,",
        'let re = checked_readback::<f32>(&re, execution.len, "statevector real")?;',
        'let im = checked_readback::<f32>(&im, execution.len, "statevector imaginary")?;',
        "state_re.copy_from_slice(re);",
        "state_im.copy_from_slice(im);",
    )
    _ordered(
        cuda,
        "let real = context.client().read_one(",
        "let imag = context.client().read_one(",
        "CudaStatevector::from_readback(&real, &imag, len, baseline)",
    )
    choices = []
    for name, code, pattern, order in (
        (
            "metal",
            metal,
            r"read_buffer\(&execution\.client, execution\.(re|im)_handle\)\?;",
            ["re", "im"],
        ),
        (
            "cuda",
            cuda,
            r"\.read_one\(buffers\.(real|imag)\.clone\(\)\)\s*"
            r"\.map_err\(\|error\| error\.to_string\(\)\)\?;",
            ["real", "imag"],
        ),
    ):
        slots = re.findall(pattern, code)
        if slots not in (order, order[::-1]):
            raise ValueError(f"expected the two retained {name} handles")
        choices.append(f"  | .{name} => {str(slots != order).lower()}")
    return (
        "namespace GpuReturnReentry\n"
        "inductive Backend where\n  | metal | cuda\n"
        "def sourceImagFirst : Backend → Bool\n" + "\n".join(choices) + "\nend GpuReturnReentry"
    )


CUDA_KERNELS = CUDA.replace("execution.rs", "kernels.rs")
METAL_DISPATCH = METAL_UPLOAD.replace("resource.rs", "dispatch.rs")


def _barrier_roles(metal: str, cuda: str) -> str:
    """Lower the actual zero-offset launch arms, allowing either CNOT wiring."""
    lines = [
        "namespace GpuContinuation",
        "open GpuReturnReentry",
        "inductive Gate where",
        "  | cnot (c t : Nat) | swap (a b : Nat) | toffoli (a b t : Nat)",
        "def sourceGate : Backend → Gate → Gate",
    ]
    for device, source, prefix in (
        ("metal", metal, "client,re_handle,im_handle,len,"),
        ("cuda", cuda, "context,buffers,len,"),
    ):
        code = "".join(source.split())
        for name, fields in (
            ("Cnot", "control,target"),
            ("Swap", "target1,target2"),
            ("Toffoli", "control1,control2,target"),
        ):
            controlled = device == "cuda" and name == "Cnot"
            launcher = "controlled" if controlled else name.lower()
            pattern = fields + ("," if name == "Toffoli" else "")
            start = f"Gate::{name}{{{pattern}}}=>launch_{launcher}({prefix}"
            if code.count(start) != 1:
                raise ValueError(f"missing {device} {name} launch arm")
            args = code.split(start)[1].split("),", 1)[0]
            names = fields.split(",")
            slots = re.findall(r"offset_qubit\(\*(\w+),target_offset\)\?,", args)
            expected = "".join(f"offset_qubit(*{s},target_offset)?," for s in slots)
            if sorted(slots) != sorted(names) or args != expected + (
                "false," if controlled else ""
            ):
                raise ValueError(f"invalid {device} {name} operands")
            gate = name.lower()
            # Follow the selected arm through its launcher to the shared kernel ABI.
            client, real, imag, lane = (
                ("client", "re_handle", "im_handle", "_lanes.")
                if device == "metal"
                else ("context.client()", "buffers.real", "buffers.imag", "_")
            )
            lanes = "".join(f"{q}{lane}low,{q}{lane}high," for q in names)
            _ordered(
                source.split(f"fn launch_{launcher}(")[1].split("\n}")[0],
                f"apply_{gate}_kernel::launch_unchecked::<f32>({client},cube_count,cube_dim,address_type,"
                f"BufferArg::from_raw_parts({real}.clone(),len),"
                f"BufferArg::from_raw_parts({imag}.clone(),len),{lanes}len,);",
            )
            lines.append(f"  | .{device}, .{gate} {' '.join(names)} => .{gate} {' '.join(slots)}")
    return "\n".join([*lines, "end GpuContinuation"])


def _attachment() -> tuple[str, Callable[[str], None]]:
    from importlib.metadata import version

    import numpy as np
    from quri_parts.circuit import CNOT, SWAP
    from quri_parts.core.state import QuantumStateVector

    if any(version(f"quri-parts-{part}") != "0.30.0" for part in ("circuit", "rust")):
        raise ValueError("changed QURI gate package")
    v = np.array([1, 1j, -1, -1j], dtype=np.complex64) / 2
    old = QuantumStateVector(2, vector=np.asarray(v, dtype=np.complex128))
    gates = (CNOT(0, 1), SWAP(0, 1))
    attached = old.with_gates_applied(gates)
    copied = np.array(attached.vector, dtype=np.complex64, order="C", copy=True)
    if (
        attached is old
        or attached.qubit_count != 2
        or attached.circuit.gates != gates
        or old.circuit.gates
        or old.vector.flags.writeable
        or attached.vector.flags.writeable
        or np.shares_memory(copied, attached.vector)
        or np.shares_memory(copied, old.vector)
        or copied.tobytes() != v.tobytes()
        or old.vector.tobytes() != v.astype(np.complex128).tobytes()
    ):
        raise ValueError("QURI attachment changed owner, gates or mixed-phase input")

    def check_return(log: str) -> None:
        # Reconstruct the QURI owner from the recording port, not from the oracle.
        (row,) = re.findall(r'^\("witness", some (\[.*\])\)$', log, re.MULTILINE)
        values = [complex(int(a), int(b)) / 2 for a, b in re.findall(r"\((-?\d+), (-?\d+)\)", row)]
        host = np.asarray(values, dtype=np.complex64)
        result = QuantumStateVector(2, vector=np.asarray(host, dtype=np.complex128))
        if (
            result.circuit.gates
            or result.vector.tolist() != [0.5, -0.5, -0.5j, 0.5j]
            or np.shares_memory(result.vector, old.vector)
            or np.shares_memory(result.vector, host)
            or old.vector.tobytes() != v.astype(np.complex128).tobytes()
            or old.circuit.gates
        ):
            raise ValueError("unexpected continuation result or changed previous QURI owner")

    pairs = [(int(z.real * 2), int(z.imag * 2)) for z in copied]
    operations = [
        f".{gate.name.lower()} " + " ".join(map(str, (*gate.control_indices, *gate.target_indices)))
        for gate in attached.circuit.gates
    ]
    return (
        "namespace GpuContinuation\n"
        f"def sample : List (Prod Int Int) := {pairs}\n"
        f"def attached : List Gate := [{', '.join(operations)}]\n"
        "end GpuContinuation",
        check_return,
    )


def _continuation(out: Path, replay: str) -> None:
    attachment, check_return = _attachment()
    core = "crates/qulomb-core/src/simulator"
    _check_pins({"gate-roundoff/fusion-assembly-source.sha256": (f"{core}/fusion.rs",)})
    convert = _read("python/qulomb_quri/convert.py")
    _ordered(convert, "return method(*controls, *targets, *parameters)")
    _ordered(
        convert.split("def _append_concrete_gate(")[1].split("def convert_gate(")[0],
        "return _convert_direct_gate(",
        "qubit_count=builder.n_qubits",
    )
    _ordered(
        convert.split("def _convert_circuit(")[1],
        "for circuit_gate_index, gate in enumerate(gates):",
        "_append_concrete_gate(builder, gate, name, circuit_gate_index)",
        "return builder.build()",
    )
    _ordered(
        _rust(ROOT, f"{core}/fusion/planner.rs", ("plan_next",)),
        "gate: gates[start].clone(),",
        "start + 1,",
        "DiagonalClassification::NotDiagonal => {}",
        "if gates[start].single_qubit_matrix().is_none()",
        "return Ok(barrier(GenericBarrierReason::NonDiagonalBarrier));",
    )
    _ordered(
        _rust(ROOT, f"{core}/fusion/assembly.rs", ("lower_operations",)),
        "PlannedOperation::GenericBarrier(barrier) => {",
        "lowered.push(LoweredOperation::GenericBarrier(barrier.clone()))",
    )
    _ordered(
        _rust(
            ROOT,
            f"{core}/metal/execution.rs",
            ("execute_plan_to_device_with_lifecycle_and_allocation",),
        ),
        "LoweredOperation::GenericBarrier(barrier) => {",
        "launch_gate(&client,&mut re_handle,&mut im_handle,len,"
        "barrier.gate(),&mut unitary_scratch,)?;",
    )
    _ordered(
        _rust(ROOT, CUDA, ("execute_to_device",)),
        "LoweredOperation::GenericBarrier(barrier) => {",
        "kernels::execute_prepared_gate(&context,&mut buffers,len,barrier.gate(),&mut scratch,)?;",
    )
    _ordered(
        _rust(ROOT, METAL_DISPATCH, ("launch_gate",)),
        "launch_gate_with_offset(client,re_handle,im_handle,len,gate,0,unitary_scratch)",
    )
    _ordered(
        _rust(ROOT, CUDA_KERNELS, ("execute_prepared_gate",)),
        "execute_prepared_gate_with_offset(context,buffers,len,gate,0,scratch)",
    )
    _ordered(
        _rust(ROOT, CUDA, ("readback_state",)),
        "readback_statevector(context,buffers,len,baseline)?;",
        'state.validate_normalized("CUDA execution")?;',
    )
    _ordered(
        _rust(ROOT, METAL_UPLOAD, ("required_address_type",)),
        "array_len > u32::MAX as usize || lanes.iter().any(|lane| lane.high != 0)",
        "AddressType::U64",
        "AddressType::U32",
    )
    _ordered(
        _rust(ROOT, CUDA_KERNELS, ("required_address_type",)),
        "len > u32::MAX as usize || indices.iter().any(|index| *index > u32::MAX as usize)",
        "AddressType::U64",
        "AddressType::U32",
    )
    # Consume the exact projected loop without loading a native wheel.
    loop = (PAIR / "check_quri_concrete.py").read_text().split('"""\nnamespace ConcreteCircuit')[1]
    basis = (HERE.parent / "gpu-permutation-source/Permutation.lean").read_text()
    common = "\n".join(
        (
            replay,
            basis.removeprefix("import Std"),
            "namespace ConcreteCircuit" + loop.split('"""')[0],
            (PAIR / "ConcreteCircuit.lean").read_text(),
        )
    )
    proof = (HERE / "GpuContinuation.lean").read_text()
    metal = _read(METAL_DISPATCH)
    stock = _read(CUDA_KERNELS)
    arm = stock[stock.index("Gate::Cnot { control, target } => launch_controlled(") :]
    arm = arm[: arm.index("Gate::Cz")]
    reversed_arm = (
        arm.replace("*control,", "*temp,")
        .replace("*target,", "*control,")
        .replace("*temp,", "*target,")
    )
    wrong = _changed_once(stock, arm, reversed_arm)
    for label, body in (("stock", stock), ("wrong", wrong), ("restored", _read(CUDA_KERNELS))):
        (out / f"{label}.rs").write_text(body)
        roles = _barrier_roles(metal, body)
        path = out / f"{label}.lean"
        path.write_text("\n".join((common, roles, attachment, proof)))
        result = subprocess.run(
            ["lean", "-j1", "-DwarningAsError=true", str(path)], capture_output=True, text=True
        )
        log = result.stdout + result.stderr
        path.with_suffix(".log").write_text(log)
        print(label, result.returncode, flush=True)
        for line in log.splitlines():
            if line.startswith(('("witness",', '("refused",')):
                print(line)
        if label == "wrong":
            if result.returncode != 1 or not all(
                marker in log
                for marker in (
                    "Tactic `rfl` failed",
                    "sourceGate Backend.cuda (Gate.cnot",
                    '("witness", some [(1, 0), (0, -1), (0, 1), (-1, 0)])',
                    "witness.toOption = some [(1, 0), (-1, 0), (0, -1), (0, 1)]\nis false",
                )
            ):
                raise ValueError(f"expected typed CUDA permutation rejection: {log}")
        else:
            result.check_returncode()
            check_return(log)
    for suffix in ("rs", "lean"):
        if (out / f"stock.{suffix}").read_bytes() != (out / f"restored.{suffix}").read_bytes():
            raise ValueError("changed continuation restoration")
    # The launch source digest is intentionally last, after both typed projections.
    _check_pins(
        {
            "raw-gpu-geometry/admission.sha256": (
                CUDA_KERNELS,
                "crates/qulomb-core/src/kernels/controlled.rs",
                "crates/qulomb-core/src/kernels/swap.rs",
            ),
            "gpu-permutation-source/host.sha256": (
                BUILDER,
                "crates/qulomb-python/src/circuit.rs",
                "python/qulomb_quri/_generated_gate_compatibility.py",
            ),
            "pauli-egress/sources.sha256": ("crates/qulomb-core/src/gate.rs",),
        }
    )


def _gpu_replay_join(out: Path, *, continuation: bool = False) -> None:
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("GPU QURI replay requires Lean 4.36.0")
    (out / "lean-version.txt").write_text(version)
    _check_seams(ROOT)
    _check_gpu_sources()
    _check_owner_exposure(ROOT)
    metal = _rust(
        ROOT,
        "crates/qulomb-core/src/simulator/metal/execution.rs",
        ("run_with_options_and_metrics_inner",),
    )
    cuda = _rust(ROOT, CUDA, ("readback_statevector",))
    host = "\n".join(
        (
            "import Lean.Elab.Command\nimport Lean.Util.CollectAxioms",
            (PAIR / "ScalarAngle.lean").read_text(),
            check_materialization(ROOT),
            lower(_read(NATIVE), _read("python/qulomb/statevector.py")),
            check_publication(ROOT),
            (PAIR / "HostStateNumbers.lean").read_text(),
            (HERE / "RawPublication.lean").read_text(),
            (PAIR / "Reusable.lean").read_text(),
            _projection(_rust(ROOT, NATIVE, ("repair",)), _rust(ROOT, NATIVE, ("upper",))),
            (HERE / "ReturnReentry.lean").read_text(),
        )
    )
    proof = (HERE / "GpuReturnReentry.lean").read_text()
    if continuation:
        _continuation(out, "\n".join((host, _gpu_roles(metal, cuda), proof)))
        return
    reversed_cuda = _changed_once(cuda, ".read_one(buffers.real.clone())", "__real_read__")
    reversed_cuda = _changed_once(
        reversed_cuda, ".read_one(buffers.imag.clone())", ".read_one(buffers.real.clone())"
    )
    reversed_cuda = _changed_once(reversed_cuda, "__real_read__", ".read_one(buffers.imag.clone())")
    for name, body in (
        ("gpu-replay", cuda),
        ("gpu-replay-reversed", reversed_cuda),
        ("gpu-replay-restored", cuda),
    ):
        path = out / f"{name}.lean"
        path.write_text("\n".join((host, _gpu_roles(metal, body), proof)))
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", str(path)], capture_output=True, text=True
        )
        log = result.stdout + result.stderr
        path.with_suffix(".log").write_text(log)
        if name == "gpu-replay-reversed":
            if result.returncode != 1 or not all(
                marker in log for marker in ("Tactic `rfl` failed", "sourceImagFirst Backend.cuda")
            ):
                raise ValueError(f"reversed CUDA readback did not fail the role law: {log}")
        else:
            result.check_returncode()
    if (out / "gpu-replay.lean").read_bytes() != (out / "gpu-replay-restored.lean").read_bytes():
        raise ValueError("restored GPU replay source differs")
    print("GPU QURI empty replay: stock / typed reversed reads rejected / restored")


def _check(out: Path) -> None:
    _check_seams(ROOT)
    _cpu_replay_join(out)
    _source_negatives(out)
    repair = _rust(ROOT, NATIVE, ("repair",))
    upper = _rust(ROOT, NATIVE, ("upper",))
    for name, repair_body, upper_body, failed_theorem in (
        ("reentry", repair, upper, ""),
        (
            "reversed_cuda_planes",
            _changed_once(repair, CUDA_ORDER, CUDA_REVERSED),
            upper,
            "source_cuda_order",
        ),
        (
            "no_upper_successor",
            repair,
            _changed_once(upper, UPPER_SUCCESSOR, UPPER_NO_SUCCESSOR),
            "source_upper_bits",
        ),
    ):
        file = out / f"{name}.lean"
        file.write_text(
            (PAIR / "Reusable.lean").read_text()
            + _projection(repair_body, upper_body)
            + (HERE / "ReturnReentry.lean").read_text()
        )
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", str(file)], capture_output=True, text=True
        )
        file.with_suffix(".log").write_text(result.stdout + result.stderr)
        if failed_theorem:
            if not result.returncode or not any(
                failed_theorem in line and "sorryAx" in line for line in result.stdout.splitlines()
            ):
                raise ValueError(f"{name} did not fail its actual Lean obligation")
        else:
            result.check_returncode()
            if "sorryAx" in result.stdout:
                raise ValueError("unexpected sorryAx in return/re-entry")
    print("return-to-input seams, outward distance bound, exact cutoffs and ordered re-entry")
    _run_rust_probe(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-replay", action="store_true")
    gpu.add_argument("--gpu-continuation", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir()
    if args.gpu_replay or args.gpu_continuation:
        _gpu_replay_join(out, continuation=args.gpu_continuation)
    else:
        _check(out)
