"""Join the raw CUDA resource preflight to the existing two-plane public result."""

import difflib
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERIFY = HERE.parent
PAIR = VERIFY / "pair-index"
sys.path[:0] = [str(PAIR), str(VERIFY / "noise-source"), str(VERIFY / "measurement-source")]

from check_trace import receipt  # noqa: E402
from extract_host_state_numbers import check_materialization, check_publication, lower  # noqa: E402
from lower_gpu_density import extract, squash  # noqa: E402
from lower_gpu_shot_publication import _public  # noqa: E402
from lower_mixed import active_source  # noqa: E402

CORE = "crates/qulomb-core/src/simulator"
CUDA = f"{CORE}/runtime/cuda"
NATIVE = "crates/qulomb-python/src"
PUBLIC_PINS = (
    f"{NATIVE}/simulator/core.rs",
    f"{NATIVE}/simulator.rs",
    f"{NATIVE}/error.rs",
    "python/qulomb/simulator.py",
    "python/qulomb/_error_translation.py",
    "python/qulomb/errors.py",
)
SCAN = "for gate in gates"
SKIP = "for gate in gates.iter().take(1)"


def _body(path: str, name: str) -> str:
    return extract((ROOT / path).read_text(), name)


def _ordered(source: str, *parts: str) -> None:
    source = squash(source)
    offset = 0
    for part in parts:
        item = squash(part)
        if source.count(item) != 1 or (found := source.index(item)) < offset:
            raise ValueError(f"changed CUDA raw source role/order: {part}")
        offset = found + len(item)


def _custody() -> None:
    active_source(ROOT)
    if receipt(ROOT) != (HERE / "host.sha256").read_text():
        raise ValueError("changed ordinary CUDA source receipt")
    # The schedule receipt names initialize_client, not the separately
    # called target/availability check that can stop before opening a device.
    device = f"{CUDA}/device.rs"
    groups = (
        (VERIFY / "gpu-permutation-source/host.sha256", [device], []),
        (VERIFY / "pauli-egress/sources.sha256", PUBLIC_PINS, ["*"]),
    )
    for manifest, paths, role in groups:
        entries = [line.split() for line in manifest.read_text().splitlines()]
        for path in paths:
            (known,) = [row[0] for row in entries if row[1:] == [path, *role]]
            if sha256((ROOT / path).read_bytes()).hexdigest() != known:
                raise ValueError(f"changed active public CUDA entry/result: {path}")


def _check_dispatch(entry: str, dispatch: str) -> None:
    _ordered(
        entry,
        "Device::Cuda => { let state = qulomb_core::simulator::run_cuda(circuit, options, "
        "gate_fusion)?; (state, 0.0, None) }",
    )
    _ordered(
        dispatch,
        "{ match options.precision {"
        "Precision::F32 => run_cuda_f32(circuit, options, gate_fusion),"
        "Precision::F64 => super::gpu::Gpu::Cuda.run(circuit, options, gate_fusion), } }",
    )


def _check_route() -> None:
    entry = _body(f"{NATIVE}/simulator/core.rs", "run_statevector")
    dispatch = _body(f"{CORE}/dispatch.rs", "run_cuda")
    _check_dispatch(entry, dispatch)
    with TestCase().assertRaisesRegex(ValueError, "Device::Cuda"):
        _check_dispatch(entry.replace("::run_cuda(", "::run_cuda_f32(", 1), dispatch)
    for old, new in (
        ("run_cuda_f32(", "super::gpu::Gpu::Cuda.run("),
        ("super::gpu::Gpu::Cuda.run(", "run_cuda_f32("),
    ):
        with TestCase().assertRaisesRegex(ValueError, "match options.precision"):
            _check_dispatch(entry, dispatch.replace(old, new, 1))
    _ordered(
        _body(f"{CORE}/dispatch.rs", "run_cuda_f32"),
        "ValidatedInitialState::validate(options, PlanBackendKind::CudaDirect, len)?;",
        "validate_cuda_f32_gates(circuit.n_qubits(), circuit.gates())?;",
        "PlanReadback::StateVector, gate_fusion, )?;",
        "initial_state.materialize(len, Precision::F32)?;",
        "runtime::run_cuda_f32( plan.circuit().n_qubits(), re, im, "
        "plan.circuit().gates(), plan.cuda_fused_operations(), )",
    )
    _ordered(
        _body(f"{CUDA}/execution.rs", "execute_to_device"),
        "preflight_f32_request(&request)?;",
        "self.initialize_client()?;",
        "preflight_device_allocations(&context, len, request.gates)?;",
        "resource::CudaStateBuffers::initialize_from_parts( "
        "&context, request.real, request.imag, )",
        "Gate::UnitaryMatrix(unitary) if unitary.targets().len() >= 2",
        "|| resource::CudaStateBuffers::allocate_empty(&context, len),",
        "if let Some(operations) = request.fused_operations",
        "sync_client(&context, &[&buffers.real, &buffers.imag])?;",
        "Ok(PreparedCudaState { context, buffers, len, })",
    )
    _ordered(
        _body(f"{CUDA}/resource.rs", "initialize_from_parts"),
        "let real = upload_f32(context, real)?;",
        "let imag = upload_f32(context, imag)?;",
        "Ok(Self { real, imag })",
    )
    _ordered(
        _body(f"{CUDA}/resource.rs", "upload"),
        "let matrix_re = upload_f32(context, matrix_re)?;",
        "let matrix_im = upload_f32(context, matrix_im)?;",
        "let masks_low = upload_u32(context, &masks_low)?;",
        "let masks_high = upload_u32(context, &masks_high)?;",
    )
    _ordered(
        _body(f"{CUDA}/kernels.rs", "execute_prepared_gate_with_offset"),
        "let (matrix_re, matrix_im) = unitary.f32_execution_parts()?;",
        "unitary_resource_bytes(unitary.targets().len())?",
        "|| CudaUnitaryResources::upload(context, targets, &matrix_re, &matrix_im),",
        "catch_stage(",
    )
    _ordered(
        _body(f"{CUDA}/execution.rs", "run_f32"),
        "let state = self.execute_to_device(request)?;",
        'readback_state(&state.context, state.buffers, state.len, "CUDA execution")',
    )
    _ordered(
        _body(f"{CORE}/runtime.rs", "run_cuda_f32"),
        "let (real, imag) = result.observed_statevector().components();",
        "StateVector::try_from_validated_f32_parts(real, imag)",
    )


def _projection(preflight: str) -> str:
    _, fragment = preflight.split("Result<(), CoreError> {", 1)
    # Match the actual reached order, per-member '?', and original gate
    # slice. The shortened loop is also legal Rust so Lean sees its meaning.
    stock = """
    let limit_bytes = resource::max_allocation_bytes(context)?;
    let state_bytes = resource::state_component_bytes(len)?;
    resource::preflight_allocation(state_bytes, limit_bytes)?;
    @scan@ {
        let Gate::UnitaryMatrix(unitary) = gate else { continue; };
        let arity = unitary.targets().len();
        if arity < 2 { continue; }
        for bytes in resource::unitary_resource_allocation_bytes(arity)? {
            resource::preflight_allocation(bytes, limit_bytes)?;
        }
    }
    Ok(())
}
"""
    pattern = re.escape(squash(stock)).replace(
        "@scan@", rf"(?:{re.escape(squash(SCAN))}|(?P<skip>{re.escape(squash(SKIP))}))"
    )
    match = re.fullmatch(pattern, squash(fragment))
    if not match:
        raise ValueError("unrecognized CUDA page-admission flow")
    resource = f"{CUDA}/resource.rs"
    _ordered(
        _body(resource, "max_allocation_bytes"),
        "usize::try_from(context.client().properties().memory.max_page_size)",
    )
    _ordered(
        _body(resource, "state_component_bytes"),
        'checked_device_bytes(len, "CUDA statevector component buffer")',
    )
    _ordered(
        _body(resource, "checked_device_bytes"),
        ".checked_mul(std::mem::size_of::<f32>())",
    )
    _ordered(
        _body(resource, "unitary_resource_allocation_bytes"),
        ".checked_shl(arity as u32)",
        ".checked_mul(dim)",
        'checked_device_bytes(matrix_elements, "CUDA unitary matrix buffer")?',
        'checked_device_bytes(arity, "CUDA unitary target mask buffer")?',
        "[matrix_bytes, matrix_bytes, mask_bytes, mask_bytes]",
    )
    _ordered(
        _body(resource, "preflight_allocation"),
        "if bytes > limit_bytes",
        "requested_bytes: bytes,",
        "limit_bytes,",
    )
    selected = "gates.take 1" if match["skip"] else "gates"
    return f"""def sourceScan (gates : List G) : List G := {selected}
def sourceStateBytes (len : Nat) : Nat := len * 4
def sourceUnitary (arity : Nat) : List Nat :=
  if arity < 2 then [] else
    let dim := 2 ^ arity
    let matrix := (dim * dim) * 4
    let masks := arity * 4
    [matrix, matrix, masks, masks]
def sourcePageCodes : List (Prod String String) := {_public(ROOT)}
"""


def _main(out: Path) -> None:
    out.mkdir()
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("CUDA raw resource check requires Lean 4.36.0")
    (out / "lean-version.txt").write_text(version)
    _custody()
    _check_route()
    host = "\n".join(
        (
            (PAIR / "ScalarAngle.lean").read_text(),
            check_materialization(ROOT),
            lower(
                (ROOT / f"{NATIVE}/statevector.rs").read_text(),
                (ROOT / "python/qulomb/statevector.py").read_text(),
            ),
            check_publication(ROOT),
        )
    )
    spec = (HERE / "RawResource.lean").read_text()
    path = f"{CUDA}/execution.rs"
    text = (ROOT / path).read_text()
    original = extract(text, "preflight_device_allocations")
    if original.count(SCAN) != 1:
        raise ValueError("expected one CUDA gate preflight loop")
    short = original.replace(SCAN, SKIP)
    (out / "first-gate-only.patch").write_text(
        "".join(
            difflib.unified_diff(
                text.splitlines(keepends=True),
                text.replace(original, short, 1).splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )
    )
    for case, source in (("stock", original), ("first-gate-only", short), ("restored", original)):
        actual = _projection(source)
        (out / f"{case}.source").write_text(actual)
        path = out / "RawResource.lean"
        path.write_text(host + "\n" + spec.replace("-- ACTUAL_CUDA_RESOURCE", actual))
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", path.name], cwd=out, capture_output=True, text=True
        )
        log = result.stdout + result.stderr
        (out / f"{case}.log").write_text(log)
        (out / f"{case}.rc").write_text(f"{result.returncode}\n")
        if case == "first-gate-only":
            if (
                result.returncode != 1
                or "sourceScan gates = gates" not in log
                or "Fault.page 256 64" not in log
            ):
                raise RuntimeError(f"wrong CUDA typed counterexample:\n{log}")
        elif result.returncode or "sorryAx" in log:
            raise RuntimeError(log)
    for suffix in ("source", "log"):
        if (out / f"stock.{suffix}").read_bytes() != (out / f"restored.{suffix}").read_bytes():
            raise ValueError("changed restored CUDA raw evidence")
    print("CUDA raw page admission and public result: stock / typed late-unitary red / restored")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_raw_resource.py NEW_PROOF_OUTPUT")
    _main(Path(sys.argv[1]).resolve())
