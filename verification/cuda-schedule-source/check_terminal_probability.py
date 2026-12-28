"""Audit the CUDA probability producer and its existing public sampling routes."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash
from lower_mixed import CUDA, _require, active_source, projection

HERE = Path(__file__).resolve().parent
KERNEL = Path("crates/qulomb-core/src/kernels/probability.rs")
WRITER_SHA = "bd329fa73eaaea2fe1d6c0a89ac86d70fb39320e2046ccbc2e37505d167b1024"
WEIGHT_SHA = "4640ebd2102167e9234c90b8990482678fb51eefe8b8d05648c3c460856ce511"
STORE = "probabilities[ABSOLUTE_POS]"
PERMUTED = "probabilities[ABSOLUTE_POS ^ 1usize]"


def _whole_rows(root: Path, manifest: str, paths: tuple[str, ...]) -> None:
    rows = [
        row.split()
        for row in (root / "verification" / manifest).read_text().splitlines()
        if row and not row.startswith("#")
    ]
    for path in paths:
        (expected,) = [row[0] for row in rows if row[1:] in ([path], [path, "*"])]
        if sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed public CUDA probability source: {path}")


def _writer(root: Path) -> str:
    raw = (root / KERNEL).read_bytes()
    # The legacy scalar slice alone cannot authenticate an alternate active
    # CubeCL macro declaration. Freeze that source once before the isolated edit.
    if sha256(raw).hexdigest() != WRITER_SHA:
        raise ValueError("changed active CUDA probability writer source")
    helper = (root / KERNEL.with_name("measurement.rs")).read_bytes()
    if sha256(helper).hexdigest() != WEIGHT_SHA:
        raise ValueError("changed active CUDA amplitude weight source")
    _require(
        helper.decode(),
        "#[cube] pub(crate) fn amplitude_weight<F: Float>(re: F, im: F) -> F { re * re + im * im }",
    )
    actual = dynamic_cube(raw.decode(), "probabilities_kernel")
    _require(
        actual,
        """
        if ABSOLUTE_POS >= len { terminate!(); }
        let real = A::cast_from(re[ABSOLUTE_POS]);
        let imag = A::cast_from(im[ABSOLUTE_POS]);
        probabilities[ABSOLUTE_POS] = amplitude_weight::<A>(real, imag);
        """,
    )
    return actual


def _lower_writer(body: str) -> str:
    # Lower the accepted alternate actual destination, not a synthetic output
    # vector or a candidate hash mismatch. Both read expressions stay bound.
    (swapped,) = re.findall(
        r"probabilities\[ABSOLUTE_POS( \^ 1usize)?\] = amplitude_weight::<A>\(real, imag\);", body
    )
    destination = "lane ^^^ 1" if swapped else "lane"
    return f"def destination (lane : Nat) : Nat := {destination}"


def _native_route(root: Path) -> str:
    rs = (root / CUDA / "execution.rs").read_text()
    # Reuse the active selected execute_to_device body; this operation then
    # reads a different buffer, not the two-plane public StateVector return.
    projection(root, rs)
    launch = extract((root / CUDA / "kernels.rs").read_text(), "launch_probabilities")
    _require(
        launch,
        """
        probabilities_kernel::launch_unchecked::<f32, f32>(
            context.client(), cube_count, cube_dim, address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            BufferArg::from_raw_parts(probabilities.clone(), len), len,
        );
        """,
    )
    for token in (
        "cuda_address_type(context, len, &[])?",
        "CubeDim::new(context.client(), len)",
        "calculate_cube_count_elemwise(context.client(), len, cube_dim)",
    ):
        _require(launch, token)

    stages = {
        ".execute": "let state = self.execute_to_device(request)?;",
        ".size": "let output_bytes = state.len.checked_mul(std::mem::size_of::<f32>())",
        ".allocate": "let output = resource::catch_resource_stage(output_bytes",
        ".launch": (
            "kernels::launch_probabilities(&state.context, &state.buffers, &output, state.len)"
        ),
        ".fence": "sync_client(&state.context, &[&output])?;",
        ".read": ".read_one(output)",
        ".decode": "let probabilities = decode_f32_readback(",
        ".publish": "Ok((probabilities, transfer_seconds, transfer_bytes))",
    }
    run = extract(rs, "run_probabilities_f32")
    for token in stages.values():
        _require(run, token)
    _require(run, "resource::allocate_empty(&state.context, output_bytes)")
    _require(
        run,
        'decode_f32_readback(&readback, state.len, "CUDA probability execution",'
        ' "probabilities",)?;',
    )
    decoder = extract(rs, "decode_f32_readback")
    for marker in (
        "bytes.len() != expected_bytes",
        "f32::from_le_bytes",
        ".chunks_exact(std::mem::size_of::<f32>())",
    ):
        if marker not in decoder:
            raise ValueError(f"changed checked CUDA probability decoder: {marker}")
    order = ", ".join(sorted(stages, key=lambda key: run.index(stages[key])))
    return (
        "inductive Stage where\n"
        "  | execute | size | allocate | launch | fence | read | decode | publish\n"
        "  deriving DecidableEq\n"
        f"def sourceStages : List Stage := [{order}]\n"
    )


def _double_route(dispatch: str, gpu: str, reduction: str) -> str:
    """Trace the full-vector path. Prepared subsets launch a different kernel."""
    _require(
        extract(dispatch, "cuda_probabilities"),
        "super::gpu::Gpu::Cuda.probabilities(circuit, options, gate_fusion)",
    )
    backend, resident = gpu.split("impl Resident {")
    entry = extract(backend, "probabilities")
    _require(
        entry,
        """PlanReadback::buffer(len, options.precision.scalar_bytes(), len, size_of::<f64>())?;
        let (_, _, resident) = self.execute(circuit, options, fusion, readback)?;
        let result = resident.probabilities(None)?;""",
    )
    _require(
        extract(backend, "launch"),
        """let resident = Resident { gpu: self, client, re, im, len: real.len(),
            precision: plan.options().precision, limit, };
        resident.synchronize()?;""",
    )
    _require(
        extract(resident, "probabilities"),
        """Precision::F64 => {
            device_reduction::probabilities::<f64>(self.planes(), self.limit, subset)
        }""",
    )
    _require(
        extract(resident, "planes"), "re_handle: &self.re, im_handle: &self.im, len: self.len,"
    )
    kernel = extract(reduction, "probabilities")
    for fragment in (
        "None => len,",
        "let re = BufferArg::from_raw_parts(re_handle.clone(), len);",
        "let im = BufferArg::from_raw_parts(im_handle.clone(), len);",
        "let out = BufferArg::from_raw_parts(output.clone(), count);",
        """<Reduction as folded::Backend<F>>::read_expectations(
            &backend, output, count, "GPU probabilities", values, 1, descriptor_bytes,)""",
    ):
        _require(kernel, fragment)
    read = extract(reduction, "read_expectations")
    _require(read, "if bytes.len() != count * size_of::<F>()")
    before, after = entry.split("resident.probabilities(None)?;")
    body = squash(before + kernel + read + after)
    stages = {
        ".execute": "self.execute(circuit, options, fusion, readback)?",
        ".size": "let output_bytes = count * size_of::<F>();",
        ".allocate": "let output = host::empty(client, output_bytes)?;",
        ".launch": """else { probabilities_kernel::launch_unchecked::<F, F>(
            client, grid, dim, width, re, im, out, len,); }""",
        ".fence": "client.sync_buffers([&output])",
        ".read": ".read_one(output)",
        ".decode": "values.extend(F::from_bytes(&bytes).iter().copied().map(Into::<f64>::into));",
        ".publish": """Ok((result.values, result.host_device_transfer_seconds,
            result.host_device_transfer_bytes,))""",
    }
    for fragment in stages.values():
        _require(body, fragment)
    order = ", ".join(sorted(stages, key=lambda key: body.index(squash(stages[key]))))
    return f"def sourceStages64 : List Stage := [{order}]\n"


def main() -> None:
    """Run the exact stock, keyed permutation and restored source/type checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir()
    env = {**os.environ, "LEAN_PATH": str(out), "LEAN_NUM_THREADS": "1"}
    version = subprocess.check_output(["lean", "--version"], cwd=out, env=env, text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("CUDA terminal probability requires Lean 4.36.0")
    (out / "lean-version.txt").write_text(version)
    terminal = HERE.parent / "measurement-source"
    active_source(root)
    _whole_rows(
        root,
        "measurement-source/terminal_source.sha256",
        (
            "python/qulomb/simulator.py",
            "crates/qulomb-python/src/simulator.rs",
            "crates/qulomb-python/src/simulator/core.rs",
            "crates/qulomb-python/src/simulator/result.rs",
        ),
    )
    # Reuse the active public error authority for the CoreError → PyErr →
    # public exception chain, not only the unchanged simulator caller.
    _whole_rows(
        root,
        "pauli-egress/sources.sha256",
        (
            "crates/qulomb-core/src/error.rs",
            "crates/qulomb-core/src/simulator/gpu.rs",
            "crates/qulomb-core/src/simulator/device_reduction.rs",
            "crates/qulomb-python/src/error.rs",
            "crates/qulomb-python/src/simulator/error.rs",
            "crates/qulomb-python/src/simulator/request.rs",
            "python/qulomb/__init__.py",
            "python/qulomb/_error_translation.py",
            "python/qulomb/errors.py",
        ),
    )
    sim = root / "crates/qulomb-core/src/simulator"
    bridge = (root / "crates/qulomb-python/src/simulator/core.rs").read_text()
    _require(
        extract(bridge, "probabilities"),
        """Precision::F64 => {
            let (values, seconds, _) =
                qulomb_core::simulator::cuda_probabilities(circuit, options, true)?;
            (ProbabilityValues::F64(values), seconds)
        }""",
    )
    dispatch = (sim / "dispatch.rs").read_text()
    gpu = (sim / "gpu.rs").read_text()
    reduction = (sim / "device_reduction.rs").read_text()
    route32 = _native_route(root)
    route = route32 + _double_route(dispatch, gpu, reduction)
    # Mutate after authenticating the files, so a digest failure cannot pass a control.
    for label, changed in (
        (
            "device",
            (
                dispatch.replace("Gpu::Cuda.probabilities", "Gpu::Vulkan.probabilities"),
                gpu,
                reduction,
            ),
        ),
        (
            "precision",
            (dispatch, gpu.replace("probabilities::<f64>", "probabilities::<f32>"), reduction),
        ),
        (
            "width",
            (
                dispatch,
                gpu,
                reduction.replace("count * size_of::<F>()", "count * size_of::<f32>()"),
            ),
        ),
        (
            "planes",
            (dispatch, gpu.replace("im_handle: &self.im", "im_handle: &self.re"), reduction),
        ),
    ):
        try:
            _double_route(*changed)
        except ValueError as exc:
            if not str(exc).startswith("unrecognized actual CUDA operand:"):
                raise
        else:
            raise ValueError(f"undetected CUDA f64 {label} mutation")
    start = reduction.index("        cubecl::future::block_on(client.sync_buffers([&output]))")
    split = reduction.index("        let start = Instant::now();", start)
    end = reduction.index("        let host_device_transfer_seconds", split)
    late = reduction[:start] + reduction[split:end] + reduction[start:split] + reduction[end:]
    delayed = route32 + _double_route(dispatch, gpu, late)
    writer = _writer(root)
    path = out / "NativeCudaProbability.lean"
    for script, arguments, module in (
        (
            "extract_terminal_routes.py",
            (
                root / "python/qulomb_quri",
                root / "crates/qulomb-core/src/simulator/cpu/sampling.rs",
            ),
            "TerminalRouteSource",
        ),
        ("extract_terminal_payload.py", (root,), "TerminalPayloadSource"),
    ):
        with (out / f"{module}.lean").open("wb") as result:
            subprocess.run(
                [sys.executable, "-B", str(terminal / script), *map(str, arguments)],
                stdout=result,
                check=True,
            )
    for name in ("TerminalRoutes", "TerminalPayload"):
        shutil.copyfile(terminal / f"{name}.lean", out / f"{name}.lean")
    shutil.copyfile(HERE / "TerminalProbability.lean", out / "TerminalProbability.lean")

    def lean(*arguments: str, output: Path | None = None) -> int:
        args = ["lean", "-DwarningAsError=true", *arguments]
        if output is None:
            return subprocess.run(args, cwd=out, env=env, check=True).returncode
        with output.open("w") as log:
            return subprocess.run(args, cwd=out, env=env, stdout=log, stderr=log).returncode

    for module in (
        "TerminalRouteSource",
        "TerminalRoutes",
        "TerminalPayloadSource",
        "TerminalPayload",
    ):
        lean("-o", f"{module}.olean", f"{module}.lean")
    for name, body in (
        ("stock", writer),
        ("permuted", writer.replace(STORE, PERMUTED)),
        ("delayed", writer),
        ("restored", writer),
    ):
        source = (
            "import Std\nnamespace NativeCudaProbability\n"
            + (delayed if name == "delayed" else route)
            + _lower_writer(body)
            + "\nend NativeCudaProbability\n"
        )
        path.write_text(source)
        (out / f"{name}.source.lean").write_text(source)
        lean("-o", "NativeCudaProbability.olean", path.name)
        log = out / f"{name}.log"
        status = lean("TerminalProbability.lean", output=log)
        if name == "permuted":
            diagnostic = log.read_text()
            if (
                status != 1
                or "⊢ key ^^^ 1 = key" not in diagnostic
                or "at CudaTerminalProbability.writer_same_basis" not in diagnostic
            ):
                raise ValueError("same-shape CUDA output permutation did not fail the basis proof")
        elif name == "delayed":
            if status != 1 or "at CudaTerminalProbability.shared_stages" not in log.read_text():
                raise ValueError("CUDA read before synchronization did not fail the stage proof")
        elif status:
            raise ValueError(f"CUDA terminal probability proof rejected the {name} source")
    for suffix in ("source.lean", "log"):
        if (out / f"stock.{suffix}").read_bytes() != (out / f"restored.{suffix}").read_bytes():
            raise ValueError("the restored CUDA basis route did not match stock")
    print("CUDA terminal probability: stock 0 / permuted 1 / delayed fence 1 / restored 0")


if __name__ == "__main__":
    main()
