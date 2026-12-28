# ruff: noqa: RUF001  # Lean product syntax.
"""Project the checked public density diagonal consumer, not the NumPy implementation."""

import ast
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

from lower_density_factory import PY, _fn, _python
from negative_gpu_density import replace_once

HOST = "python/qulomb_quri/_sampling_backend.py"
QURI = "python/qulomb_quri/__init__.py"


def _custody(root: Path) -> None:
    manifests = root / "verification"
    for rowset, files in (
        (manifests / "noise-source/thermal_native.sha256", (PY, HOST)),
        (manifests / "pauli-egress/sources.sha256", (QURI,)),
    ):
        for name in files:
            (expected,) = [
                row[0]
                for line in rowset.read_text().splitlines()
                if (row := line.split())[1:2] == [name]
            ]
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed active density payload source: {name}")


def _project(density: str, host: str, modes: list[tuple[bool, bool]]) -> str:
    sampler = _fn(density, "sampler")
    # Reuse the five-factory checker for real arguments. Check the destination
    # and first consumer too: neither the separate trace nor a fresh vector.
    required = [
        "probabilities, _, _, circuit = _density_request(quri_circuit, noise_model, "
        "device=device, precision=precision, initial_state=initial_state, "
        "max_memory_bytes=max_memory_bytes, probabilities=True)",
        "validated = _validated_probabilities(probabilities, circuit=circuit, precision=precision)",
        "if ideal:\n    return _sampling_backend.host_ideal_result(validated, normalized_shots)",
    ]
    if [ast.unparse(node) for node in sampler.body[-5:-2]] != required:
        raise ValueError("expected the same returned diagonal in both density sinks")
    if ast.unparse(sampler.body[-1]) != (
        "return _sampling_backend.host_sample_counts(rng, validated, normalized_shots)"
    ):
        raise ValueError("changed standard density output")
    if ast.unparse(_fn(density, "_validated_probabilities").body[-1]) != (
        "return _sampling_backend.validated_probability_vector(probabilities, circuit=circuit, "
        "precision=precision)"
    ):
        raise ValueError("wrong reached density validator")
    validator = _fn(host, "validated_probability_vector")
    steps = [ast.unparse(node) for node in validator.body[1:]]
    if steps[0] != (
        "probabilities = require_backend_vector(payload, circuit=circuit, "
        "boundary='probability_vector', dtype_kind='floating')"
    ) or [ast.unparse(node.test) for node in validator.body[2:4] if isinstance(node, ast.If)] != [
        "not bool(np.all(np.isfinite(probabilities)))",
        "bool(np.any(probabilities < 0.0))",
    ]:
        raise ValueError("expected shape, finite, then nonnegative validation")
    if steps[3] != "total = float(np.sum(probabilities, dtype=np.float64))" or steps[5:8] != [
        "if not np.isfinite(total) or not np.isclose(total, 1.0, rtol=tolerance, atol=tolerance):"
        "\n    raise BackendContractError('probability_vector backend returned values "
        "that are not normalized')",
        "normalized = probabilities.astype(np.float64, copy=True)",
        "normalized /= total",
    ]:
        raise ValueError("expected the same finite diagonal sum for admission and normalization")
    for function, expected in (
        (
            "host_sample_counts",
            "return {index: int(count) for index, count in enumerate(dense_counts) "
            "if int(count) > 0}",
        ),
        (
            "host_ideal_result",
            "return {index: float(probability) * shots "
            "if use_python_float_multiplication else float(probability * shots) "
            "for index, probability in enumerate(probabilities) if probability > 0.0}",
        ),
    ):
        if ast.unparse(_fn(host, function).body[-1]) != expected:
            raise ValueError(f"changed ordered sparse density sink: {function}")
    if ast.unparse(_fn(host, "host_sample_counts").body[-2]) != (
        "dense_counts = rng.multinomial(shots, probabilities)"
    ):
        raise ValueError("density draw did not consume the selected vector and shots")
    selected = {"return normalized": "values", "return normalized[::-1]": "values.reverse"}
    if len(steps) != 9 or steps[-1] not in selected:
        raise ValueError("unsupported normalized density payload")
    matrix = ", ".join(f"({str(state).lower()}, {str(ideal).lower()})" for state, ideal in modes)
    return (
        "import Std\nnamespace ActualDensityPayload\n"
        f"def modes : List (Bool × Bool) := [{matrix}]\n"
        f"def returned (values : List Rat) : List Rat := {selected[steps[-1]]}\n"
        "end ActualDensityPayload\n"
    )


def check_payload(root: Path, out: Path) -> None:
    """Elaborate the ordinary source projection and its positional negative."""
    _custody(root)
    _, _, modes = _python(root)
    density, host = ((root / path).read_text() for path in (PY, HOST))
    alternate = replace_once(host, "    return normalized\n", "    return normalized[::-1]\n")
    out.mkdir()
    stock = out / "ActualDensityPayload.lean"
    stock.write_text(_project(density, host, modes))
    wrong = out / "wrong-order"
    wrong.mkdir()
    (wrong / stock.name).write_text(_project(density, alternate, modes))
    measure = root / "verification/measurement-source"
    for projector, args, module in (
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
        with (out / f"{module}.lean").open("w") as result:
            subprocess.run(
                ["python3", "-B", str(measure / projector), *args], stdout=result, check=True
            )
    for name in ("TerminalRoutes", "TerminalPayload"):
        shutil.copyfile(measure / f"{name}.lean", out / f"{name}.lean")
    source = out / "DensityPayload.lean"
    shutil.copyfile(Path(__file__).with_name(source.name), source)

    def lean(scope: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["lean", "-DwarningAsError=true", *args],
            cwd=scope,
            env=os.environ | {"LEAN_PATH": f"{scope}:{out}"},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    if "Lean (version 4.36.0," not in subprocess.check_output(["lean", "--version"], text=True):
        raise ValueError("use the reviewed Lean 4.36.0")
    for module in (
        "TerminalRouteSource",
        "TerminalRoutes",
        "TerminalPayloadSource",
        "TerminalPayload",
        "ActualDensityPayload",
    ):
        compiled = lean(out, "-o", f"{module}.olean", f"{module}.lean")
        (out / f"{module}.log").write_text(compiled.stdout)
        compiled.check_returncode()
    outputs = [("stock", lean(out, source.name))]
    compiled = lean(wrong, "-o", "ActualDensityPayload.olean", stock.name)
    (wrong / "compiled.log").write_text(compiled.stdout)
    compiled.check_returncode()
    outputs.extend(
        (("wrong-order", lean(wrong, str(source))), ("restored", lean(out, source.name)))
    )
    for stage, result in outputs:
        (out / f"{stage}.log").write_text(result.stdout)
        (out / f"{stage}.status").write_text(f"{result.returncode}\n")
        if stage == "wrong-order":
            if (
                result.returncode != 1
                or "ActualDensityPayload.returned values = values" not in result.stdout
            ):
                raise ValueError("same-mass reversed source did not fail at the typed basis law")
        else:
            result.check_returncode()
    print("ordered density payload: original / reversed order / restored = 0/1/0")
