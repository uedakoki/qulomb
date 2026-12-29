"""Execute the CPU examples published in the user documentation."""

from __future__ import annotations

import re
import runpy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

EXAMPLES = Path(__file__).parents[2] / "examples"
DOCUMENTATION = EXAMPLES.parent


def _run_example(filename: str) -> str:
    output = StringIO()
    with redirect_stdout(output), patch("sys.argv", [str(EXAMPLES / filename)]):
        runpy.run_path(EXAMPLES / filename, run_name="__main__")
    return output.getvalue()


def _python_blocks(path: Path) -> list[tuple[str, str]]:
    """Extract Python fenced blocks and their nearest Markdown heading."""
    blocks: list[tuple[str, str]] = []
    heading = ""
    source: list[str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if source is None:
            if match := re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line):
                heading = match.group(1)
            if line.strip() == "```python":
                source = []
        elif line.strip() == "```":
            blocks.append((heading, "\n".join(source) + "\n"))
            source = None
        else:
            source.append(line)
    if source is not None:
        raise ValueError(f"unclosed Python fence in {path}")
    return blocks


def _run_documentation_blocks(
    path: Path, selections: tuple[tuple[str, int], ...]
) -> dict[str, object]:
    """Execute selected documentation blocks in one cumulative namespace."""
    blocks = _python_blocks(path)
    namespace: dict[str, object] = {"__name__": "__documentation_example__"}
    with redirect_stdout(StringIO()):
        for heading, occurrence in selections:
            matches = [source for block_heading, source in blocks if block_heading == heading]
            if occurrence >= len(matches):
                raise AssertionError(f"missing Python block {heading!r} #{occurrence} in {path}")
            source = matches[occurrence]
            exec(compile(source, f"{path} [{heading} #{occurrence}]", "exec"), namespace)
    return namespace


def _probabilities(output: str) -> dict[str, float]:
    return {
        basis: float(value)
        for basis, value in re.findall(r"^  \|([01]+)>: ([0-9.]+)$", output, re.MULTILINE)
    }


def _counts(output: str, heading: str, end_heading: str | None = None) -> dict[int, float]:
    section = output.split(f"{heading}:\n", maxsplit=1)[1]
    if end_heading is not None:
        section = section.split(f"{end_heading}:\n", maxsplit=1)[0]
    return {
        int(basis, 2): float(value)
        for basis, value in re.findall(r"^  \|([01]+)>: ([0-9.]+)$", section, re.MULTILINE)
    }


def test_bell_state_example_executes_on_cpu() -> None:
    output = _run_example("bell_state.py")

    assert "Bell state circuit: H(0), CNOT(0, 1)" in output
    assert "norm: 1.000000" in output
    assert _probabilities(output) == pytest.approx({"00": 0.5, "01": 0.0, "10": 0.0, "11": 0.5})


def test_ghz_state_example_executes_on_cpu() -> None:
    output = _run_example("ghz_state.py")

    assert "GHZ state circuit: H(0), CNOT(0, 1), CNOT(1, 2)" in output
    assert "norm: 1.000000" in output
    assert _probabilities(output) == pytest.approx(
        {
            "000": 0.5,
            "001": 0.0,
            "010": 0.0,
            "011": 0.0,
            "100": 0.0,
            "101": 0.0,
            "110": 0.0,
            "111": 0.5,
        }
    )


def test_quri_sampler_example_executes_on_cpu() -> None:
    output = _run_example("quri_sampler.py")

    assert "QURI Bell sampler: H(0), CNOT(0, 1)" in output
    assert "shots: 1000" in output
    sampled = _counts(output, "seeded counts", "ideal counts")
    ideal = _counts(output, "ideal counts")
    assert set(sampled) == {0, 3}
    assert sum(sampled.values()) == 1000
    assert ideal == pytest.approx({0: 500.0, 3: 500.0})


def test_quri_estimator_example_executes_on_cpu() -> None:
    output = _run_example("quri_estimator.py")

    values = {
        label: float(real)
        for label, real in re.findall(
            r"^(<[^>]+>|H2-like operator): value=([+-][0-9.]+)",
            output,
            re.MULTILINE,
        )
    }
    assert values["<Z0>"] == pytest.approx(0.0, abs=1e-6)
    assert values["<Z1>"] == pytest.approx(0.0, abs=1e-6)
    assert values["<Z0 Z1>"] == pytest.approx(1.0, abs=1e-6)
    assert values["H2-like operator"] == pytest.approx(-1.063653, abs=1e-6)


def test_quri_estimator_helpers_example_executes_on_cpu() -> None:
    output = _run_example("quri_estimator_helpers.py")

    assert "QURI estimator helpers on CQS and parametric CQS (cpu, f32)" in output
    assert "single-operator/multiple-states: +1.000000, -1.000000, +0.000000" in output
    assert "multiple-operators/single-state: +1.000000, +0.000000" in output
    assert "multiple-operators/multiple-states: -1.000000, +1.000000" in output
    assert "parameter-shift gradient: -0.707107" in output
    assert "numerical gradient: -0.707106" in output
    assert "parameter-shift Hessian: -0.707107" in output


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f64"),
        ("cpu", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
)
def test_repeated_vqe_example_matches_cpu_f64(device: str, precision: str) -> None:
    run_vqe = runpy.run_path(EXAMPLES / "quri_estimator_helpers.py")["run_vqe"]
    reference = run_vqe("cpu", "f64", measured_runs=1)["runs"][0]["history"]
    result = run_vqe(device, precision, measured_runs=2)

    assert result["iterations"] == 8
    assert result["warmup_seconds"] > 0
    assert reference[-1]["energy"] < reference[0]["energy"] - 1
    for run in result["runs"]:
        assert run["seconds"] > 0
        assert len(run["history"]) == 9
        for actual, expected in zip(run["history"], reference, strict=True):
            assert actual == pytest.approx(expected, abs=1e-5, rel=0)


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f64"),
        ("cpu", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
)
def test_noisy_comparison_example_matches_density(device: str, precision: str) -> None:
    compare = runpy.run_path(EXAMPLES / "quri_stochastic_sampler.py")["main"]
    # At 256 shots the conservative Hoeffding bound is < 0.5, so omitting
    # BitFlipNoise (giving Z=-1) fails without a fragile empirical-error cutoff.
    result = compare(device, precision, shots=256, measured_runs=1)
    run = result["runs"][0]

    assert run["density_value"] == pytest.approx(-0.5, abs=result["density_tolerance"])
    assert abs(run["sampling_value"] - run["density_value"]) <= result["statistical_bound"]
    # QURI 0.27 uses the empirical variance divided by shots (no Bessel correction).
    assert run["sampling_error"] == pytest.approx(((1 - run["sampling_value"] ** 2) / 256) ** 0.5)
    assert result["expected_standard_error"] == pytest.approx((0.75 / 256) ** 0.5)
    assert run["sampling_seconds"] > 0 and run["density_seconds"] > 0


def test_noisy_example_reproduces_seed_within_cpu_backend() -> None:
    compare = runpy.run_path(EXAMPLES / "quri_stochastic_sampler.py")["main"]
    first = compare("cpu", "f64", measured_runs=2)
    second = compare("cpu", "f64", measured_runs=2)

    assert [row["seed"] for row in first["runs"]] == [7, 8]
    assert [row["sampling_value"] for row in first["runs"]] == [
        row["sampling_value"] for row in second["runs"]
    ]


def test_quri_shot_runner_example_executes_on_cpu() -> None:
    output = _run_example("quri_shot_runner.py")

    assert "QURI shot runner: X(0), measure q0 -> c0" in output
    assert "shots: 8" in output
    assert "classical_counts: {1: 8}" in output
    assert "total counts: 8" in output


def test_quri_sampler_helpers_example_executes_on_cpu() -> None:
    output = _run_example("quri_sampler_helpers.py")

    assert "QURI sampler helpers (cpu, f32)" in output
    assert "parametric RY(pi/2) counts:" in output
    assert "concurrent counts (zero, one, plus):" in output
    assert "sampling estimator <Z0>: value=" in output


@pytest.mark.parametrize(
    "filename",
    [
        "README.ja.md",
        "README.md",
        *(
            f"docs/site/{lang}/{article}.md"
            for lang in ("ja", "en")
            for article in ("index", "quickstart", "guide", "quri", "compatibility")
        ),
    ],
)
def test_documentation_examples_match_displayed_output_on_cpu(filename: str) -> None:
    page = DOCUMENTATION / filename
    text = page.read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```\s*```text\n(.*?)```", text, re.DOTALL)
    assert len(examples) == len(_python_blocks(page)) > 0
    for source, expected in examples:
        assert 'device="cpu"' in source
        with redirect_stdout(StringIO()) as output:
            exec(compile(source, filename, "exec"), {})
        assert output.getvalue() == expected


def test_qulacs_migration_runs_before_and_after() -> None:
    paths = (
        "docs/site/en/quri.md",
        "docs/site/ja/quri.md",
    )
    examples = []
    for path in paths:
        text = (DOCUMENTATION / path).read_text(encoding="utf-8")
        diff = re.search(r"```diff\n(.*?)```", text, re.DOTALL)
        assert diff is not None
        examples.append(diff.group(1))
    assert len(set(examples)) == 1

    for excluded in ("+", "-"):
        lines = examples[0].splitlines()
        source = "\n".join(line[1:] for line in lines if not line.startswith(excluded))
        namespace = {}
        exec(compile(source, paths[0], "exec"), namespace)
        counts = namespace["counts"]
        assert set(counts) == {0, 3}
        assert sum(counts.values()) == 1000
        assert namespace["result"].value == pytest.approx(1.0 + 0.0j, abs=1e-6)


def test_user_guide_cpu_blocks_execute_with_cumulative_setup() -> None:
    namespace = _run_documentation_blocks(
        DOCUMENTATION / "docs" / "user_guide.md",
        (
            ("Build a CPU circuit", 0),
            ("Precision and initial state", 0),
            ("Precision and initial state", 1),
        ),
    )

    for name in ("state", "f32_state", "f64_state", "zero_state"):
        assert namespace[name].probabilities().tolist() == pytest.approx(
            [0.5, 0.0, 0.0, 0.5], abs=1e-6
        )
    assert namespace["basis_state"].probabilities().tolist() == pytest.approx(
        [0.0, 0.5, 0.5, 0.0], abs=1e-6
    )


@pytest.mark.parametrize(
    ("guide", "heading"),
    [("user_guide.ja.md", "バックエンドを選ぶ"), ("user_guide.md", "Selecting a backend")],
)
def test_backend_example_runs_as_one_block_on_cpu(guide: str, heading: str) -> None:
    namespace = _run_documentation_blocks(DOCUMENTATION / "docs" / guide, ((heading, 0),))
    assert namespace["state"].probabilities().tolist() == pytest.approx([0.0, 1.0])


def test_user_guide_sampling_block_executes_on_cpu() -> None:
    namespace = _run_documentation_blocks(
        DOCUMENTATION / "docs" / "user_guide.md", (("Sampling and measurements", 0),)
    )

    assert namespace["counts"] == {0: 38, 1: 62}


def test_user_guide_quri_blocks_execute_with_cumulative_setup() -> None:
    namespace = _run_documentation_blocks(
        DOCUMENTATION / "docs" / "user_guide.md",
        (("QURI Parts", 0), ("QURI Parts", 1)),
    )

    assert namespace["sample"] == {0: 514, 3: 486}
    assert namespace["ideal"] == {0: 500.0, 3: 500.0}
    assert namespace["estimate"].value == pytest.approx(1.0 + 0.0j, abs=1e-6)
