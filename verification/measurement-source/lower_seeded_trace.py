"""Check the actual explicit-seed route and emit an isolated arithmetic witness."""

import ast
import hashlib
import re
import sys
from pathlib import Path

from extract_parametric_binding import _from_import_unshadowed
from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = "crates/qulomb-core/src/"
PY = "crates/qulomb-python/src/"
CPU = CORE + "simulator/cpu/sampling.rs"
MEAS = CORE + "simulator/cpu/measurement.rs"
NARROW = CORE + "kernels/measurement.rs"
WIDE = CORE + "kernels/measurement_wide.rs"
QURI_ERRORS = "python/qulomb_quri/errors.py"
QURI_SAMPLER = "python/qulomb_quri/sampler.py"
SEAMS = {
    CPU: "initialize_rng advance_rng next_random try_each_shot run_shots",
    MEAS: "sample collapse select_measurement_outcome",
    CORE + "simulator/metal/sampling.rs": "run_shots_with_metrics",
    CORE + "simulator/runtime/cuda/execution.rs": "cuda_shot_seed run_cuda_shots",
    CORE + "simulator/runtime/shots.rs": "run execute_batch launch_measurement_sample_write",
    CORE + "simulator/wide_measurement.rs": "checked enqueue",
    CORE + "simulator/resource.rs": "measurement_outcome_words",
    WIDE: "draw_grid",
    PY + "simulator/request.rs": "parse_device",
    PY + "simulator.rs": "new run_shots",
    "python/qulomb/simulator.py": "Simulator:__init__ run_shots",
    QURI_ERRORS: "_validate_sampler_seed",
    QURI_SAMPLER: "create_shot_runner",
}


def _read(path: str) -> str:
    return (ROOT / path).read_bytes().decode()


def _named_function(path: str, name: str, body: str) -> str:
    if path.endswith(".rs"):
        return extract(body, name)
    scope: ast.AST = ast.parse(body)
    if ":" in name:
        class_name, name = name.split(":")
        (scope,) = (
            node
            for node in ast.walk(scope)
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
    (fn,) = (
        node for node in ast.walk(scope) if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return ast.dump(fn)


def source_bindings(seed_source: str | None = None) -> str:
    """Return exact live code fingerprints, not a global tree checksum."""
    errors = ast.parse(seed_source if seed_source is not None else _read(QURI_ERRORS))
    _from_import_unshadowed(errors, "numbers", "Integral")
    _from_import_unshadowed(ast.parse(_read(QURI_SAMPLER)), ".errors", "_validate_sampler_seed")
    (limit,) = (
        node
        for node in ast.walk(errors)
        if isinstance(node, ast.Name)
        and node.id == "_UINT64_MAX"
        and isinstance(node.ctx, (ast.Store, ast.Del))
    )
    expected = ast.dump(ast.parse("_UINT64_MAX = (1 << 64) - 1").body[0])
    if not any(
        isinstance(stmt, ast.Assign) and stmt.targets == [limit] and ast.dump(stmt) == expected
        for stmt in errors.body
    ):
        raise ValueError("QURI explicit seed must use the uint64 admission bound")
    cells = []
    for path, names in SEAMS.items():
        source = seed_source if path == QURI_ERRORS and seed_source is not None else _read(path)
        for name in names.split():
            node = _named_function(path, name, source)
            cells.append(f"{hashlib.sha256(node.encode()).hexdigest()}  {path}:{name}\n")
    return "".join(cells)


def cpu_rng_source(prefix: str = "actualCpu") -> tuple[str, str]:
    """Lower the complete CPU cursor update and draw to Rust and Lean witnesses."""
    sampling = _read(CPU)
    advance = extract(sampling, "advance_rng")
    draw = extract(sampling, "next_random")
    update = re.fullmatch(
        r"fn advance_rng\(seed: u64\) -> u64 \{\s*"
        r"seed\.wrapping_mul\(([\d_]+)\)\.wrapping_add\(([\d_]+)\)\s*}",
        advance,
    )
    projection = re.fullmatch(
        r"fn next_random\(state: &mut u64\) -> f64 \{\s*"
        r"\*state = advance_rng\(\*state\);\s*"
        r"\(\(\*state >> (\d+)\) as f64\) / \(\(1u64 << (\d+)\) as f64\)\s*}",
        draw,
    )
    if update is None or projection is None:
        raise ValueError("changed live CPU cursor store or grid projection")
    mult, inc = (int(x) for x in update.groups())
    shift, grid = (int(x) for x in projection.groups())
    if grid != 53 or shift + grid != 64:
        raise ValueError("expected the audited CPU half-open grid")
    lean = (
        f"def {prefix}Advance (s : BitVec 64) := s * {mult} + {inc}\n"
        f"def {prefix}Tick (s : BitVec 64) := ({prefix}Advance s).toNat / 2^{shift}\n"
    )
    return advance + "\n" + draw, lean


def _rust_probe(rng: str, *, skip_certain: bool) -> str:
    kernel = _read(NARROW)
    wide = _read(WIDE)
    measure = _read(MEAS)
    reduction = _read(CORE + "simulator/reduction.rs")
    compensated = reduction[
        reduction.index("#[derive(Default)]") : reduction.index("#[cfg(kani)]")
    ].replace("pub(super) ", "")
    helpers = "\n".join(
        extract(measure, name)
        for name in ("select_measurement_outcome", "scan_distribution", "advance_distribution")
    )
    if skip_certain:
        helpers = replace_once(
            helpers,
            "    let mut threshold = next_random(rng) * total;",
            "    if probabilities.iter().filter(|&&p| p > 0.0).count() == 1 {\n"
            "        return Ok(probabilities.iter().position(|&p| p > 0.0).unwrap());\n"
            "    }\n"
            "    let mut threshold = next_random(rng) * total;",
        )
    bit_arithmetic = (
        "\n".join(extract(kernel, name) for name in ("measurement_mix", "measurement_hash"))
        + "\n"
        + extract(wide, "draw_grid").replace("u64::cast_from", "u64::from")
    )
    template = (HERE / "seeded_trace_probe.rs.in").read_text()
    for tag, body in (
        ("RNG", rng),
        ("MASS", compensated),
        ("SELECT", helpers.replace("pub(super) ", "")),
        ("HASH", bit_arithmetic.replace("pub(super) ", "")),
    ):
        template = replace_once(template, f"@{tag}@", body)
    return template


def narrow_coordinates() -> str:
    """Project the existing host launch roles into the shared kernel shot coordinate."""
    core = CORE + "simulator/"
    sample = extract(_read(NARROW), "measurement_sample_write_kernel")
    if not re.search(
        r"let shot = ABSOLUTE_POS;[\s\S]+?let random = measurement_hash\(\s*"
        r"seed_low,\s*seed_high,\s*global_shot_offset \+ shot as u32,\s*measurement_ordinal,",
        sample,
    ):
        raise ValueError("unreviewed active measurement draw coordinate")
    launch = extract(_read(core + "runtime/shots.rs"), "launch_measurement_sample_write")
    (offset,) = re.findall(
        r"measurement_sample_write_kernel::launch_unchecked\([\s\S]+?,\s*"
        r"shots,\s*target_count,\s*outcome_count,\s*classical_words,\s*"
        r"seed_low,\s*seed_high,\s*(0|shot_offset),\s*ordinal,\s*outcome_words == 2,\s*\);",
        launch,
    )
    base = "start" if offset == "shot_offset" else "0"
    return f"""def sourceBatchShot (start lane : BitVec 32) := ({base} + lane : BitVec 32)
theorem batch_coordinate (start lane : BitVec 32) : sourceBatchShot start lane = start + lane := rfl
def sourceNarrowMetalShot (shot : BitVec 32) := sourceBatchShot shot 0
def sourceNarrowCudaShot (shot : BitVec 32) := sourceBatchShot shot 0
"""


def main(out: Path) -> None:
    """Write the named Lean source literals plus both compiled-Rust inputs."""
    expected = (HERE / "seeded-trace-source.sha256").read_text()
    if source_bindings() != expected:
        raise ValueError("explicit seed, shot coordinates or native route source changed")
    clipped = replace_once(
        _read(QURI_ERRORS),
        "    return normalized_seed",
        "    return normalized_seed & ((1 << 32) - 1)",
    )
    if source_bindings(clipped) == expected:
        raise ValueError("accepted a QURI seed validator that discards the upper word")
    print("QURI upper-word clipping rejected")
    rng, lean = cpu_rng_source()
    (out / "ActualSeededTrace.lean").write_text(lean + narrow_coordinates())
    (out / "seeded-trace.rs").write_text(_rust_probe(rng, skip_certain=False))
    (out / "skip-certain.rs").write_text(_rust_probe(rng, skip_certain=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
