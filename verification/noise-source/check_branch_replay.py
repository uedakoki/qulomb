"""Check branch selection and replay against the live host and CubeCL bodies."""

import re
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from branch_roundoff_probe import CORE, HERE, NEGATIVES, lean_leaves, lower, run
from lower_gpu_density import dynamic_cube, extract
from lower_trajectory_selector import AFTER
from lower_trajectory_selector import lower as selector
from negative_gpu_density import replace_once
from trajectory_normalization_probe import specialize

ROOT = HERE.parent.parent


def shared(core: Path, scalar: str) -> str:
    """Replay the typed heap and the selected operator using host slices."""
    gpu = (core / "simulator/trajectory/gpu.rs").read_text()
    kernel = (core / "kernels/trajectory.rs").read_text()
    stages = []
    for name in ("leaves", "level"):
        body = dynamic_cube(gpu, name)
        body = replace_once(body, "<F: Float>", "").replace("[F]", f"[{scalar}]")
        stages.append(body.replace("F::new(0.0f32)", f"0.0{scalar}"))
    stages.append(
        specialize(dynamic_cube(kernel, "normalize_trajectory_state_kernel"), scalar, scalar)
    )
    functions = []
    for body, name in zip(
        stages, ("leaves", "level", "normalize_trajectory_state_kernel"), strict=True
    ):
        body = replace_once(body, f"fn {name}(", f"fn {name}(absolute_pos: usize, ")
        functions.append(
            body.replace("ABSOLUTE_POS", "absolute_pos").replace("terminate!()", "return")
        )
    norm = extract(gpu, "normalize")
    guard = norm[norm.index("if !norm.is_finite()") : norm.index("let len =")]
    (scale,) = re.findall(r"F::coefficient\(([^,]+)\),", norm)
    channel = extract(gpu, "apply_channel")
    visit = channel[channel.index("select_and_collapse(") : channel.rindex("}")]
    visit = replace_once(
        visit,
        "self.apply_kraus::<F>(channel, &channel.operators[index])?",
        f"{{ apply_kraus_{scalar}(&x, &y, &mut re, &mut im, &channel, index)?; mass(&re, &im) }}",
    )
    visit = replace_once(
        visit, "self.normalize::<F>(norm)?;", "normalize(&mut re, &mut im, norm)?;"
    )
    visit = replace_once(
        visit,
        "std::mem::swap(&mut self.state, &mut self.scratch);",
        "published = Some((index, re, im));",
    )
    host = (core / "simulator/trajectory.rs").read_text()
    functions.append(
        host[host.index("enum BranchVisit {") : host.index("pub(super) fn select_branch(")]
    )
    reduce = extract(gpu, "reduce")
    loop = reduce[reduce.index("let mut width") : reduce.index("width /= 2;") + len("width /= 2;")]
    loop = (
        loop[: loop.index("let (count, dim, address)")]
        + """
        for i in 0..=width {
            level(i, &mut nodes, width);
        }
        """
        + loop[loop.index("width /= 2;") :]
        + "}"
    )
    (read,) = re.findall(r"Ok\(prefix\[(\d+)\].into\(\)\)", extract(gpu, "mass"))
    template = (HERE / "shared_branch.rs.in").read_text()
    return (
        template.replace("@SCALAR@", scalar)
        .replace("@VISIT@", visit)
        .replace("@LEVELS@", loop)
        .replace("@ROOT@", read)
        .replace("@KERNELS@", "\n".join(functions))
        .replace("@GUARD@", guard)
        .replace("@SCALE@", scale)
        .replace("@FIRST@", "FIRST_MASS" if scalar == "f64" else "0.5")
        .replace("@SELECTED@", "0" if scalar == "f64" else "1")
    )


def main() -> None:
    """Reject changed scan order and mutations of both reduction precisions."""
    core = ROOT / CORE
    theorem = (HERE / "BranchReplay.lean").read_text()
    bounds = (HERE / "BranchRoundoff.lean").read_text().removeprefix("import Std")
    selection = selector(ROOT)
    original = Path.read_text
    file = core / "simulator/cpu/measurement.rs"
    measurement = file.read_text()
    advance = extract(measurement, "advance_distribution")
    mutant = replace_once(measurement, advance, advance[: advance.index("{")] + AFTER)
    with patch.object(Path, "read_text", lambda p: mutant if p == file else original(p)):
        changed_selection = selector(ROOT)
    for changed, code in ((False, selection), (True, changed_selection)):
        proof = code + lean_leaves(core) + "\n" + bounds + "\n" + theorem
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", "--stdin"],
            text=True,
            input=proof,
            capture_output=True,
        )
        if changed:
            if result.returncode != 1 or not any(
                line.startswith("'BranchRoundoff.first_positive' depends on axioms:")
                and "sorryAx" in line
                for line in result.stdout.splitlines()
            ):
                raise ValueError("expected failure for compare after subtract")
        else:
            print(result.stdout)
            result.check_returncode()
            if "sorryAx" in result.stdout:
                raise ValueError("incomplete replay proof")
    source = lower(ROOT) + shared(core, "f32") + shared(core, "f64")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        run(out / "positive.rs", source)
        for name, (old, new, rejected) in NEGATIVES.items():
            run(out / f"{name}.rs", replace_once(source, old, new), rejected)
        for scalar in ("f32", "f64"):
            body = shared(core, scalar)
            for name, old, new in (
                ("right", "parent * 2usize + 1usize", "parent * 2usize"),
                ("scale", "norm.sqrt().recip()", "norm.sqrt()"),
                ("wrong_branch", "Collapse(selected)", "Collapse(1-selected)"),
            ):
                altered = replace_once(source, body, replace_once(body, old, new))
                run(out / f"{name}_{scalar}.rs", altered, f"shared {scalar}")
        print((out / "positive.log").read_text())


if __name__ == "__main__":
    main()
