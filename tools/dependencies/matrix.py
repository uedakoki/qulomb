"""Run lower/current/latest dependency smoke rows for one Python interpreter."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wheel_smoke


def _executable(value: str | None, name: str) -> str:
    executable = value or shutil.which(name)
    if not executable:
        raise RuntimeError(f"required executable was not found: {name}")
    return executable


def run_matrix(
    project_root: Path,
    python: str,
    *,
    maturin: str,
    uv: str,
    ty: str,
    forward_python: str | None = None,
) -> list[dict[str, object]]:
    """Build once per interpreter, then run every requested fresh-env mode."""
    python = wheel_smoke.python_executable(python, uv=uv)
    if forward_python is not None:
        forward_python = wheel_smoke.python_executable(forward_python, uv=uv)
    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="qulomb-dependency-matrix-") as temporary:
        root = Path(temporary)
        wheel = wheel_smoke.build_wheel(
            project_root,
            python,
            maturin=maturin,
            output_directory=root / "wheel",
        )
        for mode in ("lower", "current", "latest"):
            results.append(
                wheel_smoke.run_smoke(
                    project_root,
                    wheel,
                    python,
                    uv=uv,
                    ty=ty,
                    quri_requirements_=wheel_smoke.quri_requirements(
                        mode,
                        project_root=project_root,
                        uv=uv,
                        python=python,
                    ),
                    label=f"python-{mode}",
                )
            )

        if forward_python is not None:
            forward_wheel = wheel_smoke.build_wheel(
                project_root,
                forward_python,
                maturin=maturin,
                output_directory=root / "wheel-forward",
            )
            results.append(
                wheel_smoke.run_smoke(
                    project_root,
                    forward_wheel,
                    forward_python,
                    uv=uv,
                    ty=ty,
                    quri_requirements_=wheel_smoke.quri_requirements(
                        "latest",
                        project_root=project_root,
                    ),
                    label="python-forward",
                )
            )
    print(json.dumps(results, sort_keys=True))
    return results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--python", default="python3.13")
    parser.add_argument(
        "--forward-python",
        help="optional forward-only interpreter (for example python3.14); never a support claim",
    )
    parser.add_argument("--maturin")
    parser.add_argument("--uv")
    parser.add_argument("--ty")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI options and run the dependency matrix."""
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    run_matrix(
        project_root,
        args.python,
        maturin=_executable(args.maturin, "maturin"),
        uv=_executable(args.uv, "uv"),
        ty=_executable(args.ty, "ty"),
        forward_python=args.forward_python,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
