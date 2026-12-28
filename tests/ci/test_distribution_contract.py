from __future__ import annotations

import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from tests.ci.test_wheel_privacy import write_record
from tools.dependencies import wheel_privacy, wheel_smoke
from tools.dependencies.wheel_smoke import _assert_wheel_contents

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("route", ["build", "smoke"])
@pytest.mark.parametrize("private_path", ["/Users/builder/checkout", "/nix/store/rust/sysroot"])
def test_development_wheels_keep_debug_paths(monkeypatch, tmp_path, route, private_path):
    wheel = tmp_path / "fixture.whl"
    info = "qulomb-0.0.0.dist-info"

    def write_wheel():
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("qulomb/_native.so", b"\0" + private_path.encode() + b"\0")
            archive.writestr("qulomb/py.typed", "")
            archive.writestr(
                f"{info}/METADATA",
                "Name: qulomb\n"
                "License-File: LICENSE\nLicense-File: NOTICE\n"
                "License-File: THIRD_PARTY_NOTICES.txt\n",
            )
            for name in wheel_privacy.LEGAL:
                archive.writestr(f"{info}/licenses/{name}", "legal bytes\n")
            write_record(archive, info)

    commands = []

    def run(command, **kwargs):
        commands.append(list(command))
        if route == "build":
            assert kwargs["cwd"] == ROOT
            write_wheel()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(wheel_smoke, "_run", run)
    if route == "build":
        assert (
            wheel_smoke.build_wheel(
                ROOT, sys.executable, maturin="maturin", output_directory=tmp_path
            )
            == wheel
        )
        assert commands[0][:3] == ["maturin", "build", "--locked"]
        assert "--release" not in commands[0]
    else:
        write_wheel()
        monkeypatch.setattr(wheel_smoke, "_python_version", lambda *_a, **_kw: "3.12.14")
        monkeypatch.setattr(wheel_smoke, "_create_venv", lambda *a, **k: Path(sys.executable))
        monkeypatch.setattr(wheel_smoke, "_venv_site_packages", lambda *a, **k: tmp_path)
        monkeypatch.setattr(wheel_smoke, "_probe", lambda *a, **k: {"qulomb": "0.0.0"})
        result = wheel_smoke.run_smoke(
            ROOT, wheel, sys.executable, uv="uv", ty="ty", base_only=True
        )
        assert len(result["base"]) == 1
        assert any(command[1:3] == ["pip", "install"] for command in commands)
    with pytest.raises(ValueError, match="private build path"):
        wheel_privacy.inspect_wheel(wheel)


def test_wheel_smoke_is_the_isolated_distribution_gate() -> None:
    script = (ROOT / "tools" / "dependencies" / "wheel_smoke.py").read_text()
    for contract in (
        "maturin",
        "uv",
        "fresh",
        "qulomb/py.typed",
        "qulomb_reference",
        "qulomb.profiler",
        "PYTHONPATH",
        "quri_parts",
        "create_vector_sampler",
        "create_vector_ideal_sampler",
        "create_vector_estimator",
        "convert_circuit",
        "pip",
        "--quri-mode",
    ):
        assert contract in script


def test_distribution_recipe_delegates_to_owned_smoke_script() -> None:
    justfile = (ROOT / "justfile").read_text()
    recipe = justfile.split("wheel-smoke:\n", maxsplit=1)[1].split("\nmetal-doctor:", maxsplit=1)[0]
    assert "wheel_smoke.py" in recipe or "tools.dependencies.wheel_smoke" in recipe


def test_probe_requires_selected_device_and_propagates_failure(tmp_path: Path) -> None:
    result = wheel_smoke._probe(
        Path(sys.executable),
        'import json, sys; print(json.dumps({"device": sys.argv[2]}))',
        project_root=ROOT,
        cwd=tmp_path,
        device="metal",
    )
    assert result == {"device": "metal"}
    with pytest.raises(RuntimeError, match="Metal unavailable"):
        wheel_smoke._probe(
            Path(sys.executable),
            'raise RuntimeError("Metal unavailable")',
            project_root=ROOT,
            cwd=tmp_path,
            device="metal",
        )


def test_public_probe_rejects_caught_panics_without_echoing_paths(tmp_path):
    with pytest.raises(SystemExit, match="invalid output") as error:
        wheel_smoke._probe(
            Path(sys.executable),
            'import sys; print("thread panicked at private.rs", file=sys.stderr); print("{}")',
            project_root=ROOT,
            cwd=tmp_path,
            public_step="base cpu probe",
        )
    assert "private.rs" not in str(error.value)


def test_base_only_binary_smoke_does_not_attempt_quri(monkeypatch, tmp_path: Path, capsys) -> None:
    commands = []
    probes = []
    monkeypatch.setattr(wheel_smoke, "_assert_wheel_contents", lambda _: "qulomb.dist-info")
    monkeypatch.setattr(wheel_smoke, "_python_version", lambda *_a, **_kw: "3.12.14")
    monkeypatch.setattr(wheel_smoke, "_create_venv", lambda *args, **kwargs: Path(sys.executable))
    monkeypatch.setattr(wheel_smoke, "_venv_site_packages", lambda *args, **kwargs: tmp_path)

    def run(command, **kwargs):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0)

    def probe(*args, **kwargs):
        probes.append(kwargs)
        return {"qulomb": "0.1.0", "python": "3.12.14"}

    monkeypatch.setattr(wheel_smoke, "_run", run)
    monkeypatch.setattr(wheel_smoke, "_probe", probe)
    result = wheel_smoke.run_smoke(
        ROOT,
        tmp_path / "wheel.whl",
        sys.executable,
        uv="uv",
        ty="ty",
        require_metal=True,
        only_binary=True,
        base_only=True,
        deny_nix=True,
    )
    assert len(result["base"]) == 2
    assert result["wheel"] == "wheel.whl"
    assert str(tmp_path) not in capsys.readouterr().out
    assert [probe["device"] for probe in probes] == ["cpu", "metal"]
    assert all(probe["deny_nix"] for probe in probes)
    installs = [command for command in commands if command[1:3] == ["pip", "install"]]
    assert len(installs) == 1
    assert "--quiet" in installs[0]
    assert installs[0][-3:-1] == ["--only-binary", ":all:"]
    checks = [command for command in commands if command[1:3] == ["pip", "check"]]
    assert len(checks) == 1
    assert "--quiet" in checks[0]
    assert not any("[quri]" in str(argument) for command in commands for argument in command)


def test_current_quri_constraints_use_target_marker_branch(monkeypatch, tmp_path: Path) -> None:
    marker_fixture = {
        "target": (
            "numpy==2.4.4",
            "quri-parts-circuit==0.25.1",
            "quri-parts-core==0.25.1",
        ),
        "other": (
            "quri-parts-circuit==0.21.0",
            "quri-parts-core==0.21.0",
        ),
    }
    export_output = "\n".join(marker_fixture["target"]) + "\n"
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=export_output, stderr="")

    monkeypatch.setattr(wheel_smoke, "_run", fake_run)
    requirements = wheel_smoke.quri_requirements(
        "current",
        project_root=tmp_path,
        uv="/fake/uv",
        python=sys.executable,
    )

    assert requirements == list(marker_fixture["target"])
    assert all(version not in requirements for version in marker_fixture["other"])
    assert calls and calls[0][1:3] == ["export", "--locked"]
    assert calls[0][calls[0].index("--extra") : calls[0].index("--extra") + 2] == [
        "--extra",
        "quri",
    ]
    assert calls[0][-2:] == ["--python", sys.executable]


def test_wheel_contents_reject_checkout_only_packages(tmp_path: Path) -> None:
    valid = tmp_path / "valid.whl"
    with zipfile.ZipFile(valid, "w") as archive:
        archive.writestr("qulomb/__init__.py", "")
        archive.writestr("qulomb/py.typed", "")
        archive.writestr("qulomb_quri/__init__.py", "")
        archive.writestr(
            "qulomb-0.0.0.dist-info/METADATA",
            "Name: qulomb\nLicense: Qulomb original code: Apache-2.0\n"
            "License-File: LICENSE\nLicense-File: NOTICE\n"
            "License-File: THIRD_PARTY_NOTICES.txt\n",
        )
        for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt"):
            archive.writestr(f"qulomb-0.0.0.dist-info/licenses/{filename}", "license text\n")
        write_record(archive, "qulomb-0.0.0.dist-info")
    assert _assert_wheel_contents(valid) == "qulomb-0.0.0.dist-info"

    invalid = tmp_path / "invalid.whl"
    with zipfile.ZipFile(invalid, "w") as archive:
        archive.writestr("qulomb/__init__.py", "")
        archive.writestr("qulomb/py.typed", "")
        archive.writestr("benches/profiler.py", "")
        archive.writestr("qulomb-0.0.0.dist-info/METADATA", "Name: qulomb\n")
    with pytest.raises(AssertionError, match=r"non-runtime|excluded"):
        _assert_wheel_contents(invalid)


def test_wheel_rejects_missing_third_party_notice_bytes(tmp_path: Path) -> None:
    wheel = tmp_path / "missing-notices.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("qulomb/py.typed", "")
        archive.writestr(
            "qulomb-0.0.0.dist-info/METADATA",
            "Name: qulomb\nLicense: Qulomb original code: Apache-2.0\n"
            "License-File: LICENSE\nLicense-File: NOTICE\n"
            "License-File: THIRD_PARTY_NOTICES.txt\n",
        )
        archive.writestr("qulomb-0.0.0.dist-info/licenses/LICENSE", "license text\n")
        archive.writestr("qulomb-0.0.0.dist-info/licenses/NOTICE", "notice text\n")
    with pytest.raises(AssertionError, match=r"non-empty license file: THIRD_PARTY_NOTICES\.txt"):
        _assert_wheel_contents(wheel)


def test_subprocess_drops_python_paths_preserving_development_loader(monkeypatch, tmp_path) -> None:
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
        monkeypatch.setenv(name, "/nix/host-only")

    def run(command, **kwargs):
        assert not {"PYTHONPATH", "PYTHONHOME"} & kwargs["env"].keys()
        assert kwargs["env"]["LD_LIBRARY_PATH"] == "/nix/host-only"
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(wheel_smoke.subprocess, "run", run)
    wheel_smoke._run(("python", "-I"), cwd=tmp_path)


def test_source_free_rejects_inherited_loader_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(wheel_smoke.sys, "platform", "linux")
    monkeypatch.setattr(Path, "exists", lambda _: False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/nix/host-only")
    with pytest.raises(RuntimeError, match="empty loader environment"):
        wheel_smoke.run_smoke(
            tmp_path, tmp_path / "wheel.whl", sys.executable, uv="uv", ty="ty", source_free=True
        )


def test_source_free_consumer_rejects_checkout_mount(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="without /nix or the checkout"):
        wheel_smoke.run_smoke(
            tmp_path,
            tmp_path / "wheel.whl",
            sys.executable,
            uv="uv",
            ty="ty",
            source_free=True,
        )


def test_reference_oracle_is_owned_by_test_support_and_excluded_from_wheel() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert not tuple((ROOT / "python" / "qulomb_reference").glob("*.py"))
    assert (ROOT / "tests" / "support" / "qulomb_reference" / "simulator.py").is_file()
    assert config["tool"]["maturin"]["python-packages"] == ["qulomb", "qulomb_quri"]


def test_runtime_has_no_checkout_benchmark_dependency() -> None:
    assert not tuple((ROOT / "python" / "qulomb" / "profiler").glob("*.py"))

    runtime_sources = (
        path
        for package in (ROOT / "python" / "qulomb", ROOT / "python" / "qulomb_quri")
        for path in package.rglob("*.py")
    )
    for source in runtime_sources:
        contents = source.read_text()
        assert re.search(r"^\s*(?:from|import) benches\b", contents, re.MULTILINE) is None


def test_repository_imports_use_the_test_support_namespace() -> None:
    source_roots = (ROOT / "tests",)
    python_sources = (
        path
        for source_root in source_roots
        for path in source_root.rglob("*.py")
        if "support/qulomb_reference" not in path.as_posix()
    )

    for source in python_sources:
        contents = source.read_text()
        assert re.search(r"^\s*(?:from|import) qulomb_reference\b", contents, re.MULTILINE) is None
