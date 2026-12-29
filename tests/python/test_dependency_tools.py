"""Focused checks for the dependency and workflow tool entry points."""

import subprocess
from pathlib import Path

import pytest

from tools.dependencies import audit, matrix, python_check, rust_check, wheel_smoke


def test_audit_selector_defaults_to_all() -> None:
    parser = audit.argparse.ArgumentParser()
    parser.add_argument("--ecosystem", choices=("rust", "python", "all"), default="all")
    args = parser.parse_args([])
    assert args.ecosystem == "all"


def test_python_inventory_has_unknown_license_without_policy() -> None:
    entries = python_check.parse_requirements(
        "numpy==2.0.0\n# via project\nlocal @ file:///tmp/local\n"
    )
    assert entries == [python_check.LicenseEntry("numpy", "2.0.0")]
    assert python_check._requirements_text("Using CPython 3.13\nnumpy==2.0.0\n") == "numpy==2.0.0\n"


def test_python_inventory_uses_installed_license_metadata_and_keeps_missing_unknown() -> None:
    entries = python_check.parse_requirements(
        "licensed==1.0.0\nclassifier-only==2.0.0\nmissing==3.0.0\n",
        {
            "licensed": {"License-Expression": ["BSD-3-Clause"]},
            "classifier-only": {"Classifier": ["License :: OSI Approved :: MIT License"]},
            "missing": {},
        },
    )
    assert entries == [
        python_check.LicenseEntry(
            "classifier-only", "2.0.0", "License :: OSI Approved :: MIT License"
        ),
        python_check.LicenseEntry("licensed", "1.0.0", "BSD-3-Clause"),
        python_check.LicenseEntry("missing", "3.0.0"),
    ]


def test_python_inventory_prefers_classifier_over_multiline_license_text() -> None:
    assert (
        python_check._license_from_metadata(
            {
                "License": ["Copyright text\nwith multiple lines"],
                "Classifier": ["License :: OSI Approved :: BSD License"],
            }
        )
        == "License :: OSI Approved :: BSD License"
    )


def test_python_inventory_omits_platform_marked_packages_not_in_venv() -> None:
    entries = python_check.parse_requirements(
        "windows-only==1.0.0 ; sys_platform == 'win32'\ninstalled==2.0.0\n",
        {"installed": {"License": ["MIT"]}},
    )
    assert entries == [python_check.LicenseEntry("installed", "2.0.0", "MIT")]


def test_python_exports_are_locked_and_exclude_local_project() -> None:
    for profile in python_check.PROFILES:
        command = python_check._export_command(profile)
        assert "--locked" in command
        assert "--no-emit-project" in command
        assert "--no-emit-local" in command


def test_rust_license_inventory_excludes_path_packages_and_keeps_unknown() -> None:
    entries = rust_check.third_party_license_inventory(
        {
            "packages": [
                {"name": "qulomb-core", "version": "0.1.0", "source": None},
                {
                    "name": "third-party",
                    "version": "1.0.0",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                },
                {
                    "name": "licensed",
                    "version": "2.0.0",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                    "license": "MIT",
                },
            ]
        }
    )
    assert entries == [
        rust_check.LicenseEntry("licensed", "2.0.0", "MIT"),
        rust_check.LicenseEntry("third-party", "1.0.0", "unknown"),
    ]


@pytest.mark.parametrize(
    ("status", "stdout", "stderr", "expected_error"),
    (
        (0, '{"packages": []}', "warning: diagnostic on stderr\n", None),
        (0, "invalid JSON", "metadata diagnostic\n", "JSONDecodeError"),
        (1, "metadata stdout\n", "cargo metadata failed\n", "cargo metadata failed"),
    ),
)
def test_rust_license_inventory_separates_json_and_retains_errors(
    monkeypatch, tmp_path: Path, capsys, status, stdout, stderr, expected_error
) -> None:
    def run(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        return subprocess.CompletedProcess(command, status, stdout, stderr)

    monkeypatch.setattr(rust_check.subprocess, "run", run)
    entries, error = rust_check._license_inventory(tmp_path)
    assert entries == []
    if expected_error is None:
        assert error is None
    else:
        assert error is not None
        assert error.status == "execerror"
        assert error.exit_code == rust_check.EXIT_EXECUTION_ERROR
        rust_check._render_result(error)
        output = capsys.readouterr().out
        assert expected_error in output
        assert stderr.strip() in output
        if status:
            assert stdout.strip() in output


def test_rust_license_inventory_reports_missing_command(monkeypatch, tmp_path: Path) -> None:
    def run(command, **kwargs):
        raise FileNotFoundError("cargo not found")

    monkeypatch.setattr(rust_check.subprocess, "run", run)
    entries, error = rust_check._license_inventory(tmp_path)
    assert entries == []
    assert error is not None
    assert error.exit_code == rust_check.EXIT_EXECUTION_ERROR
    assert "FileNotFoundError: cargo not found" in error.output


def test_rust_audit_keeps_stderr_vulnerability_classification(monkeypatch, tmp_path: Path) -> None:
    def run(command, **kwargs):
        if command[1] == "metadata":
            return subprocess.CompletedProcess(command, 0, '{"packages": []}', "warning\n")
        return subprocess.CompletedProcess(command, 1, "audit stdout\n", "RUSTSEC-2026-0001\n")

    monkeypatch.setattr(rust_check.subprocess, "run", run)
    monkeypatch.setattr(rust_check.shutil, "which", lambda _: "/bin/cargo-deny")
    result, entries, error = rust_check.run_rust_audit(tmp_path)
    assert error is None
    assert entries == []
    assert result.status == "vulnerability"
    assert result.exit_code == rust_check.EXIT_VULNERABILITY
    assert "audit stdout" in result.output
    assert "RUSTSEC-2026-0001" in result.output


@pytest.mark.parametrize("python_request", ("3.13", "python3.13", "explicit", None))
def test_python_resolution_keeps_existing_executable(
    monkeypatch, tmp_path: Path, python_request
) -> None:
    executable = tmp_path / "python3.13"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    python_request = str(executable) if python_request == "explicit" else python_request
    assert wheel_smoke.python_executable(python_request, default=str(executable)) == str(executable)


@pytest.mark.parametrize("python_request", ("3.14", "python3.14"))
@pytest.mark.parametrize("provision", (False, True))
def test_python_resolution_uses_uv_path_and_provisions_only_when_missing(
    monkeypatch, tmp_path: Path, python_request, provision
) -> None:
    executable = tmp_path / "managed" / "python3.14"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    calls = []
    find = ("/configured/uv", "python", "find", "--no-project", "--system", "3.14")

    def run(command, **kwargs):
        calls.append(command)
        if provision and len(calls) == 1:
            raise subprocess.CalledProcessError(1, command, stderr="Python not found")
        return subprocess.CompletedProcess(command, 0, f"{executable}\n", "")

    monkeypatch.setattr(wheel_smoke, "_run", run)
    assert wheel_smoke.python_executable(python_request, uv="/configured/uv") == str(executable)
    assert calls == (
        [find, ("/configured/uv", "python", "install", "--no-bin", "3.14"), find]
        if provision
        else [find]
    )


@pytest.mark.parametrize("python_request", ("missing-python", "/missing/bin/python3.14"))
def test_python_resolution_rejects_missing_explicit_commands(monkeypatch, python_request) -> None:
    monkeypatch.setattr(wheel_smoke.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="required Python executable was not found"):
        wheel_smoke.python_executable(python_request)


@pytest.mark.parametrize("stdout", ("", "/missing/resolved/python3.14\n"))
def test_python_resolution_rejects_invalid_uv_output(monkeypatch, stdout) -> None:
    monkeypatch.setattr(wheel_smoke.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        wheel_smoke,
        "_run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout, ""),
    )
    with pytest.raises(RuntimeError, match="uv did not resolve an executable Python"):
        wheel_smoke.python_executable("3.14", uv="/configured/uv")


def test_python_resolution_retains_uv_command_failure(monkeypatch) -> None:
    monkeypatch.setattr(wheel_smoke.shutil, "which", lambda _: None)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(2, command, stderr="uv diagnostic")

    monkeypatch.setattr(wheel_smoke, "_run", run)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        wheel_smoke.python_executable("3.14", uv="/configured/uv")
    assert caught.value.returncode == 2
    assert caught.value.stderr == "uv diagnostic"
    assert caught.value.cmd == ("/configured/uv", "python", "install", "--no-bin", "3.14")
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["lower", "current", "latest"])
def test_explicit_quri_requirements_override_matrix_defaults(mode: str, tmp_path: Path) -> None:
    explicit = ("quri-parts-core==0.29.0", "numpy==2.5.0")
    requirements = wheel_smoke.quri_requirements(mode, project_root=tmp_path, explicit=explicit)
    assert requirements == list(explicit)


def test_matrix_resolves_interpreters_before_build_and_preserves_all_rows(
    monkeypatch, tmp_path: Path
) -> None:
    calls = []
    paths = {"python3.13": "/resolved/python3.13", "python3.14": "/managed/python3.14"}

    def resolve(python, *, uv):
        assert uv == "/configured/uv"
        calls.append(("resolve", python))
        return paths[python]

    def build(project_root, python, **kwargs):
        assert project_root == tmp_path
        calls.append(("build", python))
        return Path(f"{python}.whl")

    def locked_requirements(project_root, *, uv, python):
        assert project_root == tmp_path
        assert uv == "/configured/uv"
        assert python == paths["python3.13"]
        return ["quri-parts-core==0.29.0", "numpy==2.5.0"]

    def smoke(project_root, wheel, python, **kwargs):
        assert project_root == tmp_path
        assert wheel == Path(f"{python}.whl")
        calls.append(("smoke", python, kwargs["label"], kwargs["quri_requirements_"]))
        return {"label": kwargs["label"]}

    monkeypatch.setattr(matrix.wheel_smoke, "python_executable", resolve)
    monkeypatch.setattr(matrix.wheel_smoke, "build_wheel", build)
    monkeypatch.setattr(matrix.wheel_smoke, "_locked_quri_requirements", locked_requirements)
    monkeypatch.setattr(matrix.wheel_smoke, "run_smoke", smoke)
    results = matrix.run_matrix(
        tmp_path,
        "python3.13",
        maturin="maturin",
        uv="/configured/uv",
        ty="ty",
        forward_python="python3.14",
    )
    assert [result["label"] for result in results] == [
        "python-lower",
        "python-current",
        "python-latest",
        "python-forward",
    ]
    assert calls == [
        ("resolve", "python3.13"),
        ("resolve", "python3.14"),
        ("build", paths["python3.13"]),
        (
            "smoke",
            paths["python3.13"],
            "python-lower",
            [
                "quri-parts-core==0.28.0",
                "quri-parts-circuit==0.28.0",
                "quri-parts-rust==0.28.0",
                "numpy<2.6",
            ],
        ),
        (
            "smoke",
            paths["python3.13"],
            "python-current",
            ["quri-parts-core==0.29.0", "numpy==2.5.0"],
        ),
        ("smoke", paths["python3.13"], "python-latest", ["numpy<2.6"]),
        ("build", paths["python3.14"]),
        ("smoke", paths["python3.14"], "python-forward", ["numpy<2.6"]),
    ]


def test_toolchain_checks_do_not_use_the_project_compiler(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RUSTUP_HOME", "/caller/rustup")
    monkeypatch.setenv("RUSTC", "/caller/rustc")
    monkeypatch.setenv("RUSTDOC", "/caller/rustdoc")
    monkeypatch.setenv("RUSTUP_TOOLCHAIN", "nightly")
    calls = []
    updates = []

    def run(command, **kwargs):
        if command[:3] == ["rustup", "toolchain", "install"]:
            assert command[3:] == ["stable", "--profile", "minimal", "--no-self-update"]
            assert kwargs["env"]["RUSTUP_HOME"] == str(tmp_path / "target/rustup-stable")
            updates.append(command)
            return rust_check.subprocess.CompletedProcess(command, 0, "", "")
        if command[-3:] == ["rustc", "--print", "sysroot"]:
            if command[3] == "stable":
                assert len(updates) == 1
            assert command[:3] == ["rustup", "run", "--install"]
            assert "RUSTC" not in kwargs["env"]
            assert "RUSTUP_TOOLCHAIN" not in kwargs["env"]
            return rust_check.subprocess.CompletedProcess(command, 0, f"/tools/{command[3]}\n", "")
        calls.append((command, kwargs))
        return rust_check.subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(rust_check.subprocess, "run", run)
    assert [result.status for result in rust_check.run_msrv_checks(tmp_path)] == ["ok", "ok"]
    assert not updates
    assert rust_check.run_latest_check(tmp_path).status == "ok"
    expected = [
        ("1.95.0", "msrv-test", ["test", "--locked", "-p", "qulomb-core", "--no-default-features"]),
        (
            "1.95.0",
            "msrv-check",
            ["check", "--locked", "--workspace", "--all-targets", "--no-default-features"],
        ),
        (
            "stable",
            "latest-all-features",
            ["check", "--locked", "--workspace", "--all-targets", "--all-features"],
        ),
    ]
    for (command, kwargs), (toolchain, target, args) in zip(calls, expected, strict=True):
        home = str(tmp_path / "target/rustup-stable") if toolchain == "stable" else "/caller/rustup"
        assert kwargs["env"]["RUSTUP_HOME"] == home
        assert command == ["rustup", "run", toolchain, "cargo", *args]
        assert kwargs["cwd"] == tmp_path
        assert kwargs["env"]["CARGO_TARGET_DIR"] == str(tmp_path / "target" / target)
        assert kwargs["env"]["RUSTC"] == f"/tools/{toolchain}/bin/rustc"
        assert kwargs["env"]["RUSTDOC"] == f"/tools/{toolchain}/bin/rustdoc"
        assert "RUSTUP_TOOLCHAIN" not in kwargs["env"]


def test_missing_stable_does_not_fall_back_to_the_project_pin(monkeypatch, tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return rust_check.subprocess.CompletedProcess(command, 1, "", "toolchain unavailable")

    monkeypatch.setattr(rust_check.subprocess, "run", run)
    result = rust_check.run_latest_check(tmp_path)
    assert result.status == "execerror"
    assert "toolchain unavailable" in result.output
    assert len(calls) == 1 and "cargo" not in calls[0]
