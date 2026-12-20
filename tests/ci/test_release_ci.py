from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import traceback
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci import candidate_check, release
from tests.ci.test_wheel_privacy import write_record

ROOT = Path(__file__).parents[2]


@pytest.fixture
def identity(monkeypatch):
    env = {
        "SOURCE_SHA": "a" * 40,
        "EXPECTED_VERSION": "0.1.0a3",
        "CANDIDATE_ID": "fixture",
        "CANDIDATE_MATRIX": release.MATRIX,
        "GITHUB_REPOSITORY": "example/qulomb",
        "RELEASE_REPOSITORY": "example/qulomb",
        "GITHUB_RUN_ID": "500",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_REF": "refs/heads/main",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return release.inputs()


def make_wheel(
    root, target, *, version="0.1.0a3", extra=None, native=b"fixture bytes; not executed"
):
    name = release.filename(target, "0.1.0a3")
    wheel = root / name
    info = "qulomb-0.1.0a3.dist-info"
    tag = name.removeprefix("qulomb-0.1.0a3-").removesuffix(".whl")
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("qulomb/_native.so", native)
        archive.writestr("qulomb/py.typed", "")
        archive.writestr(f"{info}/METADATA", f"Name: qulomb\nVersion: {version}\n")
        archive.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nTag: {tag}\n")
        for name in release.LEGAL:
            archive.writestr(f"{info}/licenses/{name}", (root / name).read_bytes())
        if extra:
            archive.writestr(extra, "rejected")
        write_record(archive, info)
    return wheel


@pytest.mark.parametrize(
    "key,value",
    [
        ("SOURCE_SHA", "main"),
        ("SOURCE_SHA", "a" * 40 + ";touch /tmp/x"),
        ("CANDIDATE_ID", "../../x"),
        ("CANDIDATE_ID", "$(echo x)"),
        ("EXPECTED_VERSION", "0.1.0"),
        ("EXPECTED_VERSION", "0.1.0a2"),
        ("CANDIDATE_MATRIX", "linux-cp313"),
        ("GITHUB_REF", "refs/heads/topic"),
        ("RELEASE_REPOSITORY", ""),
    ],
)
def test_dispatch_inputs_fail_closed(identity, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        release.inputs()


@pytest.mark.parametrize("path", ["", "git/ref/heads/main", "actions/runs?per_page=1"])
def test_api_uses_canonical_repo_url(identity, monkeypatch, path):
    monkeypatch.setenv("GH_TOKEN", "test-token")

    def capture(request, *, timeout):
        base = "https://api.github.com/repos/" + identity["repository"]
        assert request.full_url == (f"{base}/{path}" if path else base)
        assert request.get_header("Authorization") == "Bearer test-token"
        assert timeout == 30
        return io.StringIO('{"ok": true}')

    monkeypatch.setattr(release.urllib.request, "urlopen", capture)
    assert release.api(path) == {"ok": True}


def test_private_repository_is_rejected(identity, monkeypatch):
    monkeypatch.setattr(
        release, "api", lambda _: {"private": True, "full_name": identity["repository"]}
    )
    with pytest.raises(ValueError, match="public canonical"):
        release.public_repo()


@pytest.mark.parametrize(
    "extra", ["../bad", "qulomb/../bad", "scripts/publish.py", "qulomb/evil\\file"]
)
def test_wheel_paths_are_data_only(identity, tmp_path, extra):
    for name in release.LEGAL:
        (tmp_path / name).write_text("legal bytes")
    wheel = make_wheel(tmp_path, "macos-cp312", extra=extra)
    with pytest.raises(ValueError, match="allowlist"):
        release.wheel_record(wheel, "macos-cp312", tmp_path)


def test_metadata_legal_and_native_hashes(identity, tmp_path):
    for name in release.LEGAL:
        (tmp_path / name).write_text("legal bytes")
    wheel = make_wheel(tmp_path, "linux-cp313")
    record = release.wheel_record(wheel, "linux-cp313", tmp_path)
    assert record["sha256"] == release.sha256(wheel.read_bytes())
    assert record["native_sha256"] == release.sha256(b"fixture bytes; not executed")
    (tmp_path / "NOTICE").write_text("changed legal bytes")
    with pytest.raises(ValueError, match="legal bytes"):
        release.wheel_record(wheel, "linux-cp313", tmp_path)
    wheel = make_wheel(tmp_path, "linux-cp313", version="0.1.0")
    with pytest.raises(ValueError, match="metadata"):
        release.wheel_record(wheel, "linux-cp313", tmp_path)


@pytest.mark.parametrize("target", release.TARGETS)
def test_candidate_rejects_private_native_before_consumers(identity, monkeypatch, tmp_path, target):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TARGET", target)
    built = tmp_path / "built"
    built.mkdir()
    for name in release.LEGAL:
        (tmp_path / name).write_text("legal bytes\n")
        (built / name).write_bytes((tmp_path / name).read_bytes())
    wheel = make_wheel(built, target, native=b"\0/nix/store/private-rust/sysroot\0")
    original = wheel.read_bytes()
    calls = []
    monkeypatch.setattr(candidate_check.wheel_smoke, "run_smoke", lambda *a, **k: calls.append(a))
    with pytest.raises(ValueError, match="private build path"):
        candidate_check.main()
    assert not calls
    assert not (tmp_path / "validated").exists()
    assert wheel.read_bytes() == original


@pytest.fixture
def candidate(identity, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(release, "git", lambda *args: "b" * 40)
    for name in (*release.LEGAL, "Cargo.lock", "uv.lock"):
        (tmp_path / name).write_text(f"fixture {name}")
    validated = tmp_path / "validated"
    validated.mkdir()
    for name in release.LEGAL:
        (validated / name).write_bytes((tmp_path / name).read_bytes())
    for target in release.TARGETS:
        mac = target.startswith("macos")
        wheel = make_wheel(validated, target)
        checks = [
            "base",
            "quri",
            "types",
            "vqe",
            "noise",
            *(["metal"] if mac else ["glibc-2.28", "glibc-2.34", "elf"]),
        ]
        record = {
            "identity": identity,
            "target": target,
            "checks": checks,
            "wheel": release.wheel_record(wheel, target, tmp_path),
            "toolchain": {
                "compiler": "Apple clang version 21.0.0" if mac else "gcc (GCC) 14.2.1",
                "rust": "rustc 1.99.1 (fixture)",
                "maturin": "maturin 1.16.0",
                "python": "3.13.13",
                **(
                    {"os": "27.0", "sdk": "27.0", "arch": "arm64", "uv": "uv 0.11.14"}
                    if mac
                    else {"cargo": "cargo 1.99.1 (fixture)", "image": release.MANYLINUX}
                ),
            },
            "python": "3.13.13",
            "resolved_dependencies": (
                ["numpy==2.4.4"]
                if mac
                else {"glibc-2.28": ["numpy==2.4.4"], "glibc-2.34": ["numpy==2.4.4"]}
            ),
        }
        if mac:
            record["metal"] = {
                "wheel_sha256": record["wheel"]["sha256"],
                "base": {"device": "metal", "qulomb": "0.1.0a3"},
                "quri": {"device": "metal", "qulomb": "0.1.0a3"},
            }
        (validated / f"{target}.json").write_text(json.dumps(record))
    for name in release.LEGAL:
        (validated / name).unlink()
    return validated


def test_freeze_exact_bytes_and_matrix(candidate, tmp_path):
    release.freeze(candidate, tmp_path / "frozen")
    manifest = json.loads((tmp_path / "frozen/manifest.json").read_text())
    assert set(manifest["wheels"]) == set(release.TARGETS)
    assert len(list((tmp_path / "frozen").iterdir())) == 5
    for target in release.TARGETS:
        name = release.filename(target, "0.1.0a3")
        assert (candidate / name).read_bytes() == (tmp_path / "frozen" / name).read_bytes()


@pytest.mark.parametrize("defect", ["missing", "changed", "extra", "no-metal", "wrong-attempt"])
def test_freeze_rejects_incomplete_or_mutated_evidence(candidate, tmp_path, defect):
    wheel = candidate / release.filename("macos-cp312", "0.1.0a3")
    evidence = candidate / "macos-cp312.json"
    if defect == "missing":
        wheel.unlink()
    elif defect == "changed":
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("qulomb/changed.py", "changed")
    elif defect == "extra":
        (candidate / "arbitrary.sh").write_text("exit 0")
    else:
        record = json.loads(evidence.read_text())
        if defect == "no-metal":
            record["checks"].remove("metal")
        else:
            record["identity"]["run_attempt"] = "2"
        evidence.write_text(json.dumps(record))
    with pytest.raises((ValueError, FileNotFoundError)):
        release.freeze(candidate, tmp_path / "frozen")


@pytest.mark.parametrize(
    "target, field",
    [
        ("macos-cp312", "resolved_dependencies"),
        ("linux-cp313", "resolved_dependencies"),
        ("macos-cp313", "metal"),
        ("macos-cp312", "toolchain"),
    ],
)
def test_freeze_rejects_private_evidence_without_echoing(candidate, tmp_path, target, field):
    evidence = candidate / f"{target}.json"
    record = json.loads(evidence.read_text())
    private_path = "/Users/fixture/private-build"
    if field == "resolved_dependencies":
        versions = record[field]
        if target.startswith("linux"):
            versions = versions["glibc-2.34"]
        versions.append(f"qulomb @ file://{private_path}/qulomb.whl")
    elif field == "metal":
        record[field]["base"]["native_path"] = private_path
    else:
        record[field]["compiler"] += f"\nInstalledDir: {private_path}"
    evidence.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="evidence") as error:
        release.freeze(candidate, tmp_path / "frozen")
    assert private_path not in str(error.value)
    assert not (tmp_path / "frozen").exists()


def test_macos_compiler_evidence_excludes_installed_directory(monkeypatch):
    compiler_version = "Apple clang version 21.0.0 (clang-2100.0.0.0)"
    commands = {
        ("/usr/bin/sw_vers", "-productVersion"): "27.0",
        ("uname", "-m"): "arm64",
        ("/usr/bin/xcrun", "--show-sdk-version"): "27.0",
        ("/usr/bin/clang", "--version"): (
            f"{compiler_version}\nTarget: arm64-apple-darwin\nInstalledDir: /Users/fixture/bin"
        ),
        ("rustc", "--version"): "rustc 1.99.1 (fixture)",
        ("maturin", "--version"): "maturin 1.16.0",
        ("uv", "--version"): "uv 0.11.14",
    }
    monkeypatch.setattr(
        release.subprocess, "check_output", lambda command, **kwargs: commands[command]
    )

    assert release.qualify_mac()["compiler"] == compiler_version


@pytest.fixture
def promotion(candidate, tmp_path, monkeypatch, identity):
    release.freeze(candidate, tmp_path / "frozen")
    manifest = (tmp_path / "frozen/manifest.json").read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for item in (tmp_path / "frozen").iterdir():
            archive.writestr(item.name, item.read_bytes())
    data = buffer.getvalue()
    for key, value in {
        "CANDIDATE_RUN_ID": "500",
        "CANDIDATE_RUN_ATTEMPT": "1",
        "CANDIDATE_ARTIFACT_ID": "700",
        "MANIFEST_SHA256": release.sha256(manifest),
        "RELEASE_APPROVED_MANIFEST_SHA256": release.sha256(manifest),
        "PYPI_PUBLISHER_READY": identity["repository"],
        "GH_TOKEN": "fixture-token",
    }.items():
        monkeypatch.setenv(key, value)
    run = {
        "id": 500,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        "event": "workflow_dispatch",
        "path": ".github/workflows/release-candidate.yml",
        "head_branch": "main",
        "head_sha": identity["source"],
        "head_repository": {"full_name": identity["repository"]},
    }
    artifact = {
        "id": 700,
        "name": "candidate-fixture-500-1",
        "workflow_run": {"id": 500, "head_sha": identity["source"]},
        "expired": False,
        "expires_at": (datetime.now(UTC) + timedelta(days=30)).isoformat(),
        "digest": "sha256:" + release.sha256(data),
    }
    responses = {
        "": {"private": False, "full_name": identity["repository"]},
        "environments/pypi": {
            "protection_rules": [{"type": "required_reviewers", "reviewers": [{"id": 1}]}]
        },
        "git/ref/tags/v0.1.0a3": {"object": {"type": "commit", "sha": identity["source"]}},
        "actions/runs/500": run,
        "actions/artifacts/700": artifact,
        f"git/commits/{identity['source']}": {"tree": {"sha": "b" * 40}},
    }
    responses["_archive"] = data
    monkeypatch.setattr(release, "api", responses.__getitem__)

    class Opener:
        def open(self, request, timeout):
            assert request.full_url.endswith("/actions/artifacts/700/zip")
            return io.BytesIO(responses["_archive"])

    monkeypatch.setattr(release.urllib.request, "build_opener", lambda _: Opener())
    return responses


def test_promotion_only_stages_identical_wheel_bytes(promotion, tmp_path):
    release.promote(tmp_path / "publish")
    assert len(list((tmp_path / "publish").iterdir())) == 4
    for wheel in (tmp_path / "publish").iterdir():
        assert wheel.read_bytes() == (tmp_path / "frozen" / wheel.name).read_bytes()


@pytest.mark.parametrize(
    "defect",
    [
        "private",
        "no-approval",
        "no-protection",
        "pr-run",
        "other-workflow",
        "attempt",
        "artifact-id",
        "artifact-name",
        "expired",
        "digest",
        "manifest-digest",
        "tag",
        "tree",
    ],
)
def test_promotion_rejects_untrusted_metadata(promotion, tmp_path, monkeypatch, defect):
    if defect == "private":
        promotion[""]["private"] = True
    elif defect == "no-approval":
        monkeypatch.delenv("RELEASE_APPROVED_MANIFEST_SHA256")
    elif defect == "no-protection":
        promotion["environments/pypi"]["protection_rules"] = []
    elif defect in ("pr-run", "other-workflow", "attempt"):
        key, value = {
            "pr-run": ("event", "pull_request"),
            "other-workflow": ("path", "quality.yml"),
            "attempt": ("run_attempt", 2),
        }[defect]
        promotion["actions/runs/500"][key] = value
    elif defect in ("artifact-id", "artifact-name", "expired", "digest"):
        key, value = {
            "artifact-id": ("id", 701),
            "artifact-name": ("name", "candidate-fixture-latest"),
            "expired": ("expired", True),
            "digest": ("digest", "sha256:" + "0" * 64),
        }[defect]
        promotion["actions/artifacts/700"][key] = value
    elif defect == "manifest-digest":
        monkeypatch.setenv("MANIFEST_SHA256", "0" * 64)
        monkeypatch.setenv("RELEASE_APPROVED_MANIFEST_SHA256", "0" * 64)
    elif defect == "tag":
        promotion["git/ref/tags/v0.1.0a3"]["object"]["sha"] = "c" * 40
    else:
        promotion["git/commits/" + "a" * 40]["tree"]["sha"] = "c" * 40
    with pytest.raises(ValueError):
        release.promote(tmp_path / "publish")


def test_archive_redirect_does_not_forward_credentials():
    request = release.urllib.request.Request(
        "https://api.github.com/archive", headers={"Authorization": "Bearer fixture"}
    )
    redirect = release.NoAuthRedirect().redirect_request(
        request, None, 302, "Found", {}, "https://storage.example/archive"
    )
    assert not redirect.has_header("Authorization")
    with pytest.raises(ValueError):
        release.NoAuthRedirect().redirect_request(
            request, None, 302, "Found", {}, "http://storage.example/archive"
        )


def test_mac_qualification_accepts_os_patch_and_rejects_new_baseline(monkeypatch):
    outputs = {
        "/usr/bin/sw_vers": "27.0",
        "uname": "arm64",
        "/usr/bin/xcrun": "27.0",
        "/usr/bin/clang": "Apple clang",
        "rustc": "rustc 1.99.1 (fixture)",
        "maturin": "maturin 1.16.0",
        "uv": "uv 0.11.14",
    }
    monkeypatch.setattr(
        release.subprocess, "check_output", lambda command, **kwargs: outputs[command[0]]
    )
    assert release.qualify_mac()["arch"] == "arm64"
    outputs["/usr/bin/sw_vers"] = "27.0.1"
    assert release.qualify_mac()["os"] == "27.0.1"
    outputs["/usr/bin/sw_vers"] = "27.1"
    with pytest.raises(ValueError, match="qualification"):
        release.qualify_mac()


@pytest.mark.parametrize("os_patch", ["27.0", "27.0.1"])
def test_freeze_accepts_recorded_os_patch(candidate, tmp_path, os_patch):
    for target in ("macos-cp312", "macos-cp313"):
        path = candidate / f"{target}.json"
        record = json.loads(path.read_text())
        record["toolchain"]["os"] = os_patch
        path.write_text(json.dumps(record))
    release.freeze(candidate, tmp_path / "frozen")
    assert (tmp_path / "frozen/manifest.json").is_file()


@pytest.mark.parametrize(
    "field,value", [("os", "27.1"), ("sdk", "27.1"), ("rust", "rustc 1.94.1 (old)")]
)
def test_freeze_rejects_unqualified_builder(candidate, tmp_path, field, value):
    path = candidate / "macos-cp312.json"
    record = json.loads(path.read_text())
    record["toolchain"][field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="evidence"):
        release.freeze(candidate, tmp_path / "frozen")


def test_candidate_consumer_metal_failure_produces_no_evidence(
    identity, candidate, monkeypatch, tmp_path
):
    monkeypatch.setenv("TARGET", "macos-cp312")
    built = tmp_path / "built"
    built.mkdir()
    (built / release.filename("macos-cp312", "0.1.0a3")).write_bytes(
        (candidate / release.filename("macos-cp312", "0.1.0a3")).read_bytes()
    )
    toolchain = json.loads((candidate / "macos-cp312.json").read_text())["toolchain"]
    (built / "toolchain.json").write_text(json.dumps(toolchain))
    monkeypatch.setattr(release, "qualify_mac", lambda: {})

    def failed_smoke(*args, **kwargs):
        assert kwargs["require_metal"] and kwargs["deny_nix"] and kwargs["only_binary"]
        raise RuntimeError("Metal unavailable")

    monkeypatch.setattr(candidate_check.wheel_smoke, "run_smoke", failed_smoke)
    before = (candidate / "macos-cp312.json").read_bytes()
    with pytest.raises(RuntimeError, match="Metal unavailable"):
        candidate_check.main()
    assert (candidate / "macos-cp312.json").read_bytes() == before


@pytest.mark.parametrize(
    "operation,returncode",
    [
        ("base wheel install", 17),
        ("QURI wheel install", 17),
        ("example wheel install", 17),
        ("base cpu probe", 23),
        ("QURI metal probe", 23),
        ("VQE metal probe", 23),
        ("noise probe", 23),
        ("base cpu probe", 0),
        ("noise probe", 0),
    ],
)
def test_candidate_hides_consumer_output_when_validation_fails(
    identity, candidate, monkeypatch, tmp_path, capsys, operation, returncode
):
    target = "macos-cp312"
    monkeypatch.setenv("TARGET", target)
    work = tmp_path / "consumer"
    built = work / "built"
    built.mkdir(parents=True)
    for name in release.LEGAL:
        (work / name).write_bytes((tmp_path / name).read_bytes())
    wheel = built / release.filename(target, identity["version"])
    wheel.write_bytes((candidate / wheel.name).read_bytes())
    toolchain = json.loads((candidate / f"{target}.json").read_text())["toolchain"]
    (built / "toolchain.json").write_text(json.dumps(toolchain))
    examples = work / "examples"
    examples.mkdir()
    (examples / "quri_estimator_helpers.py").write_text("def run_vqe(**kwargs):\n    return {}\n")
    (examples / "quri_density_matrix.py").write_text("def main():\n    pass\n")
    monkeypatch.chdir(work)
    monkeypatch.setattr(release, "qualify_mac", lambda: {})
    smoke = candidate_check.wheel_smoke
    monkeypatch.setattr(smoke.sys, "platform", "darwin")
    monkeypatch.setattr(smoke, "_assert_wheel_contents", lambda _: "qulomb-0.1.0a3.dist-info")
    private_path = "/Users/fixture/private-build"
    wheel_url = wheel.as_uri()
    steps = {"base": "base", "quri": "QURI", "venv": "example"}

    def run(command, *, capture_output, check, **kwargs):
        step = None
        stdout = wheel_url
        stderr = private_path
        if command[:2] == ["uv", "venv"]:
            python = Path(command[-1]) / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
        elif command[1:2] == ["-c"]:
            stdout = "3.13.13" if "platform" in command[-1] else str(work)
        elif command[:3] == ["uv", "pip", "install"]:
            venv = Path(command[command.index("--python") + 1]).parents[1].name
            step = f"{steps[venv]} wheel install"
        elif "-I" in command:
            index = command.index("-I")
            venv = Path(command[index - 1]).parents[1].name
            device = command[-1]
            if venv == "venv":
                source = Path(command[index + 1]).read_text()
                step = f"VQE {device} probe" if "run_vqe(" in source else "noise probe"
            else:
                step = f"{steps[venv]} {device} probe"
            if step != operation:
                stdout += "\n" + json.dumps(
                    {
                        "device": device,
                        "qulomb": identity["version"],
                        "quri_parts_core": "0.28.0",
                        "quri_parts_circuit": "0.28.0",
                        "quri_parts_rust": "0.28.0",
                        "native_path": private_path,
                    }
                )
        status = returncode if step == operation else 0
        if not capture_output:
            print(stdout)
            print(stderr, file=sys.stderr)
            stdout = stderr = None
        if status and check:
            raise subprocess.CalledProcessError(status, command, output=stdout, stderr=stderr)
        return subprocess.CompletedProcess(command, status, stdout, stderr)

    monkeypatch.setattr(smoke.subprocess, "run", run)
    with pytest.raises(SystemExit) as raised:
        candidate_check.main()
    expected = (
        f"{operation} failed (exit status {returncode})"
        if returncode
        else f"{operation} returned invalid output (exit status 0)"
    )
    assert raised.value.code == expected
    output = capsys.readouterr()
    traceback_text = "".join(traceback.format_exception(raised.value))
    for text in (output.out, output.err, traceback_text):
        assert private_path not in text
        assert wheel_url not in text
        assert str(work) not in text
    assert not (work / "validated").exists()


@pytest.mark.parametrize("target", release.TARGETS)
def test_candidate_uses_supported_precision_and_writes_path_free_evidence(
    identity, candidate, monkeypatch, tmp_path, target
):
    monkeypatch.setenv("TARGET", target)
    monkeypatch.setenv("CONSUMER_GLIBC", "glibc-2.28")
    built = tmp_path / "built"
    built.mkdir()
    wheel_name = release.filename(target, identity["version"])
    (built / wheel_name).write_bytes((candidate / wheel_name).read_bytes())
    toolchain = json.loads((candidate / f"{target}.json").read_text())["toolchain"]
    (built / "toolchain.json").write_text(json.dumps(toolchain))
    examples = tmp_path / "examples"
    examples.mkdir()
    # Preserve the real helper's F64 default without importing native dependencies.
    (examples / "quri_estimator_helpers.py").write_text(
        "def run_vqe(device='cpu', precision='f64', *, iterations=8, measured_runs=3):\n"
        "    return record_vqe(device, precision, iterations, measured_runs)\n"
    )
    (examples / "quri_density_matrix.py").write_text("def main():\n    pass\n")
    monkeypatch.setattr(release, "qualify_mac", lambda: {})
    devices = ("cpu", "metal") if target.startswith("macos") else ("cpu",)
    private_path = "/Users/fixture/private-build"
    outcomes = [
        {"device": device, "qulomb": identity["version"], "native_path": private_path}
        for device in devices
    ]
    smoke = {
        "qulomb": identity["version"],
        "base": outcomes,
        "quri": outcomes,
    }
    monkeypatch.setattr(candidate_check.wheel_smoke, "run_smoke", lambda *a, **k: smoke)
    monkeypatch.setattr(
        candidate_check.wheel_smoke, "_create_venv", lambda *a, **k: Path("fixture-python")
    )
    monkeypatch.setattr(candidate_check.wheel_smoke, "_pip_check", lambda *a, **k: None)

    def run(command, **kwargs):
        if command[:3] == ("uv", "pip", "install"):
            assert "--quiet" in command
            return
        assert command[:5] == ("uv", "pip", "list", "--format", "json")
        return SimpleNamespace(
            stdout=json.dumps(
                [{"name": "numpy", "version": "2.4.4", "editable_project_location": private_path}]
            )
        )

    monkeypatch.setattr(candidate_check.wheel_smoke, "_run", run)
    calls = []

    def record_vqe(device, precision, iterations, measured_runs):
        calls.append((device, precision, iterations, measured_runs))
        assert precision == ("f32" if device == "metal" else "f64")
        return {"device": device, "precision": precision}

    def probe(python, code, *, project_root, cwd, device="cpu", deny_nix=False, public_step=None):
        monkeypatch.setattr(sys, "argv", [str(python), str(project_root), device])
        # Execute the generated call against the fixture helper, never a native wheel.
        exec(code, {"record_vqe": record_vqe})

    monkeypatch.setattr(candidate_check.wheel_smoke, "_probe", probe)
    candidate_check.main()
    assert calls == [("cpu", "f64", 2, 1)] + (
        [("metal", "f32", 2, 1)] if "metal" in devices else []
    )
    evidence_json = (candidate / f"{target}.json").read_text()
    evidence = json.loads(evidence_json)
    assert private_path not in evidence_json
    assert evidence["resolved_dependencies"] == ["numpy==2.4.4"]
    if "metal" in devices:
        assert evidence["metal"] == {
            "base": {"device": "metal", "qulomb": identity["version"]},
            "quri": {"device": "metal", "qulomb": identity["version"]},
            "wheel_sha256": evidence["wheel"]["sha256"],
        }


def test_workflow_security_boundaries():
    quality = (ROOT / ".github/workflows/quality.yml").read_text()
    candidate = (ROOT / ".github/workflows/release-candidate.yml").read_text()
    promotion = (ROOT / ".github/workflows/release.yml").read_text()
    periodic = (ROOT / ".github/workflows/periodic.yml").read_text()
    for text in (quality, candidate, promotion, periodic):
        assert "!github.event.repository.private" in text
        checkout_steps = [
            step
            for step in re.split(r"(?m)^      - ", text)
            if step.startswith("uses: actions/checkout@")
        ]
        assert checkout_steps
        for step in checkout_steps:
            assert re.findall(r"(?m)^          persist-credentials: (.+)$", step) == ["false"]
        assert "pull_request_target:" not in text
        assert "runs-on: self-hosted" not in text
    assert "id-token:" not in quality + candidate + periodic
    assert promotion.count("id-token: write") == 1
    assert "environment:\n      name: pypi" in promotion
    assert "name: release-candidate\n\non:\n  workflow_dispatch:" in candidate
    assert "name: release\n\non:\n  workflow_dispatch:" in promotion
    publisher = promotion.split("  publish:\n")[1]
    assert "candidate_check" not in publisher and "maturin" not in publisher
    assert "skip-existing: false" in publisher


@pytest.mark.parametrize(
    "defect",
    [
        "extra-file",
        "missing-wheel",
        "changed-wheel",
        "missing-metal",
        "metal-hash",
        "cpu-fallback",
        "expired-manifest",
        "matrix",
        "version",
    ],
)
def test_promotion_rejects_changed_archive_and_evidence(promotion, tmp_path, monkeypatch, defect):
    with zipfile.ZipFile(io.BytesIO(promotion["_archive"])) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    name = release.filename("macos-cp312", "0.1.0a3")
    manifest = json.loads(members["manifest.json"])
    record = manifest["wheels"]["macos-cp312"]
    if defect == "extra-file":
        members["../publish.sh"] = b"never execute"
    elif defect == "missing-wheel":
        del members[name]
    elif defect == "changed-wheel":
        members[name] += b"changed"
    elif defect == "missing-metal":
        record["checks"].remove("metal")
    elif defect == "metal-hash":
        record["metal"]["wheel_sha256"] = "0" * 64
    elif defect == "cpu-fallback":
        record["metal"]["base"]["device"] = "cpu"
    elif defect == "expired-manifest":
        manifest["expires_at"] = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    elif defect == "matrix":
        del manifest["wheels"]["linux-cp313"]
    else:
        manifest["identity"]["version"] = "0.1.0"
    members["manifest.json"] = json.dumps(manifest).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    promotion["_archive"] = buffer.getvalue()
    promotion["actions/artifacts/700"]["digest"] = "sha256:" + release.sha256(buffer.getvalue())
    monkeypatch.setenv("MANIFEST_SHA256", release.sha256(members["manifest.json"]))
    monkeypatch.setenv("RELEASE_APPROVED_MANIFEST_SHA256", release.sha256(members["manifest.json"]))
    with pytest.raises(ValueError):
        release.promote(tmp_path / "publish")


def test_preflight_requires_exact_source_and_successful_main_quality(
    identity, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QUALITY_RUN", raising=False)
    for name in (*release.LEGAL, "Cargo.lock", "uv.lock"):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "Cargo.toml").write_text('[workspace.package]\nversion = "0.1.0-alpha.3"\n')
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "qulomb"\ndynamic = ["version"]\n')
    dirty = False
    monkeypatch.setattr(
        release,
        "git",
        lambda *args: ("dirty" if dirty else "") if args[0] == "status" else identity["source"],
    )
    runs = [
        {
            "head_sha": identity["source"],
            "head_branch": "main",
            "head_repository": {"full_name": identity["repository"]},
            "conclusion": "success",
        }
    ]
    responses = {
        "": {"private": False, "full_name": identity["repository"]},
        "git/ref/heads/main": {"object": {"sha": identity["source"]}},
    }
    monkeypatch.setattr(
        release,
        "api",
        lambda path: (
            {"workflow_runs": runs} if path.startswith("actions/workflows/") else responses[path]
        ),
    )
    release.preflight()
    runs.clear()
    with pytest.raises(ValueError, match="quality evidence"):
        release.preflight()
    responses["git/ref/heads/main"]["object"]["sha"] = "c" * 40
    with pytest.raises(ValueError, match="current canonical main"):
        release.preflight()
    responses["git/ref/heads/main"]["object"]["sha"] = identity["source"]
    dirty = True
    with pytest.raises(ValueError, match="clean"):
        release.preflight()
