from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.ci import candidate_custody as custody
from scripts.ci import linux_gpu_probe, release
from tests.ci.test_release_ci import candidate, identity, make_wheel  # noqa: F401


def archive(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        for name, data in files.items():
            zip_file.writestr(name, data)
    return zipfile.ZipFile(io.BytesIO(buffer.getvalue()))


@pytest.mark.parametrize(
    "defect",
    [
        "none",
        "digest",
        "wheel",
        "attempt",
        "mac",
        "tree",
        "suite",
        "missing-linux",
        "missing-target",
        "extra-target",
        "linux-source",
        "linux-attempt",
        "linux-tree",
        "linux-artifact",
        "linux-digest",
        "linux-wheel",
        "linux-swap",
        "missing-cuda",
        "missing-vulkan",
        "failed-quri",
        "missing-f64",
        "extra-fields",
    ],
)
def test_finalize_binds_receipt_and_original_bytes(
    identity,  # noqa: F811
    monkeypatch,
    tmp_path,
    defect,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(release, "public_repo", lambda: identity)
    monkeypatch.setattr(release, "git", lambda *a: "tree")
    origin = identity | {"run_id": "501"}
    monkeypatch.setattr(custody, "prepared", lambda i, r: origin.copy())
    for name in (*release.LEGAL, "Cargo.lock"):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "numpy"\nversion = "2.4.4"\n')
    artifacts = {
        target: {"id": index, "digest": "sha256:" + "a" * 64}
        for index, target in enumerate(release.TARGETS, 111)
    }
    mac = {}
    linux = {}
    for target in release.TARGETS:
        wheel = make_wheel(tmp_path, target)
        record = {
            "identity": origin.copy(),
            "toolchain": {"fixture": True},
            "wheel": release.wheel_record(wheel, target, tmp_path),
        }
        if target in custody.MAC:
            mac[target] = {"artifact": artifacts[target].copy(), "record": record}
        else:
            (tmp_path / f"{target}.json").write_text(json.dumps(record))
            linux[target] = {
                "artifact": artifacts[target].copy(),
                "probe": release.gpu_evidence(record["wheel"]["sha256"]),
            }

    def stage(i, target, path):
        name = release.filename(target, identity["version"])
        (path / name).write_bytes((tmp_path / name).read_bytes())
        if target in custody.MAC:
            (path / "toolchain.json").write_text('{"fixture": true}')
        else:
            (path / f"{target}.json").write_bytes((tmp_path / f"{target}.json").read_bytes())
        return artifacts[target]

    def validate(record, target, i):
        assert record["identity"] == i

    monkeypatch.setattr(custody, "get_input", stage)
    monkeypatch.setattr(release, "validate_record", validate)
    receipt = {
        "schema": 1,
        "origin": origin.copy(),
        "tree": "tree",
        "source_metal": ["suite", "large-state"],
        "mac": mac,
    }
    linux_receipt = {"schema": 1, "origin": origin.copy(), "tree": "tree", "linux": linux}
    first = mac["macos-cp312"]
    gpu = linux["linux-cp313"]
    if defect == "digest":
        first["artifact"]["digest"] = "sha256:" + "b" * 64
    if defect == "wheel":
        first["record"]["wheel"]["sha256"] = "b" * 64
    if defect == "attempt":
        receipt["origin"]["run_attempt"] = "2"
    if defect == "mac":
        del mac["macos-cp313"]
    if defect == "tree":
        receipt["tree"] = "other"
    if defect == "suite":
        receipt["source_metal"] = []
    if defect == "missing-target":
        del linux["linux-cp312"]
    if defect == "extra-target":
        linux["linux-cp314"] = gpu
    if defect == "linux-source":
        linux_receipt["origin"]["source"] = "b" * 40
    if defect == "linux-attempt":
        linux_receipt["origin"]["run_attempt"] = "2"
    if defect == "linux-tree":
        linux_receipt["tree"] = "other"
    if defect == "linux-artifact":
        gpu["artifact"]["id"] += 1
    if defect == "linux-digest":
        gpu["artifact"]["digest"] = "sha256:" + "b" * 64
    if defect == "linux-wheel":
        gpu["probe"]["wheel_sha256"] = "b" * 64
    if defect == "linux-swap":
        gpu["probe"] = linux["linux-cp312"]["probe"]
    if defect == "missing-cuda":
        del gpu["probe"]["cuda"]
    if defect == "missing-vulkan":
        del gpu["probe"]["vulkan"]
    if defect == "failed-quri":
        gpu["probe"]["cuda"]["f32"] = ["statevector", "quri-failed"]
    if defect == "missing-f64":
        del gpu["probe"]["vulkan"]["f64"]
    if defect == "extra-fields":
        gpu["probe"]["extra"] = "unexpected"
    linux_raw = "" if defect == "missing-linux" else json.dumps(linux_receipt)
    if defect != "none":
        with pytest.raises(ValueError):
            custody.finalize(json.dumps(receipt), linux_raw)
        assert not (tmp_path / "frozen").exists()
        return
    custody.finalize(json.dumps(receipt), linux_raw)
    frozen = tmp_path / "frozen"
    manifest = json.loads((frozen / "manifest.json").read_text())
    assert manifest["identity"] == identity
    assert manifest["custody"]["origin"] == origin
    assert manifest["custody"]["artifacts"] == artifacts
    assert manifest["custody"]["linux_gpu"] == {
        target: entry["probe"] for target, entry in linux.items()
    }
    assert {path.name for path in frozen.iterdir()} == {
        "manifest.json",
        *(release.filename(t, identity["version"]) for t in release.TARGETS),
    }


@pytest.mark.parametrize("defect", ["none", "wrong-attempt", "wrong-wheel", "wrong-run", "failed"])
def test_collect_linux_uses_validated_wheels_only(
    candidate,  # noqa: F811
    identity,  # noqa: F811
    monkeypatch,
    capsys,
    defect,
):
    origin = identity | {"run_id": "501", "run_attempt": "2"}
    run = {
        "id": 501,
        "run_attempt": 2,
        "head_sha": identity["source"],
        "head_branch": "main",
        "head_repository": {"full_name": identity["repository"]},
        "path": ".github/workflows/release-candidate.yml",
        "event": "workflow_dispatch",
        "status": "completed",
        "conclusion": "success",
        "actor": {"login": "example"},
        "triggering_actor": {"login": "example"},
    }
    responses = {
        "git/ref/heads/main": {"object": {"sha": identity["source"]}},
        "actions/runs/501": run,
    }
    archives = {}
    for number, target in enumerate(release.LINUX, 1):
        wheel = candidate / release.filename(target, identity["version"])
        record = json.loads((candidate / f"{target}.json").read_text())
        record["identity"] = origin
        if defect == "wrong-attempt" and number == 1:
            record["identity"] = origin | {"run_attempt": "1"}
        content = wheel.read_bytes()
        if defect == "wrong-wheel" and number == 1:
            content += b"changed"
        name = f"validated-{target}-501-2"
        archives[number] = {wheel.name: content, f"{target}.json": json.dumps(record)}
        artifact = {
            "id": number,
            "name": name,
            "digest": "sha256:" + "a" * 64,
            "workflow_run": {
                "id": 502 if defect == "wrong-run" else 501,
                "head_sha": identity["source"],
                "head_branch": "main",
            },
            "expired": False,
            "expires_at": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
        }
        responses[f"actions/runs/501/artifacts?name={name}"] = {"artifacts": [artifact]}
    monkeypatch.setattr(release, "public_repo", lambda: identity)
    monkeypatch.setattr(release, "api", responses.__getitem__)
    monkeypatch.setattr(
        release,
        "git",
        lambda *args: (
            ""
            if args[0] == "status"
            else {"HEAD": identity["source"], "HEAD^{tree}": "tree"}[args[-1]]
        ),
    )
    monkeypatch.setattr(release, "verified_archive", lambda a, e: archive(archives[a["id"]]))
    tested = []

    def probe(wheel):
        tested.append(wheel.name)
        if defect == "failed" and len(tested) == 2:
            raise subprocess.CalledProcessError(1, "vulkan")
        return release.gpu_evidence(release.sha256(wheel.read_bytes()))

    monkeypatch.setattr(linux_gpu_probe, "run", probe)
    if defect != "none":
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            custody.collect(501, "linux")
        assert capsys.readouterr().out == ""
        assert len(tested) == (2 if defect == "failed" else 0)
        return
    custody.collect(501, "linux")
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["origin"] == origin
    assert receipt["tree"] == "tree"
    assert tested == [release.filename(target, identity["version"]) for target in release.LINUX]
    for number, target in enumerate(release.LINUX, 1):
        entry = receipt["linux"][target]
        assert entry["artifact"]["id"] == number
        assert entry["probe"]["wheel_sha256"] == release.sha256(
            (candidate / tested[number - 1]).read_bytes()
        )


def test_mac_consumers_use_managed_interpreters_outside_nix(monkeypatch):
    tested = {}

    def execute(command, *, check, env, stdout):
        if "scripts.ci.candidate_check" not in command:
            return
        assert "--managed-python" in command
        target = env["TARGET"]
        tested[target] = command[command.index("--python") + 1]
        output = Path(command[-1])
        output.mkdir()
        (output / f"{target}.json").write_text("{}")

    monkeypatch.setattr(subprocess, "run", execute)
    monkeypatch.setattr(custody, "get_input", Mock(return_value={}))
    monkeypatch.setattr(release, "validate_record", Mock())
    custody.collect_mac({"run_id": "501", "run_attempt": "1"})
    assert tested == {"macos-cp312": "3.12", "macos-cp313": "3.13"}


@pytest.mark.parametrize("device", ["cuda", "vulkan", None])
def test_offline_probe_reports_only_complete_success(
    candidate,  # noqa: F811
    monkeypatch,
    device,
):
    wheel = candidate / release.filename("linux-cp312", release.VERSION)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("QULOMB_VULKAN_ADAPTER", "fixture")
    monkeypatch.setenv("GH_TOKEN", "fixture")
    devices = []

    def execute(command, *, cwd, env, check, stdout):
        assert check and stdout == 2
        assert "GH_TOKEN" not in env
        if command[0] == "uv":
            assert "--offline" in command and "--no-python-downloads" in command
            if "venv" in command:
                assert "3.12" in command
            else:
                assert f"{wheel}[quri]" in command
        else:
            assert "-I" in command and str(wheel) in command
            devices.append(command[-1])
            if devices[-1] == device:
                raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", execute)
    if device:
        with pytest.raises(subprocess.CalledProcessError):
            linux_gpu_probe.run(wheel)
        return
    result = linux_gpu_probe.run(wheel)
    assert devices == ["cuda", "vulkan"]
    assert result["wheel_sha256"] == release.sha256(wheel.read_bytes())
    for backend in devices:
        assert result[backend] == {
            "f32": ["statevector", "quri"],
            "f64": ["statevector", "quri"],
        }


@pytest.mark.parametrize("defect", ["none", "state", "precision", "estimate", "installed-bytes"])
def test_installed_probe_checks_amplitudes_and_expectation(tmp_path, monkeypatch, defect):
    import numpy as np

    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheel = tmp_path / f"qulomb-0.1.0a5-{abi}-{abi}-manylinux_2_28_x86_64.whl"
    runtime, adapter = Mock(), Mock()
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, module in (("qulomb", runtime), ("qulomb_quri", adapter)):
            path = tmp_path / name / "__init__.py"
            path.parent.mkdir()
            path.write_bytes(b"installed")
            archive.writestr(f"{name}/__init__.py", b"installed")
            module.__name__ = name
            module.__file__ = str(path)
            monkeypatch.setitem(sys.modules, name, module)
    if defect == "installed-bytes":
        path.write_bytes(b"changed")
    amplitude = 2**-0.5
    values = [amplitude, 0, 0, amplitude if defect != "state" else -amplitude]
    simulator = runtime.Simulator.return_value
    simulator.run.return_value.to_numpy.side_effect = [
        np.array(values, dtype=np.complex64),
        np.array(values, dtype=np.complex64 if defect == "precision" else np.complex128),
    ]
    estimator = adapter.create_vector_estimator.return_value
    estimator.return_value.value = 1.0 if defect != "estimate" else -1.0
    if defect != "none":
        with pytest.raises((ValueError, AssertionError)):
            linux_gpu_probe.check(wheel, "vulkan")
        return
    linux_gpu_probe.check(wheel, "vulkan")
    for factory in (runtime.Simulator, adapter.create_vector_estimator):
        assert [call.kwargs for call in factory.call_args_list] == [
            {"device": "vulkan", "precision": "f32"},
            {"device": "vulkan", "precision": "f64"},
        ]
    assert [str(call.args[0]) for call in estimator.call_args_list] == ["X0 X1", "X0 X1"]
