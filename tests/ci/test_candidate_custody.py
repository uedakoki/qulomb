from __future__ import annotations

import io
import json
import zipfile

import pytest

from scripts.ci import candidate_custody as custody
from scripts.ci import release
from tests.ci.test_release_ci import identity, make_wheel  # noqa: F401


def archive(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        for name, data in files.items():
            zip_file.writestr(name, data)
    return zipfile.ZipFile(io.BytesIO(buffer.getvalue()))


@pytest.mark.parametrize(
    "defect",
    ["none", "other-gate", "other-gpu", "bad-run", "bad-build", "bad-doctor", "large-state"],
)
def test_quality_exception_requires_bound_hardware_limit(identity, monkeypatch, defect):  # noqa: F811
    run_id = 81
    name = "qulomb-metal-evidence-81-1"
    summary = {
        "target_sha": identity["source"],
        "provenance": {
            "run_sha": identity["source"],
            "repository": identity["repository"],
            "run_id": "81",
            "run_attempt": 1,
            "workflow": "quality",
            "event_name": "push",
        },
        "producer": {"status": "passed"},
        "aggregate": {"required_failures": ["backend:metal"]},
        "backends": {
            "metal": {
                "required": True,
                "status": "failed",
                "reference": {
                    "artifact_id": "102",
                    "artifact_name": name,
                    "target_sha": identity["source"],
                    "run_id": "81",
                    "run_attempt": 1,
                },
            },
        },
    }
    record = {
        "target_sha": identity["source"],
        "run_id": "81",
        "run_attempt": 1,
        "metal_build_exit_status": 0,
        "status": "failed",
        "result": "failed",
        "metal_doctor_exit_status": 0,
        "metal_doctor_status": "unknown",
        "metal_test_exit_status": 1,
        "metal_large_state_exit_status": None,
        "python_metal_tests_exit_status": None,
        "rust_metal_tests_exit_status": None,
    }
    if defect == "other-gate":
        summary["aggregate"]["required_failures"].append("rust")
    if defect == "bad-run":
        record["run_attempt"] = 2
    if defect == "bad-build":
        record["metal_build_exit_status"] = 1
    if defect == "bad-doctor":
        record["metal_doctor_exit_status"] = 1
    if defect == "large-state":
        record["metal_large_state_exit_status"] = 1
    files = {
        101: {"qulomb-validation-summary-81-1.json": json.dumps(summary)},
        102: {
            "qulomb-metal-evidence-81.json": json.dumps(record),
            "qulomb-metal-test-metal-81.log": (
                b"Graphics not available" if defect == "other-gpu" else custody.HOST_LIMIT
            ),
        },
    }
    monkeypatch.setattr(custody, "run_for", lambda *a: {"run_attempt": 1})
    monkeypatch.setattr(custody, "artifact_for", lambda i, r, n: {"id": 102 if n == name else 101})
    monkeypatch.setattr(release, "verified_archive", lambda a, e: archive(files[a["id"]]))
    if defect == "none":
        custody.verify_hosted_quality(identity, run_id)
    else:
        with pytest.raises(ValueError):
            custody.verify_hosted_quality(identity, run_id)


@pytest.mark.parametrize("quality_run", ["", "81"])
@pytest.mark.parametrize("defect", ["none", "digest", "wheel", "attempt", "mac", "tree", "suite"])
def test_finalize_binds_receipt_and_original_bytes(
    identity,  # noqa: F811
    monkeypatch,
    tmp_path,
    defect,
    quality_run,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUALITY_RUN", quality_run)
    monkeypatch.setattr(release, "public_repo", lambda: identity)
    monkeypatch.setattr(release, "git", lambda *a: "tree")
    origin = identity | {"run_id": "501"}
    monkeypatch.setattr(custody, "prepared", lambda i, r: origin.copy())
    for name in (*release.LEGAL, "Cargo.lock", "uv.lock"):
        (tmp_path / name).write_text("fixture")
    artifacts = {
        target: {"id": index, "digest": "sha256:" + "a" * 64}
        for index, target in enumerate(release.TARGETS, 111)
    }
    mac = {}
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
        "quality_run": quality_run,
        "source_metal": ["suite", "large-state"],
        "mac": mac,
    }
    first = mac["macos-cp312"]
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
    if defect != "none":
        with pytest.raises(ValueError):
            custody.finalize(json.dumps(receipt))
        assert not (tmp_path / "frozen").exists()
        return
    custody.finalize(json.dumps(receipt))
    frozen = tmp_path / "frozen"
    manifest = json.loads((frozen / "manifest.json").read_text())
    assert manifest["identity"] == identity
    assert manifest["custody"]["origin"] == origin
    assert manifest["custody"]["artifacts"] == artifacts
    assert {path.name for path in frozen.iterdir()} == {
        "manifest.json",
        *(release.filename(t, identity["version"]) for t in release.TARGETS),
    }
