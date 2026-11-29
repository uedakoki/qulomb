"""Move only hash-checked, canonical GitHub build artifacts through a physical Mac."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.ci import release
from scripts.ci.release import require

MAC = tuple(target for target in release.TARGETS if target.startswith("macos"))
HOST_LIMIT = (
    b"CubeCL Metal backend requires Metal 3.0+. "
    b"Device 'Apple Paravirtual device' does not support Metal 3."
)


def run_for(source: dict[str, str], run_id: int, path: str, event: str, result: str) -> dict:
    """Fetch and match a completed canonical workflow run."""
    run = release.api(f"actions/runs/{run_id}")
    require(
        run["id"] == run_id
        and run["head_sha"] == source["source"]
        and run["head_branch"] == "main"
        and run["head_repository"]["full_name"] == source["repository"]
        and run["path"] == path
        and run["event"] == event
        and run["status"] == "completed"
        and run["conclusion"] == result,
        "run is not the exact completed canonical workflow/source",
    )
    return run


def artifact_for(source: dict[str, str], run_id: int, name: str) -> dict:
    """Resolve an exact unexpired artifact on the specified run."""
    artifacts = release.api(f"actions/runs/{run_id}/artifacts?name={name}")["artifacts"]
    matches = [artifact for artifact in artifacts if artifact["name"] == name]
    require(len(matches) == 1, "run must provide exactly one named artifact")
    artifact = matches[0]
    ref = artifact["workflow_run"]
    require(
        ref["id"] == run_id
        and ref["head_sha"] == source["source"]
        and ref["head_branch"] == "main"
        and artifact["expired"] is False
        and datetime.fromisoformat(artifact["expires_at"]) > datetime.now(UTC),
        "artifact run/source or expiration mismatch",
    )
    release.checked(artifact["digest"], r"sha256:[0-9a-f]{64}")
    return artifact


def verify_hosted_quality(source: dict[str, str], run_id: int) -> None:
    """Allow building inputs only for the measured VM GPU limitation, not a regression."""
    run = run_for(source, run_id, ".github/workflows/quality.yml", "push", "failure")
    attempt = run["run_attempt"]
    summary_name = f"qulomb-validation-summary-{run_id}-{attempt}"
    with release.verified_archive(
        artifact_for(source, run_id, summary_name), {f"{summary_name}.json"}
    ) as archive:
        summary = json.loads(archive.read(f"{summary_name}.json"))
    provenance = summary["provenance"]
    require(
        summary["target_sha"] == provenance["run_sha"] == source["source"]
        and provenance["repository"] == source["repository"]
        and provenance["run_id"] == str(run_id)
        and provenance["run_attempt"] == attempt
        and provenance["workflow"] == "quality"
        and provenance["event_name"] == "push"
        and summary["producer"]["status"] == "passed"
        and summary["aggregate"]["required_failures"] == ["backend:metal"],
        "only the exact hosted Metal failure can qualify",
    )
    name = f"qulomb-metal-evidence-{run_id}-{attempt}"
    metal = artifact_for(source, run_id, name)
    require(
        summary["backends"]["metal"]
        == {
            "required": True,
            "status": "failed",
            "reference": {
                "artifact_id": str(metal["id"]),
                "artifact_name": name,
                "target_sha": source["source"],
                "run_id": str(run_id),
                "run_attempt": attempt,
            },
        },
        "quality summary does not bind the exact Metal artifact",
    )
    record_name = f"qulomb-metal-evidence-{run_id}.json"
    log_name = f"qulomb-metal-test-metal-{run_id}.log"
    with release.verified_archive(metal, {record_name, log_name}) as archive:
        record = json.loads(archive.read(record_name))
        require(
            record["target_sha"] == source["source"]
            and record["run_id"] == str(run_id)
            and record["run_attempt"] == attempt
            and record["metal_build_exit_status"] == 0
            and record["status"] == record["result"] == "failed"
            and record["metal_doctor_exit_status"] == 0
            and record["metal_doctor_status"] == "unknown"
            and record["metal_test_exit_status"] == 1
            and record["metal_large_state_exit_status"] is None
            and record["python_metal_tests_exit_status"] is None
            and record["rust_metal_tests_exit_status"] is None
            and HOST_LIMIT in archive.read(log_name),
            "not the known pre-test Metal 3 VM limit",
        )


def prepared(current: dict[str, str], run_id: int) -> dict[str, str]:
    """Bind the current source and candidate to the maintainer's prepare run."""
    run = run_for(
        current, run_id, ".github/workflows/release-candidate.yml", "workflow_dispatch", "success"
    )
    login = current["repository"].split("/")[0]
    require(
        run["actor"]["login"] == run["triggering_actor"]["login"] == login,
        "candidate artifacts must be from the maintainer's run",
    )
    return {**current, "run_id": str(run_id), "run_attempt": str(run["run_attempt"])}


def get_input(origin: dict[str, str], target: str, directory: Path) -> dict:
    """Stage exactly one wheel and one JSON file from the matching prepare attempt."""
    mac = target in MAC
    run_id, attempt = origin["run_id"], origin["run_attempt"]
    kind = "built" if mac else "validated"
    wheel = release.filename(target, origin["version"])
    record = "toolchain.json" if mac else f"{target}.json"
    artifact = artifact_for(origin, int(run_id), f"{kind}-{target}-{run_id}-{attempt}")
    with release.verified_archive(artifact, {wheel, record}) as archive:
        for member in (wheel, record):
            (directory / member).write_bytes(archive.read(member))
    return {"id": artifact["id"], "digest": artifact["digest"]}


def collect(run_id: int) -> None:
    """Run the checked-out first-party tests on the physical Mac, then emit a receipt."""
    current = release.public_repo()
    require(
        release.git("rev-parse", "HEAD")
        == current["source"]
        == release.api("git/ref/heads/main")["object"]["sha"]
        and not release.git("status", "--porcelain", "--untracked-files=no"),
        "physical Mac must run the exact clean canonical source",
    )
    origin = prepared(current, run_id)
    receipt: dict[str, Any] = {
        "schema": 1,
        "origin": origin,
        "tree": release.git("rev-parse", "HEAD^{tree}"),
        "quality_run": os.environ.get("QUALITY_RUN", ""),
        "mac": {},
    }
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"}
    }
    clean_env |= {
        "GITHUB_RUN_ID": origin["run_id"],
        "GITHUB_RUN_ATTEMPT": origin["run_attempt"],
    }
    # Preserve the source-level checks that could not run on the hosted VM.
    if receipt["quality_run"]:
        for command in (
            ["just", "test-metal"],
            [
                "uv",
                "run",
                "--locked",
                "--no-sync",
                "cargo",
                "test",
                "-p",
                "qulomb-core",
                "--features",
                "metal",
                "--test",
                "metal_simulator",
                "metal_native_sample_counts_do_not_reject_statevectors_over_retired_state_size_cap",
                "--",
                "--ignored",
                "--exact",
                "--test-threads=1",
            ],
        ):
            subprocess.run(
                ["nix", "develop", "--command", *command], check=True, env=clean_env, stdout=2
            )
        receipt["source_metal"] = ["suite", "large-state"]
    with tempfile.TemporaryDirectory(prefix="qulomb-candidate-inputs-") as tmp:
        for target in MAC:
            directory = Path(tmp) / target
            directory.mkdir()
            artifact = get_input(origin, target, directory)
            version = target.removeprefix("macos-cp")
            python = f"{version[0]}.{version[1:]}"
            subprocess.run(
                [
                    "nix",
                    "develop",
                    "--command",
                    "uv",
                    "run",
                    "--no-project",
                    "--python",
                    python,
                    "--with",
                    "maturin==1.15.0",
                    "python",
                    "-m",
                    "scripts.ci.candidate_check",
                    str(directory),
                    str(directory / "validated"),
                ],
                check=True,
                env=clean_env | {"TARGET": target},
                stdout=2,
            )
            evidence = json.loads((directory / "validated" / f"{target}.json").read_text())
            release.validate_record(evidence, target, origin)
            receipt["mac"][target] = {"artifact": artifact, "record": evidence}
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))


def finalize(raw: str) -> None:
    """Bind the maintainer's receipt to GitHub's original build bytes and freeze."""
    require(0 < len(raw) < 50_000, "bounded physical Mac receipt required")
    receipt = json.loads(raw)
    current = release.public_repo()
    origin = receipt["origin"]
    run_id = int(release.checked(origin["run_id"], r"[1-9][0-9]*"))
    require(
        receipt["schema"] == 1
        and origin == prepared(current, run_id)
        and origin["run_id"] != current["run_id"]
        and receipt["tree"] == release.git("rev-parse", "HEAD^{tree}")
        and receipt["quality_run"] == os.environ.get("QUALITY_RUN", "")
        and set(receipt["mac"]) == set(MAC),
        "receipt source/tree/run/quality/targets mismatch",
    )
    if receipt["quality_run"]:
        require(
            receipt.get("source_metal") == ["suite", "large-state"],
            "physical Mac source Metal suite and large-state check required",
        )
    custody = {
        "origin": origin,
        "quality_run": receipt["quality_run"],
        "artifacts": {},
        "source_metal": receipt.get("source_metal", []),
    }
    with tempfile.TemporaryDirectory(prefix="qulomb-candidate-freeze-") as tmp:
        directory = Path(tmp)
        for target in release.TARGETS:
            artifact = get_input(origin, target, directory)
            custody["artifacts"][target] = artifact
            path = directory / f"{target}.json"
            if target in MAC:
                entry = receipt["mac"][target]
                require(artifact == entry["artifact"], "physical Mac artifact ID/digest mismatch")
                record = entry["record"]
                require(
                    record["toolchain"] == json.loads((directory / "toolchain.json").read_text()),
                    "physical Mac receipt builder evidence mismatch",
                )
                (directory / "toolchain.json").unlink()
            else:
                record = json.loads(path.read_text())
            release.validate_record(record, target, origin)
            wheel = directory / release.filename(target, current["version"])
            require(
                record["wheel"] == release.wheel_record(wheel, target, Path.cwd()),
                "original wheel does not match test evidence",
            )
            # Existing promotion expects the freeze run identity; retain the
            # independently verified prepare identity and artifact IDs in custody.
            path.write_text(json.dumps(record | {"identity": current}))
        release.freeze(directory, Path("frozen"), custody=custody)


def main() -> None:
    """Collect the Mac receipt or finalize using it as bounded data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "finalize"))
    parser.add_argument("--run", type=int)
    args = parser.parse_args()
    if args.command == "collect":
        require(args.run and args.run > 0, "prepare run ID required")
        collect(args.run)
    else:
        finalize(os.environ.get("MAC_RECEIPT", ""))


if __name__ == "__main__":
    main()
