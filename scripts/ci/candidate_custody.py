"""Move only hash-checked, canonical GitHub build artifacts through physical GPU hosts."""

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


def run_for(source: dict[str, str], run_id: int) -> dict:
    """Fetch and match a completed canonical workflow run."""
    run = release.api(f"actions/runs/{run_id}")
    require(
        run["id"] == run_id
        and run["head_sha"] == source["source"]
        and run["head_branch"] == "main"
        and run["head_repository"]["full_name"] == source["repository"]
        and run["path"] == ".github/workflows/release-candidate.yml"
        and run["event"] == "workflow_dispatch"
        and run["status"] == "completed"
        and run["conclusion"] == "success",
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


def prepared(current: dict[str, str], run_id: int) -> dict[str, str]:
    """Bind the current source and candidate to the maintainer's prepare run."""
    run = run_for(current, run_id)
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


def collect(run_id: int, platform: str = "mac") -> None:
    """Collect GPU evidence from a clean checkout of the canonical prepare source."""
    current = release.public_repo()
    require(
        release.git("rev-parse", "HEAD")
        == current["source"]
        == release.api("git/ref/heads/main")["object"]["sha"]
        and not release.git("status", "--porcelain", "--untracked-files=no"),
        "GPU host must run the exact clean canonical source",
    )
    origin = prepared(current, run_id)
    receipt: dict[str, Any] = {
        "schema": 1,
        "origin": origin,
        "tree": release.git("rev-parse", "HEAD^{tree}"),
    }
    if platform == "mac":
        receipt.update(collect_mac(origin))
    else:
        require(platform == "linux", "unknown GPU platform")
        receipt["linux"] = collect_linux(origin)
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))


def collect_linux(origin: dict[str, str]) -> dict:
    """Run the published GPU paths on each validated Linux wheel."""
    from scripts.ci import linux_gpu_probe

    evidence = {}
    with tempfile.TemporaryDirectory(prefix="qulomb-linux-inputs-") as tmp:
        for target in release.LINUX:
            directory = Path(tmp) / target
            directory.mkdir()
            artifact = get_input(origin, target, directory)
            record = json.loads((directory / f"{target}.json").read_text())
            release.validate_record(record, target, origin)
            wheel = directory / release.filename(target, origin["version"])
            require(
                record["wheel"] == release.wheel_record(wheel, target, Path.cwd()),
                "Linux wheel differs from hosted validation",
            )
            probe = linux_gpu_probe.run(wheel)
            require(
                probe == release.gpu_evidence(record["wheel"]["sha256"]),
                "incomplete Linux GPU evidence",
            )
            evidence[target] = {"artifact": artifact, "probe": probe}
    return evidence


def collect_mac(origin: dict[str, str]) -> dict:
    """Run the source Metal checks and the installed Mac wheel consumers."""
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"}
    }
    clean_env |= {
        "GITHUB_RUN_ID": origin["run_id"],
        "GITHUB_RUN_ATTEMPT": origin["run_attempt"],
    }
    # Hosted builds do not exercise the GPU. Require both checks for every candidate.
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
    records = {}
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
                    "--managed-python",
                    "--python",
                    python,
                    "--with",
                    "maturin==1.16.0",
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
            records[target] = {"artifact": artifact, "record": evidence}
    return {"mac": records, "source_metal": ["suite", "large-state"]}


def finalize(raw: str, linux_raw: str) -> None:
    """Bind both GPU receipts to the original build bytes and freeze."""
    require(
        0 < len(raw) < 50_000 and 0 < len(linux_raw) < 50_000,
        "bounded Mac and Linux GPU receipts required",
    )
    receipt = json.loads(raw)
    linux = json.loads(linux_raw)
    require(
        isinstance(receipt, dict)
        and isinstance(linux, dict)
        and isinstance(receipt.get("origin"), dict)
        and isinstance(receipt.get("mac"), dict)
        and isinstance(linux.get("linux"), dict),
        "Mac and Linux GPU receipt objects required",
    )
    current = release.public_repo()
    origin = receipt["origin"]
    run_id = int(release.checked(origin["run_id"], r"[1-9][0-9]*"))
    common = {"schema": 1, "origin": origin, "tree": release.git("rev-parse", "HEAD^{tree}")}
    require(
        origin == prepared(current, run_id)
        and origin["run_id"] != current["run_id"]
        and receipt == common | {"mac": receipt["mac"], "source_metal": ["suite", "large-state"]}
        and linux == common | {"linux": linux["linux"]}
        and set(receipt["mac"]) == set(MAC)
        and set(linux["linux"]) == set(release.LINUX),
        "GPU receipt source/tree/run/attempt/targets or Metal suite mismatch",
    )
    custody = {
        "origin": origin,
        "artifacts": {},
        "source_metal": receipt["source_metal"],
        "linux_gpu": {},
    }
    with tempfile.TemporaryDirectory(prefix="qulomb-candidate-freeze-") as tmp:
        directory = Path(tmp)
        for target in release.TARGETS:
            artifact = get_input(origin, target, directory)
            custody["artifacts"][target] = artifact
            path = directory / f"{target}.json"
            if target in MAC:
                entry = receipt["mac"][target]
                require(set(entry) == {"artifact", "record"}, "unexpected Mac receipt fields")
                require(artifact == entry["artifact"], "physical Mac artifact ID/digest mismatch")
                record = entry["record"]
                require(
                    record["toolchain"] == json.loads((directory / "toolchain.json").read_text()),
                    "physical Mac receipt builder evidence mismatch",
                )
                (directory / "toolchain.json").unlink()
            else:
                entry = linux["linux"][target]
                require(set(entry) == {"artifact", "probe"}, "unexpected Linux receipt fields")
                require(artifact == entry["artifact"], "Linux artifact ID/digest mismatch")
                record = json.loads(path.read_text())
                custody["linux_gpu"][target] = entry["probe"]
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
    """Collect a physical GPU receipt or finalize using both as bounded data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "finalize"))
    parser.add_argument("--run", type=int)
    parser.add_argument("--platform", choices=("mac", "linux"), default="mac")
    args = parser.parse_args()
    if args.command == "collect":
        require(args.run and args.run > 0, "prepare run ID required")
        collect(args.run, args.platform)
    else:
        finalize(os.environ.get("MAC_RECEIPT", ""), os.environ.get("LINUX_RECEIPT", ""))


if __name__ == "__main__":
    main()
