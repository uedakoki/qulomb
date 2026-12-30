"""Validate and freeze the four initial wheels; never execute downloaded code."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.parser import Parser
from http.client import HTTPMessage
from pathlib import Path
from typing import Any, BinaryIO

VERSION = "0.1.0a5"
BASELINE = {
    "source": "e9e207b59d65bd7209be1b75043ced35e46ed3c1",
    "manifest_sha256": "3528850df57ab4885071a632f53af0a514446fea16864c5c0de6364d497a068d",
    "version": "0.1.0a4",
    "artifact_id": 18162483717,
}
METADATA_CHECKS = ("base", "uv-quri", "pip-quri")
# Digests cover the reviewed member names, modes and bytes, independent of compression.
PAYLOADS = {
    "macos-cp312": "0439b7487e3795eb4b4ddb73ee2af1cd56e0d76024da46f7c809801e092175b6",
    "macos-cp313": "dfb601f98b4f3c48c0a44f7c7bacedf2995ce2569db04e0f55338d48ef2657ac",
    "linux-cp312": "df5b3cf7a4b759c59378f01e0c580c6fb95e855b69439f55cdc819fe34d449b3",
    "linux-cp313": "18796be821fc426ea646fa19347a8b8f09c24c4dbe8d49df70603d384ad6e841",
}
PILLOW_VERSION = "13.0.0"
PILLOW_ADVISORY = "CVE-2026-137940"
PILLOW_DEADLINE = datetime(2027, 1, 1, 15, tzinfo=UTC)
MATRIX = "macos-arm64-linux-x86_64-cp312-cp313"
TARGETS = ("macos-cp312", "macos-cp313", "linux-cp312", "linux-cp313")
LINUX = tuple(target for target in TARGETS if target.startswith("linux"))
GPU_DEVICES = ("cuda", "vulkan")
LINUX_GLIBC = ("glibc-2.28", "glibc-2.34")
LEGAL = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt")
MANYLINUX = (
    "quay.io/pypa/manylinux_2_28_x86_64@sha256:"
    "39df0042d5cc900b085aa25a0659368b42a0006c54c474299b785b44c1b4ff82"
)


def require(condition: object, message: str) -> None:
    """Fail closed, including when Python assertions are disabled."""
    if not condition:
        raise ValueError(message)


def sha256(data: bytes) -> str:
    """Hash actual bytes, independently of the Actions archive digest."""
    return hashlib.sha256(data).hexdigest()


def checked(value: str, pattern: str) -> str:
    """Restrict dispatch inputs before using them in paths or API requests."""
    require(re.fullmatch(pattern, value), f"invalid input: {value!r}")
    return value


def inputs() -> dict[str, str]:
    """Read the bounded candidate identity from environment variables."""
    identity = {
        "source": checked(os.environ["SOURCE_SHA"], r"[0-9a-f]{40}"),
        "version": checked(os.environ["EXPECTED_VERSION"], re.escape(VERSION)),
        "candidate": checked(os.environ["CANDIDATE_ID"], r"[a-z0-9][a-z0-9-]{0,39}"),
        "matrix": os.environ["CANDIDATE_MATRIX"],
        "repository": checked(os.environ["GITHUB_REPOSITORY"], r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"),
        "run_id": checked(os.environ["GITHUB_RUN_ID"], r"[1-9][0-9]*"),
        "run_attempt": checked(os.environ["GITHUB_RUN_ATTEMPT"], r"[1-9][0-9]*"),
    }
    require(identity["matrix"] == MATRIX, "the complete four-wheel matrix is required")
    require(os.environ["GITHUB_REF"] == "refs/heads/main", "dispatch must use main")
    require(
        identity["repository"] == os.environ.get("RELEASE_REPOSITORY"),
        "launch repository binding is pending",
    )
    return identity


def api(path: str) -> dict[str, Any]:
    """Read GitHub metadata from the fixed public API, without write operations."""
    base = f"https://api.github.com/repos/{inputs()['repository']}"
    request = urllib.request.Request(
        f"{base}/{path}" if path else base,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def public_repo() -> dict[str, str]:
    """Block private repositories and a not-yet-configured public destination."""
    identity = inputs()
    repo = api("")
    require(
        repo["private"] is False and repo["full_name"] == identity["repository"],
        "public canonical repository required",
    )
    return identity


def git(*arguments: str) -> str:
    """Read the checked-out source without interpreting shell strings."""
    return subprocess.check_output(["git", *arguments], text=True).strip()


def preflight() -> None:
    """Require exact main and a successful quality run for the same push."""
    identity = public_repo()
    require(
        git("rev-parse", "HEAD")
        == identity["source"]
        == api("git/ref/heads/main")["object"]["sha"],
        "source must be current canonical main",
    )
    require(
        not git("status", "--porcelain", "--untracked-files=no"), "tracked source must be clean"
    )
    cargo = tomllib.loads(Path("Cargo.toml").read_text())
    python = tomllib.loads(Path("pyproject.toml").read_text())
    require(cargo["workspace"]["package"]["version"] == "0.1.0-alpha.5", "Cargo version mismatch")
    require(
        python["project"]["name"] == "qulomb" and python["project"]["dynamic"] == ["version"],
        "Python version must be owned by Cargo",
    )
    require(
        all(Path(name).is_file() for name in (*LEGAL, "Cargo.lock", "uv.lock")),
        "source inputs missing",
    )
    runs = api(
        f"actions/workflows/quality.yml/runs?head_sha={identity['source']}&event=push&status=success&per_page=100"
    )["workflow_runs"]
    require(
        any(
            run["head_sha"] == identity["source"]
            and run["head_branch"] == "main"
            and run["head_repository"]["full_name"] == identity["repository"]
            and run["event"] == "push"
            and run["status"] == "completed"
            and run["conclusion"] == "success"
            for run in runs
        ),
        "successful canonical main quality evidence required",
    )


def qualify_mac() -> dict[str, str]:
    """Measure the baseline used by the existing host-derived build recipe."""

    def read(*command: str) -> str:
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("SDKROOT", "DEVELOPER_DIR")
        }
        return subprocess.check_output(command, text=True, env=env).strip()

    record = {
        "os": read("/usr/bin/sw_vers", "-productVersion"),
        "arch": read("uname", "-m"),
        "sdk": read("/usr/bin/xcrun", "--show-sdk-version"),
        "compiler": read("/usr/bin/clang", "--version").splitlines()[0],
        "rust": read("rustc", "--version"),
        "maturin": read("maturin", "--version"),
        "uv": read("uv", "--version"),
        "python": sys.version,
    }
    require(
        re.fullmatch(r"27\.0(?:\.[0-9]+)?", record["os"])
        and record["sdk"] == "27.0"
        and record["arch"] == "arm64",
        "macOS 27.0.x / SDK 27.0 / arm64 qualification failed; no fallback",
    )
    require(
        record["rust"].startswith("rustc 1.99.1 ") and record["maturin"] == "maturin 1.16.0",
        "builder toolchain mismatch",
    )
    return record


def filename(target: str, version: str) -> str:
    """Return the only accepted filename for a target."""
    require(target in TARGETS, "unknown target")
    system, abi = target.split("-")
    platform = "macosx_27_0_arm64" if system == "macos" else "manylinux_2_28_x86_64"
    return f"qulomb-{version}-{abi}-{abi}-{platform}.whl"


def wheel_record(wheel: Path, target: str, root: Path) -> dict[str, Any]:
    """Inspect native/version/tag/legal bytes, without importing the wheel."""
    from tools.dependencies.wheel_privacy import inspect_wheel

    identity = inputs()
    require(
        wheel.name == filename(target, identity["version"]) and not wheel.is_symlink(),
        "wheel filename or symlink rejected",
    )
    require(wheel.stat().st_size <= 100_000_000, "wheel exceeds the default PyPI file size limit")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate wheel members")
        info = f"qulomb-{identity['version']}.dist-info"
        require(
            all(
                not name.startswith("/")
                and ".." not in Path(name).parts
                and "\\" not in name
                and name.startswith(("qulomb/", "qulomb_quri/", f"{info}/"))
                for name in names
            ),
            "wheel member outside runtime allowlist",
        )
        fields = Parser().parsestr(archive.read(f"{info}/METADATA").decode())
        require(
            fields["Name"] == "qulomb" and fields["Version"] == identity["version"],
            "wheel metadata mismatch",
        )
        tag = wheel.name.removeprefix(f"qulomb-{identity['version']}-").removesuffix(".whl")
        tags = Parser().parsestr(archive.read(f"{info}/WHEEL").decode()).get_all("Tag")
        require(tags == [tag], "wheel tag mismatch")
        require("qulomb/py.typed" in names, "typed marker missing")
        native = [
            name for name in names if name.startswith("qulomb/_native") and name.endswith(".so")
        ]
        require(len(native) == 1, "one native extension required")
        legal = {}
        for name in LEGAL:
            expected = (root / name).read_bytes()
            require(
                expected and archive.read(f"{info}/licenses/{name}") == expected,
                "packaged legal bytes differ from source",
            )
            legal[name] = sha256(expected)
    inspect_wheel(wheel, legal_root=root)
    return {
        "filename": wheel.name,
        "sha256": sha256(wheel.read_bytes()),
        "native_sha256": sha256(archive_bytes(wheel, native[0])),
        "legal": legal,
    }


def archive_bytes(wheel: Path, member: str) -> bytes:
    """Read a wheel member without extraction."""
    with zipfile.ZipFile(wheel) as archive:
        return archive.read(member)


def validate_dependency_versions(dependencies: object) -> None:
    """Require a package/version list independent of the installation location."""
    require(
        isinstance(dependencies, list)
        and dependencies
        and all(
            isinstance(item, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*==[0-9][A-Za-z0-9.!+_-]*", item)
            for item in dependencies
        ),
        "dependency evidence requires package names and versions",
    )


def validate_toolchain(toolchain: dict[str, Any], *, mac: bool) -> None:
    """Check builder qualification using only the measured public fields."""
    fields = {"compiler", "rust", "maturin", "python"}
    fields.update({"os", "sdk", "arch", "uv"} if mac else {"cargo", "image", "llvm"})
    require(set(toolchain) == fields, "unexpected toolchain evidence fields")
    require(
        all(
            isinstance(value, str) and re.fullmatch(r"[^/\\]+", value)
            for field, value in toolchain.items()
            if field != "image"
        ),
        "toolchain evidence must be independent of installation paths",
    )
    require(
        toolchain["rust"].startswith("rustc 1.99.1 ") and toolchain["maturin"] == "maturin 1.16.0",
        "toolchain evidence missing",
    )
    if mac:
        require(
            re.fullmatch(r"27\.0(?:\.[0-9]+)?", toolchain["os"])
            and toolchain["sdk"] == "27.0"
            and toolchain["arch"] == "arm64",
            "macOS builder baseline evidence missing",
        )
    else:
        require(
            toolchain["image"] == MANYLINUX
            and toolchain["llvm"] == "23.1.0"
            and toolchain["cargo"].startswith("cargo 1.99.1 "),
            "pinned manylinux builder evidence missing",
        )


def validate_record(record: dict[str, Any], target: str, identity: dict[str, str]) -> None:
    """Require complete test evidence bound to the exact wheel and run."""
    mac = target.startswith("macos")
    fields = {
        "identity",
        "target",
        "checks",
        "wheel",
        "toolchain",
        "python",
        "resolved_dependencies",
    }
    if mac:
        fields.add("metal")
    require(set(record) == fields, "unexpected test evidence fields")
    require(
        record["identity"] == identity and record["target"] == target,
        "test evidence identity mismatch",
    )
    require(
        record["checks"]
        == [
            "base",
            "quri",
            "types",
            "vqe",
            "noise",
            *(["metal"] if mac else ["driverless", *LINUX_GLIBC, "elf"]),
        ],
        "complete test evidence required",
    )
    wheel = record["wheel"]
    require(wheel["filename"] == filename(target, identity["version"]), "wheel filename mismatch")
    require(
        all(
            isinstance(wheel[field], str) and re.fullmatch(r"[0-9a-f]{64}", wheel[field])
            for field in ("sha256", "native_sha256")
        ),
        "invalid wheel digest in test evidence",
    )
    require(set(wheel["legal"]) == set(LEGAL), "legal evidence missing")
    require(
        isinstance(record["python"], str) and re.fullmatch(r"[^/\\]+", record["python"]),
        "Python evidence must be independent of installation paths",
    )
    validate_toolchain(record["toolchain"], mac=mac)
    dependencies = record["resolved_dependencies"]
    if mac:
        validate_dependency_versions(dependencies)
        metal = record["metal"]
        require(
            set(metal) == {"wheel_sha256", "base", "quri"}
            and all(set(metal[name]) == {"device", "qulomb"} for name in ("base", "quri")),
            "Metal evidence requires only the bound wheel hash, device and version",
        )
        require(metal["wheel_sha256"] == wheel["sha256"], "Metal wheel hash mismatch")
        require(
            all(
                metal[name]["device"] == "metal" and metal[name]["qulomb"] == identity["version"]
                for name in ("base", "quri")
            ),
            "actual same-wheel Metal evidence missing",
        )
    else:
        require(
            isinstance(dependencies, dict) and set(dependencies) == set(LINUX_GLIBC),
            "dependency evidence required for both glibc consumers",
        )
        for versions in dependencies.values():
            validate_dependency_versions(versions)


def gpu_evidence(digest: str) -> dict[str, Any]:
    """Describe the complete set of GPU checks for a single wheel."""
    return {
        "wheel_sha256": digest,
        **{
            device: {precision: ["statevector", "quri"] for precision in ("f32", "f64")}
            for device in GPU_DEVICES
        },
    }


def payload_digest(wheel: Path) -> str:
    """Bind every uncompressed file including METADATA, RECORD and legal files."""
    with zipfile.ZipFile(wheel) as archive:
        members = [
            (item.filename, item.external_attr, sha256(archive.read(item)))
            for item in archive.infolist()
        ]
    return sha256(json.dumps(members, separators=(",", ":")).encode())


def check_payload(wheel: Path, target: str) -> None:
    """Reject any unreviewed content or version in the metadata-only path."""
    require(
        VERSION == "0.1.0a5" and payload_digest(wheel) == PAYLOADS[target],
        "unreviewed metadata-only wheel",
    )


def validate_candidate_record(
    record: dict[str, Any], target: str, identity: dict[str, str], custody: dict[str, Any]
) -> None:
    """Distinguish newly executed consumer checks from historical GPU evidence."""
    if "metadata_only" not in custody:
        validate_record(record, target, identity)
        return
    require(
        custody == {"metadata_only": BASELINE}
        and identity["version"] == "0.1.0a5"
        and set(record) == {"wheel", "identity", "target", "checks", "resolved_dependencies"}
        and record["identity"] == identity
        and record["target"] == target
        and record["wheel"]["filename"] == filename(target, VERSION)
        and record["checks"] == list(METADATA_CHECKS)
        and set(record["resolved_dependencies"]) == set(METADATA_CHECKS),
        "invalid metadata-only evidence",
    )
    for mode, versions in record["resolved_dependencies"].items():
        validate_dependency_versions(versions)
        require(f"qulomb=={VERSION}" in versions, "wrong installed version")
        if mode != "base":
            require(any(v.startswith("quri-parts-core==") for v in versions), "missing QURI")


def validate_custody(
    custody: dict[str, Any], records: dict[str, Any], identity: dict[str, str]
) -> None:
    """Bind each GPU result to the original prepare run, artifact and wheel."""
    if "metadata_only" in custody:
        require(
            custody == {"metadata_only": BASELINE}
            and set(records) == set(TARGETS)
            and identity["version"] == "0.1.0a5",
            "invalid metadata-only custody",
        )
        return
    require(
        set(custody) == {"origin", "artifacts", "source_metal", "linux_gpu"}
        and custody["source_metal"] == ["suite", "large-state"],
        "complete GPU custody required",
    )
    origin = custody["origin"]
    require(
        origin == identity | {"run_id": origin["run_id"], "run_attempt": origin["run_attempt"]}
        and origin["run_id"] != identity["run_id"],
        "prepare identity mismatch",
    )
    for field in ("run_id", "run_attempt"):
        checked(origin[field], r"[1-9][0-9]*")
    artifacts = custody["artifacts"]
    require(set(artifacts) == set(TARGETS), "complete prepare artifacts required")
    for artifact in artifacts.values():
        require(
            set(artifact) == {"id", "digest"}
            and type(artifact["id"]) is int
            and artifact["id"] > 0,
            "invalid prepare artifact ID",
        )
        checked(artifact["digest"], r"sha256:[0-9a-f]{64}")
    gpu = custody["linux_gpu"]
    require(set(gpu) == set(LINUX), "both Linux GPU receipts required")
    for target in LINUX:
        require(
            gpu[target] == gpu_evidence(records[target]["wheel"]["sha256"]),
            "Linux GPU checks or wheel hash mismatch",
        )


def freeze(directory: Path, output: Path, *, custody: dict[str, Any]) -> None:
    """Freeze four validated wheels for up to 30 days, bounded by the audit deadline."""
    identity = inputs()
    records = {}
    expected = set()
    for target in TARGETS:
        wheel = directory / filename(target, identity["version"])
        evidence = directory / f"{target}.json"
        record = json.loads(evidence.read_text())
        validate_candidate_record(record, target, identity, custody)
        if "metadata_only" in custody:
            check_payload(wheel, target)
        require(
            record["wheel"] == wheel_record(wheel, target, Path.cwd()),
            "test evidence wheel hash mismatch",
        )
        records[target] = record
        expected.update((wheel.name, evidence.name))
    require({item.name for item in directory.iterdir()} == expected, "unexpected candidate files")
    locks = {name: Path(name).read_bytes() for name in ("Cargo.lock", "uv.lock")}
    packages = tomllib.loads(locks["uv.lock"].decode())["package"]
    now = datetime.now(UTC)
    expires = now + timedelta(days=30)
    if any(p["name"].lower() == "pillow" and p["version"] == PILLOW_VERSION for p in packages):
        require(now < PILLOW_DEADLINE, f"Pillow {PILLOW_ADVISORY} exception expired")
        expires = min(expires, PILLOW_DEADLINE)
    manifest = {
        "schema": 1,
        "identity": identity,
        "tree": git("rev-parse", "HEAD^{tree}"),
        "locks": {name: sha256(data) for name, data in locks.items()},
        "created_at": now.isoformat(),
        "expires_at": expires.isoformat(),
        "wheels": records,
    }
    validate_custody(custody, records, identity)
    manifest["custody"] = custody
    output.mkdir()
    for target in TARGETS:
        name = filename(target, identity["version"])
        shutil.copyfile(directory / name, output / name)
    require(expires > datetime.now(UTC), "manifest expired during freeze")
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(f"manifest_sha256={sha256((output / 'manifest.json').read_bytes())}")


def candidate_metadata(
    run: dict[str, Any],
    artifact: dict[str, Any],
    identity: dict[str, str],
    run_id: int,
    attempt: int,
    artifact_id: int,
) -> None:
    """Reject PR/other workflow artifacts, reruns, expiration and identity drift."""
    require(
        run["id"] == run_id
        and run["run_attempt"] == attempt
        and run["conclusion"] == "success"
        and run["status"] == "completed",
        "candidate run/attempt not successful",
    )
    require(
        run["event"] == "workflow_dispatch"
        and run["path"] == ".github/workflows/release-candidate.yml"
        and run["head_branch"] == "main"
        and run["head_sha"] == identity["source"]
        and run["head_repository"]["full_name"] == identity["repository"],
        "candidate workflow/source mismatch",
    )
    require(
        artifact["id"] == artifact_id
        and artifact["name"] == f"candidate-{identity['candidate']}-{run_id}-{attempt}"
        and artifact["workflow_run"]["id"] == run_id
        and artifact["workflow_run"]["head_sha"] == identity["source"],
        "artifact identity mismatch",
    )
    require(
        artifact["expired"] is False
        and datetime.fromisoformat(artifact["expires_at"].replace("Z", "+00:00"))
        > datetime.now(UTC),
        "candidate expired",
    )
    checked(artifact["digest"], r"sha256:[0-9a-f]{64}")


def promote(output: Path) -> None:
    """Validate exact metadata/archive/manifest/wheel bytes before publication."""
    identity = public_repo()
    require(
        os.environ.get("RELEASE_APPROVED_MANIFEST_SHA256") == os.environ["MANIFEST_SHA256"],
        "owner approval for this manifest is absent",
    )
    require(
        os.environ.get("PYPI_PUBLISHER_READY") == identity["repository"],
        "Trusted Publisher binding is pending",
    )
    protection = api("environments/pypi")["protection_rules"]
    require(
        any(rule["type"] == "required_reviewers" and rule.get("reviewers") for rule in protection),
        "pypi environment reviewer approval is required",
    )
    tag = api(f"git/ref/tags/v{identity['version']}")["object"]
    if tag["type"] == "tag":
        tag = api(f"git/tags/{tag['sha']}")["object"]
    require(
        tag["type"] == "commit" and tag["sha"] == identity["source"], "release tag/source mismatch"
    )
    run_id, attempt, artifact_id = (
        int(checked(os.environ[name], r"[1-9][0-9]*"))
        for name in ("CANDIDATE_RUN_ID", "CANDIDATE_RUN_ATTEMPT", "CANDIDATE_ARTIFACT_ID")
    )
    run = api(f"actions/runs/{run_id}")
    artifact = api(f"actions/artifacts/{artifact_id}")
    candidate_metadata(run, artifact, identity, run_id, attempt, artifact_id)
    expected = {"manifest.json", *(filename(target, identity["version"]) for target in TARGETS)}
    with verified_archive(artifact, expected) as archive:
        manifest_bytes = archive.read("manifest.json")
        require(
            sha256(manifest_bytes) == checked(os.environ["MANIFEST_SHA256"], r"[0-9a-f]{64}"),
            "manifest digest mismatch",
        )
        manifest = json.loads(manifest_bytes)
        candidate_identity = {**identity, "run_id": str(run_id), "run_attempt": str(attempt)}
        require(
            manifest["schema"] == 1
            and manifest["identity"] == candidate_identity
            and set(manifest["wheels"]) == set(TARGETS),
            "manifest identity/matrix mismatch",
        )
        expires = datetime.fromisoformat(manifest["expires_at"])
        require(expires > datetime.now(UTC), "manifest expired")
        source_tree = api(f"git/commits/{identity['source']}")["tree"]["sha"]
        require(manifest["tree"] == source_tree, "manifest tree mismatch")
        validate_custody(manifest.get("custody", {}), manifest["wheels"], candidate_identity)
        require(not output.exists(), "publish directory already exists")
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staged = Path(temporary) / "wheels"
            staged.mkdir()
            for target in TARGETS:
                name = filename(target, identity["version"])
                record = manifest["wheels"][target]
                validate_candidate_record(record, target, candidate_identity, manifest["custody"])
                content = archive.read(name)
                require(sha256(content) == record["wheel"]["sha256"], "wheel digest mismatch")
                (staged / name).write_bytes(content)
                if "metadata_only" in manifest["custody"]:
                    check_payload(staged / name, target)
            require(expires > datetime.now(UTC), "manifest expired")
            staged.rename(output)


@contextmanager
def verified_archive(artifact: dict[str, Any], expected: set[str]) -> Iterator[zipfile.ZipFile]:
    """Read an immutable artifact as bounded data, never extract arbitrary members."""
    identity = inputs()
    artifact_id = checked(str(artifact["id"]), r"[1-9][0-9]*")
    # Only this fixed API endpoint receives the token; urllib strips it on the
    # cross-host signed archive redirect used by GitHub (handled explicitly).
    request = urllib.request.Request(
        f"https://api.github.com/repos/{identity['repository']}/actions/artifacts/{artifact_id}/zip",
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
    )
    opener = urllib.request.build_opener(NoAuthRedirect())
    with opener.open(request, timeout=30) as response:
        data = response.read(256 * 1024 * 1024 + 1)
    require(
        len(data) <= 256 * 1024 * 1024 and f"sha256:{sha256(data)}" == artifact["digest"],
        "archive size/digest mismatch",
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        require(
            len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected,
            "archive allowlist mismatch",
        )
        require(
            sum(item.file_size for item in archive.infolist()) <= 256 * 1024 * 1024,
            "expanded archive too large",
        )
        yield archive


class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward GitHub credentials to archive storage."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: BinaryIO,
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Follow only HTTPS redirects, removing the API credential."""
        require(newurl.startswith("https://"), "insecure archive redirect")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Authorization")
        return redirected


def main() -> None:
    """Use fixed subcommands and directories, never dispatch-supplied paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "qualify-mac", "promote"))
    args = parser.parse_args()
    if args.command == "preflight":
        preflight()
    elif args.command == "qualify-mac":
        Path("toolchain.json").write_text(json.dumps(qualify_mac(), sort_keys=True))
    else:
        promote(Path("publish-wheels"))


if __name__ == "__main__":
    main()
