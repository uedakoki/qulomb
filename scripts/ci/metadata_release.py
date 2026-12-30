"""Repackage a GPU-tested release without recompiling or altering its runtime."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from scripts.ci import release
from scripts.ci.release import require, sha256

# Reviewed changes to version and quri only. Any other input needs a full build.
INPUTS = {
    "Cargo.lock": "c7e8993574b9439d69d87e00fd2c155cf280b62422229e48a72b7abaac4cd017",
    "Cargo.toml": "01be6095761db743b0af0d5e8dd3054195c2573c0a99431a475d8a73ad25cca7",
    "pyproject.toml": "0170143cfe6d46a8345a75529622972d8428b2f206804bdf470d5e75b83a7632",
    "uv.lock": "a332cbb83f79cf892286c3c5420188511cde523293012b6aa40646fd79b7dda7",
}
BASE = "0.1.0a4"
ARTIFACT = 18162483717
DIGEST = "sha256:d5f939fdf15f724bc0935920300aa856ca66534e3c318cf58344e36456cd019e"


def check_source() -> None:
    """Reject changed build or runtime inputs even when a file was renamed."""
    source = release.BASELINE["source"]
    require(release.git("merge-base", source, "HEAD") == source, "unrelated release source")
    changed = release.git("diff", "--no-renames", "--name-only", "-z", source, "HEAD")
    for path in changed.rstrip("\0").split("\0"):
        require(
            path in INPUTS
            or path
            in {
                "README.md",
                "README.ja.md",
                "CONTRIBUTING.md",
                "CONTRIBUTING.ja.md",
                "justfile",
                "tools/dependencies/wheel_smoke.py",
            }
            or path.startswith(("docs/", "tests/", ".github/workflows/", "scripts/ci/")),
            f"full release required: {path}",
        )
    for name, digest in INPUTS.items():
        require(sha256(Path(name).read_bytes()) == digest, f"unreviewed input: {name}")


def metadata(old: bytes) -> bytes:
    """Apply the reviewed dependency change and refresh the package description."""
    header, sep, _ = old.partition(b"\n\n")
    version = f"Version: {BASE}\n".encode()
    numpy = b"Requires-Dist: numpy>=2.0\n"
    require(sep and header.count(version) == header.count(numpy) == 1, "unexpected metadata")
    header = header.replace(version, f"Version: {release.VERSION}\n".encode())
    header = header.replace(numpy, numpy + b"Requires-Dist: numpy<2.6 ; extra == 'quri'\n")
    return header + sep + Path("README.md").read_bytes()


def repack(data: bytes, wheel: Path) -> None:
    """Copy original members and permissions, regenerating only METADATA and RECORD."""
    old = f"qulomb-{BASE}.dist-info/"
    new = f"qulomb-{release.VERSION}.dist-info/"
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(wheel, "x") as dest:
        for item in src.infolist():
            name = item.filename
            if name == old + "RECORD":
                continue
            content = src.read(item)
            if name == old + "METADATA":
                content = metadata(content)
            if name.startswith(old):
                name = new + name.removeprefix(old)
            entry = zipfile.ZipInfo(name)
            entry.external_attr = item.external_attr
            dest.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
            digest = base64.urlsafe_b64encode(bytes.fromhex(sha256(content))).decode().rstrip("=")
            writer.writerow((name, "sha256=" + digest, len(content)))
        writer.writerow((new + "RECORD", "", ""))
        dest.writestr(zipfile.ZipInfo(new + "RECORD"), rows.getvalue())


def build() -> None:
    """Use only the pinned, previously promoted full candidate as input."""
    check_source()
    source = release.BASELINE["source"]
    artifact = release.api(f"actions/artifacts/{ARTIFACT}")
    require(artifact["digest"] == DIGEST, "baseline artifact changed")
    tag = release.api(f"git/ref/tags/v{BASE}")["object"]
    require(tag["type"] == "commit" and tag["sha"] == source, "base tag changed")
    names = {release.filename(t, BASE) for t in release.TARGETS}
    with release.verified_archive(artifact, names | {"manifest.json"}) as archive:
        raw = archive.read("manifest.json")
        require(sha256(raw) == release.BASELINE["manifest_sha256"], "wrong baseline manifest")
        manifest = json.loads(raw)
        identity, records = manifest["identity"], manifest["wheels"]
        require(identity["source"] == source and identity["version"] == BASE, "wrong baseline")
        release.candidate_metadata(
            release.api("actions/runs/" + identity["run_id"]),
            artifact,
            identity,
            int(identity["run_id"]),
            int(identity["run_attempt"]),
            ARTIFACT,
        )
        release.validate_custody(manifest["custody"], records, identity)
        Path("built").mkdir()
        for target in release.TARGETS:
            record = records[target]
            release.validate_record(record, target, identity)
            data = archive.read(record["wheel"]["filename"])
            require(sha256(data) == record["wheel"]["sha256"], "wrong baseline wheel")
            wheel = Path("built") / release.filename(target, release.VERSION)
            repack(data, wheel)
            require(
                release.wheel_record(wheel, target, Path.cwd())["native_sha256"]
                == record["wheel"]["native_sha256"],
                "native extension changed",
            )
            release.check_payload(wheel, target)


PROBE = """
import json, sys
from importlib.metadata import distributions, version
import numpy, qulomb
if version("qulomb") != sys.argv[1]:
    raise ValueError("wrong distribution")
if sys.argv[2] == "quri":
    from quri_parts.circuit import QuantumCircuit
    from qulomb_quri import create_vector_sampler
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(1)
    if dict(create_vector_sampler(device="cpu",seed=7)(circuit, 16)) != {2: 16}:
        raise ValueError("QURI sampler failed")
print(json.dumps(sorted(d.name + "==" + d.version for d in distributions())))
"""


def smoke(target: str) -> None:
    """Test the repacked wheel without source imports or externally supplied constraints."""
    identity = release.inputs()
    wheel = Path("built").resolve() / release.filename(target, release.VERSION)
    record = release.wheel_record(wheel, target, Path.cwd())
    release.check_payload(wheel, target)
    versions = {}
    minor = "3." + target.split("-cp3")[1]
    for mode in release.METADATA_CHECKS:
        with tempfile.TemporaryDirectory() as directory:
            python = str(Path(directory) / "venv/bin/python")

            def run(*args: str) -> str:
                return subprocess.check_output(args, cwd=directory, text=True)

            run(
                "uv",
                "venv",
                "--managed-python",
                "--python",
                minor,
                "venv",
                *(["--seed"] if mode == "pip-quri" else []),
            )
            requirement = str(wheel) + ("[quri]" if mode != "base" else "")
            if mode == "pip-quri":
                run(python, "-I", "-m", "pip", "install", requirement)
                run(python, "-I", "-m", "pip", "check")
            else:
                run("uv", "pip", "install", "--python", python, requirement)
                run("uv", "pip", "check", "--python", python)
            versions[mode] = json.loads(
                run(
                    python, "-I", "-c", PROBE, release.VERSION, "base" if mode == "base" else "quri"
                )
            )
    result = {
        "target": target,
        "identity": identity,
        "wheel": record,
        "checks": list(release.METADATA_CHECKS),
        "resolved_dependencies": versions,
    }
    Path(f"{target}.json").write_text(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] == ["smoke"]:
        smoke(os.environ["TARGET"])
    elif sys.argv[1:] == ["freeze"]:
        release.freeze(Path("built"), Path("frozen"), custody={"metadata_only": release.BASELINE})
    else:
        raise ValueError("unknown metadata release phase")
