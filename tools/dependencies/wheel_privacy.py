"""Inspect every wheel member before installation or release, without executing it."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import stat
import zipfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote_to_bytes

LEGAL = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt")
_PRIVATE = (
    "/Users/",
    "/home/",
    "/nix/store",
    "/var/folders/",
    ".git/",
)


def check_bytes(data: bytes, forbidden: Sequence[str], member: str) -> None:
    """Reject raw, URI and escaped private paths without reporting the matched bytes."""
    paths = [value for value in (*_PRIVATE, *forbidden) if value]
    needles = [value.encode().lower() for value in paths]
    for value in paths:
        for codec in ("utf-16-le", "utf-16-be"):
            if value.encode(codec) in data:
                raise ValueError(f"private build path in {member}")
    while True:
        # The exact public crate source URL contains a package name, not a home directory.
        scanned = re.sub(
            rb"https://static\.crates\.io/crates/home/home-[0-9][A-Za-z0-9.+-]*\.crate"
            rb"(?=$|[\s\"'<>\)])",
            b"public-crate-source",
            data,
        ).lower()
        if any(needle in scanned for needle in needles):
            raise ValueError(f"private build path in {member}")
        decoded = re.sub(
            rb"\\(?:u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2}))",
            lambda match: chr(int(match[1] or match[2], 16)).encode("utf-8"),
            data.replace(b"\\/", b"/"),
        )
        decoded = unquote_to_bytes(decoded)
        if decoded == data:
            break
        data = decoded


def inspect_wheel(
    wheel: Path, *, forbidden: Sequence[str] = (), legal_root: Path | None = None
) -> dict[str, object]:
    """Fail closed on privacy, unsafe members, changed legal bytes or a bad RECORD."""
    with zipfile.ZipFile(wheel) as archive:
        items = archive.infolist()
        names = [item.filename for item in items]
        if len(names) != len(set(names)):
            raise ValueError("duplicate wheel members")
        payloads = {}
        for item in items:
            name = item.filename
            if (
                name.startswith("/")
                or ".." in Path(name).parts
                or "\\" in name
                or stat.S_ISLNK(item.external_attr >> 16)
            ):
                raise ValueError("unsafe wheel member")
            check_bytes(name.encode(), forbidden, "member name")
            data = archive.read(item)  # Also verifies the ZIP CRC, including native bytes.
            check_bytes(data, forbidden, name)
            if ".dist-info/sboms/" in name:
                raise ValueError("unexpected build-time SBOM")
            if not item.is_dir():
                payloads[name] = data
        records = [name for name in payloads if name.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise ValueError("one wheel RECORD required")
        record = records[0]
        rows = list(csv.reader(io.StringIO(payloads[record].decode("utf-8"))))
        if any(len(row) != 3 for row in rows):
            raise ValueError("malformed wheel RECORD")
        if len(rows) != len(payloads) or {row[0] for row in rows} != set(payloads):
            raise ValueError("wheel RECORD member mismatch")
        for name, digest, size in rows:
            expected = base64.urlsafe_b64encode(hashlib.sha256(payloads[name]).digest())
            if name == record:
                valid = digest == size == ""
            else:
                valid = digest == "sha256=" + expected.decode().rstrip("=")
                valid = valid and size == str(len(payloads[name]))
            if not valid:
                raise ValueError(f"wheel RECORD hash/size mismatch: {name}")
        info = record.rsplit("/", 1)[0]
        if any(
            name.partition("/")[0] not in {"qulomb", "qulomb_quri", info} or "/" not in name
            for name in names
        ):
            raise ValueError("unexpected wheel member root")
        if legal_root is not None:
            for name in LEGAL:
                expected = (legal_root / name).read_bytes()
                if not expected or payloads.get(f"{info}/licenses/{name}") != expected:
                    raise ValueError(f"packaged legal bytes differ from source: {name}")
    return {
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "members_scanned": len(items),
        "record_verified": True,
        "legal_verified": legal_root is not None,
    }


def main() -> None:
    """Inspect existing wheel bytes; never repair or rewrite an artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--forbid", action="append", default=[])
    parser.add_argument("--legal-root", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_wheel(args.wheel, forbidden=args.forbid, legal_root=args.legal_root)))


if __name__ == "__main__":
    main()
