"""Locate the reviewed compact-boundary bodies and emit their source stage order."""

import hashlib
import re
import sys
from pathlib import Path

_CODES = "crates/qulomb-core/src/compact_counts.rs"
_DENSE = "crates/qulomb-core/src/simulator/compact_counts.rs"
_PYO3 = "crates/qulomb-python/src/simulator.rs"
_RESULT = "crates/qulomb-python/src/simulator/result.rs"

_STAGES = (
    (
        "sourceFrame",
        _CODES,
        "decode",
        (
            ("prefix", "if rest.len() < CHECKSUM_LEN"),
            ("layout", "read_frame_layout(header, bytes.len())?"),
            ("crc", "crc32_ieee(&bytes[..checksum_start])"),
            ("frameMetadata", "validate_metadata(metadata)?"),
            ("table", "validate_table(bytes, metadata, entry_count, index_width, count_width)?"),
            ("reserveSparse", "entries.try_reserve_exact(entry_count)"),
            (
                "readRows",
                "entries.extend(read_entries(bytes, entry_count, index_width, count_width))",
            ),
        ),
    ),
    (
        "sourceDense",
        _DENSE,
        "decode_dense_sample_counts",
        (
            ("decode", "CompactNativeCounts::decode(payload)"),
            ("request", "if decoded.metadata != expected_metadata"),
            ("reserveDense", "try_reserve_vec::<u32>(expected_len)?"),
            ("zeroFill", "counts.resize(expected_len, 0)"),
            ("writeRows", "write_dense_entry(&mut counts, entry)?"),
        ),
    ),
    (
        "sourceExtension",
        _PYO3,
        "sample_compact_counts",
        (
            ("input", "request_bridge::prepare_initial_state("),
            ("producer", "core_bridge::compact_sample_counts("),
            ("decode", "result_bridge::decode_compact_sample_counts("),
            ("translate", "})\n            .map_err(to_py_err)?;"),
            ("array", "Ok(result_bridge::compact_sample_counts(py, result))"),
        ),
    ),
)


# This is a deliberately narrow function/name selector, not a Rust parser.
# Hash the original bytes, including all literals and braces. Small owned
# consumer modules with significant imported bindings are pinned as files.
def _body(path: Path, name: str) -> str:
    text = path.read_bytes().decode("utf-8")
    if name == "*":
        return text
    blocks = re.findall(
        rf"^(?P<i> *)(?P<body>[^\n]*\bfn {name}(?:<[^>\n]+>)?\([\s\S]+?^(?P=i)\}})",
        text,
        re.MULTILINE,
    )
    if len(blocks) == 1:
        return blocks[0][1]
    raise ValueError(f"{path}: expected unique {name} body")


def _hash(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


def _stage_list(source: str, statements: tuple[tuple[str, str], ...], label: str) -> str:
    positions = []
    for tag, fragment in statements:
        if source.count(fragment) != 1:
            raise ValueError(f"{label}: missing or ambiguous {tag}")
        positions.append((source.index(fragment), "." + tag))
    return ", ".join(tag for _, tag in sorted(positions))


def _decoder_wire(codec: str) -> tuple[str, tuple[int, int, int]]:
    """Keep the active decoder, allowing only values projected into Lean."""
    tags = []
    for enum, arms, failure in (
        ("NativeCountsPrecision", ("F32", "F64"), "InvalidPrecision"),
        ("NativeCountsStrategy", ("Stochastic",), "InvalidStrategy"),
    ):
        block = re.findall(rf"^impl {enum} \{{([\s\S]+?)^\}}", codec, re.MULTILINE)
        if len(block) != 1:
            raise ValueError(f"unreviewed compact boundary: {enum} decoder impl")
        digits = "\n".join(rf"            ([0-9]{{1,3}}) => Ok\(Self::{arm}\)," for arm in arms)
        matches = re.findall(
            r"^    fn from_wire\(value: u8\) -> Result<Self, CompactNativeCountsError> \{\n"
            r"        match value \{\n"
            + digits
            + rf"\n            _ => Err\(CompactNativeCountsError::{failure}\(value\)\),\n"
            r"        \}\n    \}$",
            block[0],
            re.MULTILINE,
        )
        if len(matches) != 1:
            raise ValueError(f"unreviewed compact boundary: {enum} decoder shape")
        values = matches[0] if isinstance(matches[0], tuple) else (matches[0],)
        parsed = tuple(map(int, values))
        if len(set(parsed)) != len(parsed) or any(value > 255 for value in parsed):
            raise ValueError(f"unreviewed compact boundary: {enum} decoder tags")
        tags.extend(parsed)
        for arm, value in zip(arms, values, strict=True):
            original = f"            {value} => Ok(Self::{arm}),"
            if codec.count(original) != 1:
                raise ValueError(f"unreviewed compact boundary: {enum} unbound tag")
            codec = codec.replace(original, f"            TAG => Ok(Self::{arm}),", 1)
    # The main gate already projects these two values and proves independent
    # limits for them. Do not mask any other byte of the active codec.
    codec = re.sub(r"(?m)^(const MAX_QUBITS: u16 = )[0-9]{1,5};$", r"\g<1>MAX;", codec)
    codec = re.sub(
        r"(?m)^(pub const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = )(?:1 << )?[0-9]{1,10};$",
        r"\g<1>MAX;",
        codec,
    )
    f32, f64, stochastic = tags
    return codec, (f32, f64, stochastic)


def _layout_offsets(layout: str) -> list[int]:
    """Read each live header argument; Lean checks the independent positions."""
    offsets = []
    for pattern in (
        r"let precision = NativeCountsPrecision::from_wire\(header\[([0-9]+)\]\)\?;",
        r"let strategy = NativeCountsStrategy::from_wire\(header\[([0-9]+)\]\)\?;",
        r"let n_qubits = read_u16\(header, ([0-9]+)\);",
        r"let entry_count = read_u64\(header, ([0-9]+)\);",
        r"let shots = read_u64\(header, ([0-9]+)\);",
    ):
        (at,) = re.findall(pattern, layout)
        offsets.append(int(at))
    return offsets


def _check(root: Path) -> str:
    manifest = Path(__file__).with_name("sources.sha256")
    codec = (root / _CODES).read_text(encoding="utf-8")
    # Keep every production byte, including any items following the test module.
    codec, count = re.subn(
        r"(?ms)^#\[cfg\(test\)\]\n(?:#\[allow\([^\n]+\)\]\n)?mod tests \{.*?^\}$",
        "",
        codec,
    )
    if count != 1:
        raise ValueError("expected one compact codec test module")
    decoder, (f32, f64, stochastic) = _decoder_wire(codec)
    for line in manifest.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        expected, relative, name = line.split()
        body = decoder if (relative, name) == (_CODES, "@decoder") else _body(root / relative, name)
        if _hash(body) != expected:
            raise ValueError(f"unreviewed compact boundary: {relative}:{name}")
    # Reuse the reviewed whole-file guards for the QURI entry and the
    # active PyO3 registration and error re-export, not just the leaf.
    for receipt, pending in (
        (
            "measurement-source/terminal_payload_source.sha256",
            {
                f"python/qulomb_quri/{name}.py"
                for name in ("__init__", "sampler", "_sampling_backend")
            },
        ),
        (
            "pauli-egress/sources.sha256",
            {"crates/qulomb-python/src/lib.rs", "crates/qulomb-python/src/simulator/error.rs"},
        ),
    ):
        for line in (manifest.parent.parent / receipt).read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            expected, relative, name = line.split()
            if relative in pending and name == "*":
                if _hash(_body(root / relative, name)) != expected:
                    raise ValueError(f"unreviewed compact boundary: {relative}:*")
                pending.remove(relative)
        if pending:
            raise ValueError(f"unreviewed compact boundary: missing shared pins from {receipt}")
    # validate_metadata is pinned above; extract the bound that its branch reads.
    limits = re.findall(r"^const MAX_QUBITS: u16 = ([0-9]{1,5});$", codec, re.MULTILINE)
    if len(limits) != 1:
        raise ValueError("unreviewed compact boundary: MAX_QUBITS declaration")
    cap = re.findall(
        r"^pub const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = (1 << )?([0-9]{1,10});$",
        codec,
        re.MULTILINE,
    )
    if len(cap) != 1:
        raise ValueError(
            "unreviewed compact boundary: MAX_COMPACT_NATIVE_COUNT_ENTRIES declaration"
        )
    shifted, value = cap[0]
    cap_value = int(value)
    if shifted:
        if cap_value >= 64:
            raise ValueError("unreviewed compact boundary: entry-limit shift")
        cap_value = 1 << cap_value
    offsets = _layout_offsets(_body(root / _CODES, "read_frame_layout"))
    core = (root / "crates/qulomb-core/src/error.rs").read_text(encoding="utf-8")
    bridge = (root / "crates/qulomb-python/src/error.rs").read_text(encoding="utf-8")
    (kind,) = re.findall(
        r"Self::BackendExecutionFailed\(_\) \| Self::CompactNativeCounts\(_\) => \{\s*"
        r"CoreErrorCode::(\w+)\s*\}",
        core,
    )
    (code,) = re.findall(rf'Self::{kind} => "([a-z_]+)",', core)
    (category,) = re.findall(rf'CoreErrorCode::{kind} => "([a-z_]+)",', bridge)
    declarations = [
        "import Boundary",
        "",
        "namespace CompactBoundary",
        f"def sourceMaxQubits : Nat := {int(limits[0])}",
        f"def sourceEntryLimit : Nat := {cap_value}",
        f"def sourceDecodePrecision (tag : Nat) : Option Nat := "
        f"if tag = {f32} then some 1 else if tag = {f64} then some 2 else none",
        f"def sourceDecodeStochastic (tag : Nat) : Bool := decide (tag = {stochastic})",
        f"def sourceLayoutOffsets : List Nat := {offsets}",
        f'def sourceFrameErrorCode : String := "{code}"',
        f'def sourceFrameErrorCategory : String := "{category}"',
    ]
    for name, path, func, statements in _STAGES:
        source = _body(root / path, func)
        stages = _stage_list(source, statements, f"{path}:{func}")
        declarations.append(f"def {name} : List Gate := [{stages}]")
    return "\n".join([*declarations, "end CompactBoundary", ""])


if __name__ == "__main__":
    try:
        print(_check(Path(sys.argv[1])), end="")
    except (OSError, ValueError) as err:
        raise SystemExit(str(err)) from None
