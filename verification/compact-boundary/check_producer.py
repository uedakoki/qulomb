"""Retain the reviewed QLNC producer bindings and emit its live column selectors."""

import json
import re
import sys
from pathlib import Path

from check_source import _body, _hash, _stage_list

_CODEC = "crates/qulomb-core/src/compact_counts.rs"
_BRIDGE = "crates/qulomb-core/src/simulator/compact_counts.rs"
_CPU = "crates/qulomb-core/src/simulator/cpu/sampling.rs"
_METAL_FACADE = "crates/qulomb-core/src/simulator/metal.rs"
_METAL = "crates/qulomb-core/src/simulator/metal/sampling.rs"
_EXECUTION = "crates/qulomb-core/src/simulator/metal/execution.rs"
_KERNEL_MODULE = "crates/qulomb-core/src/kernels/mod.rs"
_SAMPLER = "crates/qulomb-core/src/kernels/sampler.rs"
_DEVICE = "crates/qulomb-core/src/simulator/metal/device.rs"
_RUNTIME = "crates/qulomb-core/src/simulator/metal/runtime.rs"
_READER = "crates/qulomb-core/src/simulator/metal/readback.rs"
_LAYOUT = "crates/qulomb-core/src/simulator/metal/resource.rs"

_HEADER = {
    "extend_from_slice(&COMPACT_NATIVE_COUNTS_MAGIC)": "magic",
    "push(COMPACT_NATIVE_COUNTS_VERSION)": "version",
    "push(HEADER_LEN as u8)": "headerSize",
    "push(index_width)": "indexWidth",
    "push(count_width)": "countWidth",
    "push(self.metadata.precision.wire_value())": "precision",
    "push(self.metadata.strategy.wire_value())": "strategy",
    "extend_from_slice(&0u16.to_le_bytes())": "reserved",
    "extend_from_slice(&self.metadata.n_qubits.to_le_bytes())": "qubits",
    "extend_from_slice(&(self.entries.len() as u64).to_le_bytes())": "entries",
    "extend_from_slice(&self.metadata.shots.to_le_bytes())": "shots",
}

_METAL_ROW = re.compile(
    r"(state_index: u64::from\(row\[)([0-9]+)(\]\),\n +count: u64::from\(row\[)([0-9]+)(\]\),)"
)

# Check the live Metal facade, order, helpers and their bindings as files. An
# attributed or shadowed old function must not stand in for an active helper.
# Only the two existing numeric row selectors are abstracted for Lean.
_SLICES = (
    (_CODEC, "try_new"),
    (_CODEC, "encode"),
    (_CODEC, "canonical_width"),
    (_CODEC, "write_width"),
    (_CODEC, "validate_value"),
    (_CODEC, "summarize_rows"),
    (_CODEC, "validate_total"),
    (_CODEC, "crc32_ieee"),
    (_CODEC, "crc32_byte"),
    (_BRIDGE, "compact_precision"),
    (_BRIDGE, "expected_metadata"),
    (_BRIDGE, "encode_dense_sample_counts"),
    (_BRIDGE, "encode_dense_sample_counts_with_entry_count"),
    (_BRIDGE, "encode_compact_sample_entries"),
    (_CPU, "sample_compact_counts_with_options_and_metrics"),
    (_METAL_FACADE, "*"),
    (_METAL, "*"),
    (_DEVICE, "*"),
    (_RUNTIME, "*"),
    (_READER, "@metal_rows"),
    (_LAYOUT, "*"),
)

_METAL_EFFECTS = (
    ("sampleDispatch", "lifecycle.map_result(launch_sample_counts("),
    ("compactDispatch", "lifecycle.map_result(launch_compact_sample_counts("),
    ("deviceSync", "lifecycle.map_result(sync_client("),
    ("metadataRead", "let metadata = lifecycle.map_result(read_buffer("),
    ("metadataView", "let metadata_values = lifecycle.map_result(checked_readback::<u32>("),
    ("metadataDecode", "let row_count = lifecycle.map_result(decode_compact_sample_metadata("),
    ("rowPrefix", "let row_readback = lifecycle.map_result(checked_compact_sample_rows_readback("),
    ("rowsRead", "let rows = lifecycle.map_result(read_buffer("),
    ("rowsView", "let row_values = lifecycle.map_result(checked_readback::<u32>("),
    ("rowsDecode", "let entries = lifecycle.map_result(decode_compact_sample_rows("),
    ("frameEncode", "let payload = lifecycle.map_result(encode_compact_sample_entries("),
)


def _row_body(root: Path) -> tuple[str, tuple[int, int]]:
    body = _body(root / _READER, "decode_compact_sample_rows")
    matches = list(_METAL_ROW.finditer(body))
    if len(matches) != 1:
        raise ValueError("unreviewed producer: Metal host row binding")
    match = matches[0]
    prefix, key, join, count, suffix = match.groups()
    selectors = f"{prefix}KEY{join}COUNT{suffix}"
    normalized = body[: match.start()] + selectors + body[match.end() :]
    module = _body(root / _READER, "*")
    if module.count(body) != 1:
        raise ValueError("unreviewed producer: unique Metal row decoder")
    return module.replace(body, normalized, 1), (int(key), int(count))


def _fingerprints(root: Path, row_shape: str) -> str:
    parts = []
    for path, name in _SLICES:
        body = row_shape if name == "@metal_rows" else _body(root / path, name)
        parts.append(f"{_hash(body)} {path} {name}")
    return "\n".join([*parts, ""])


def _constant(path: Path, name: str) -> int:
    text = path.read_text(encoding="utf-8")
    vals = re.findall(
        rf"^(?:pub(?:\(super\))? )?const {name}: (?:usize|u8) = ([0-9]+);$", text, re.MULTILINE
    )
    if len(vals) != 1:
        raise ValueError(f"unreviewed producer: {name}")
    return int(vals[0])


def _codec_tags(path: Path) -> tuple[int, int, int, int]:
    text = path.read_text(encoding="utf-8")
    magic = re.findall(
        r'^pub const COMPACT_NATIVE_COUNTS_MAGIC: \[u8; 4\] = \*b"([A-Z]{4})";$',
        text,
        re.MULTILINE,
    )
    if len(magic) != 1:
        raise ValueError("unreviewed producer: QLNC magic")

    def tags(kind: str, names: tuple[str, ...]) -> list[int]:
        block = re.findall(rf"^impl {kind} \{{([\s\S]+?)^\}}", text, re.MULTILINE)
        if len(block) != 1:
            raise ValueError(f"unreviewed producer: {kind}")
        wire = block[0].split("const fn wire_value(self) -> u8 {", 1)[1].split("fn from_wire", 1)[0]
        actual = re.findall(r"^ +Self::([A-Za-z0-9]+) => ([0-9]+),$", wire, re.MULTILINE)
        if tuple(name for name, _ in actual) != names:
            raise ValueError(f"unreviewed producer: {kind} wire values")
        return [int(v) for _, v in actual]

    f32, f64 = tags("NativeCountsPrecision", ("F32", "F64"))
    (stochastic,) = tags("NativeCountsStrategy", ("Stochastic",))
    return int.from_bytes(magic[0].encode("ascii"), "little"), f32, f64, stochastic


def _terminal_device(root: Path, controller: str) -> list[str]:
    # Bind the active state producer, module declaration and kernel body.
    # Reuse only these rows; no historical capture or replay is used here.
    verification = Path(__file__).parent.parent
    for relative, receipt in (
        (_KERNEL_MODULE, "noise-source/trajectory-state-live.sha256"),
        (_SAMPLER, "measurement-source/terminal_source.sha256"),
        (_EXECUTION, "raw-gpu-geometry/admission.sha256"),
    ):
        reviewed = [
            digest
            for digest, path in (
                line.split() for line in (verification / receipt).read_text().splitlines()
            )
            if path == relative
        ]
        if reviewed != [_hash(_body(root / relative, "*"))]:
            raise ValueError(f"unreviewed producer: active terminal source binding {relative}:*")

    def flat(path: str, fn: str) -> str:
        return "".join(_body(root / path, fn).split())

    def exact(path: str, fn: str, fragments: tuple[str, ...]) -> None:
        text = flat(path, fn)
        if any(text.count("".join(fragment.split())) != 1 for fragment in fragments):
            raise ValueError(f"unreviewed producer: terminal {path}::{fn}")

    def groups(text: str, pattern: str, label: str) -> list[str]:
        matches = list(re.finditer(pattern, text))
        if len(matches) != 1:
            raise ValueError(f"unreviewed producer: terminal {label}")
        return list(matches[0].groups())

    def launch(fn: str, kernel: str) -> list[str]:
        # Read the actual macro arguments in order, not the declaration or
        # metadata from a historical capture. Whole live modules are pinned.
        text = flat(_METAL, fn)
        (tail,) = groups(
            text,
            rf"{kernel}::launch_unchecked\(client,cube_count,cube_dim,address_type,(.*?)\);",
            fn,
        )
        buffer = r"BufferArg::from_raw_parts\((\w+)\.clone\(\),(\w+)\),"
        parsed = re.fullmatch(buffer * 3 + r"((?:\w+,){2,3})", tail)
        if parsed is None:
            raise ValueError(f"unreviewed producer: terminal macro arguments {fn}")
        bindings = parsed.groups()
        args = zip(bindings[:6:2], bindings[1:6:2], strict=True)
        scalars = bindings[6]
        return [f"{handle}:{size}" for handle, size in args] + scalars.rstrip(",").split(",")

    compact = "".join(controller.split())
    bindings = [
        groups(compact, r"let(\w+)=create_zero_buffer\(client,counts_bytes\)\?;", "zero"),
        groups(compact, r"Ok\(\((\w+),(\w+),(\w+)\)\)", "allocate result"),
        groups(
            compact,
            r"let\(execution,\((\w+),(\w+),(\w+)\)\)="
            "execute_plan_to_device_with_lifecycle_and_allocation",
            "allocate consumer",
        ),
        groups(
            compact,
            r"launch_sample_counts\(&execution\.client,&execution\.(\w+),&execution\.(\w+),"
            r"&(\w+),(\w+),(\w+),execution\.(\w+),\)\)\?;",
            "sample caller",
        ),
        launch("launch_sample_counts", "sample_counts_kernel"),
        groups(
            compact,
            r"launch_compact_sample_counts\(&execution\.client,&(\w+),&(\w+),&(\w+),"
            r"execution\.(\w+),(\w+),\)\)\?;",
            "compact caller",
        ),
        launch("launch_compact_sample_counts", "compact_sample_counts_kernel"),
        groups(
            compact,
            r"sync_client\(&execution\.client,&\[&(\w+),&(\w+)\],\)\)\?;",
            "complete output fence",
        ),
        groups(compact, r"letmetadata=.*?read_buffer\(&execution\.client,(\w+)\)\)\?;", "metadata"),
        groups(compact, r"letrows=.*?read_buffer\(&execution\.client,(\w+)\.clone\(\)", "rows"),
        groups(
            compact,
            r"encode_compact_sample_entries\((circuit\.n_qubits\(\)),(Precision::\w+),"
            r"(\w+),(\w+),\)\)\?;",
            "frame request",
        ),
    ]
    execution = flat(_EXECUTION, "execute_plan_to_device_with_lifecycle_and_allocation")
    plane_roles = [
        groups(
            execution,
            r"letStateVectorParts::F32\{re:(\w+),im:(\w+),\}=state.parts\(\)",
            "initial state planes",
        ),
        groups(
            execution,
            r"letmut(\w+)=create_buffer\(&client,f32::as_bytes\((\w+)\)\)\?;"
            r"letmut(\w+)=create_buffer\(&client,f32::as_bytes\((\w+)\)\)\?;",
            "initial plane allocations",
        ),
        groups(
            execution,
            r"Ok\(\(state,(\w+),(\w+),kernel_dispatch_count,allocation,\)\)",
            "completed work pair",
        ),
        groups(
            execution,
            r"let\(state,(\w+),(\w+),kernel_dispatch_count,allocation\)="
            r"map_lifecycle_work_result\(work_result,lifecycle.as_deref\(\)\)\?;",
            "first error or completed pair",
        ),
        groups(
            execution,
            r"DeviceExecution\{state,client,([^,]+),([^,]+),len,kernel_dispatch_count,\}",
            "owned result plane operands",
        ),
        bindings[3][:2],
        bindings[4][:2],
    ]
    exact(
        _LAYOUT,
        "create_zero_buffer",
        ("let values = try_zero_bytes(bytes)?; create_buffer(client, &values)",),
    )
    exact(_LAYOUT, "try_zero_bytes", ("values.resize(bytes, 0); Ok(values)",))
    exact(
        _LAYOUT,
        "compact_sample_row_capacity",
        ("len.min(shots).min(MAX_COMPACT_NATIVE_COUNT_ENTRIES)",),
    )
    exact(
        _SAMPLER,
        "sample_counts_kernel",
        (
            "if ABSOLUTE_POS >= shots { terminate!(); }",
            "let mut selected = len - 1;",
        ),
    )
    (increment,) = groups(
        flat(_SAMPLER, "sample_counts_kernel"),
        r"counts\[selected\]\.fetch_add\(([0-9]{1,10})u32\);",
        "atomic selected increment",
    )
    exact(
        _SAMPLER,
        "compact_sample_counts_kernel",
        (
            "if ABSOLUTE_POS != 0usize { terminate!(); }",
            "if count != 0u32 { if entry_count >= row_capacity { status = 1u32; index = len; }",
            "let row = entry_count * 2usize;",
            "rows[row] = index as u32; rows[row + 1usize] = count;",
            "metadata[0] = status; metadata[1] = entry_count as u32; "
            "metadata[2] = 0u32; metadata[3] = 0u32;",
        ),
    )
    exact(
        _READER,
        "decode_compact_sample_metadata",
        (
            "if metadata.len() != COMPACT_SAMPLE_METADATA_WORDS {",
            "if metadata[0] != 0 {",
            "if metadata[0] == 1 && row_capacity == MAX_COMPACT_NATIVE_COUNT_ENTRIES {",
            "if metadata[3] != 0 {",
            "let row_count_u64 = u64::from(metadata[1]) | (u64::from(metadata[2]) << 32);",
            "if row_count > row_capacity || row_count > shots || "
            "row_count > MAX_COMPACT_NATIVE_COUNT_ENTRIES {",
            "if shots != 0 && row_count == 0 {",
            "CompactNativeCountsError::EntryCountLimit { "
            "entry_count: (MAX_COMPACT_NATIVE_COUNT_ENTRIES as u64) + 1, "
            "maximum: MAX_COMPACT_NATIVE_COUNT_ENTRIES,",
        ),
    )
    return [
        "def sourceTerminalActive (shot shots : Nat) : Bool := decide (shot < shots)",
        f"def sourceTerminalIncrement (counter : Nat) : Nat := (counter + {int(increment)}) % 2^32",
        f"def sourceTerminalBindings : List (List String) := {json.dumps(bindings)}",
        f"def sourceTerminalPlaneRoles : List (List String) := {json.dumps(plane_roles)}",
        "def sourceTerminalKeep (count : Nat) : Bool := decide (count ≠ 0)",
        "def sourceTerminalFull (used cap : Nat) : Bool := decide (used ≥ cap)",
        "def sourceTerminalPack (row : Prod Nat Nat) : Prod Nat Nat := (row.1 % 2^32, row.2)",
        "def sourceTerminalCap (states shots limit : Nat) : Nat := min (min states shots) limit",
        "def sourceTerminalMetadata (overflow : Bool) (used : Nat) : List Nat :=",
        "  [if overflow then 1 else 0, used % 2^32, 0, 0]",
    ]


def _source(root: Path, indexes: tuple[int, int]) -> str:
    encode = _body(root / _CODEC, "encode")
    header = encode.split("result.extend_from_slice(&COMPACT_NATIVE_COUNTS_MAGIC);", 1)[1]
    header = "extend_from_slice(&COMPACT_NATIVE_COUNTS_MAGIC);\n" + header.split(
        "debug_assert_eq!(result.len(), HEADER_LEN);", 1
    )[0].removeprefix("\n")
    labels = [
        _HEADER[line.strip().removeprefix("result.").removesuffix(";")]
        for line in header.splitlines()
        if line.strip()
    ]
    if len(labels) != len(_HEADER) + 1:
        raise ValueError("unreviewed producer: header fields")
    table = re.findall(
        r"^ +write_width\(&mut result, entry\.(state_index|count), (index|count)_width\);$",
        encode,
        re.MULTILINE,
    )
    if len(table) != 2:
        raise ValueError("unreviewed producer: table fields")
    # The whole emitter body is also guarded, including its metadata/CRC
    # order and which variables supply the values to these two writes.
    output = [("index" if value == "state_index" else "count", width) for value, width in table]
    magic, f32, f64, stochastic = _codec_tags(root / _CODEC)
    version = _constant(root / _CODEC, "COMPACT_NATIVE_COUNTS_VERSION")
    metadata_words = _constant(root / _LAYOUT, "COMPACT_SAMPLE_METADATA_WORDS")
    controller = _body(root / _METAL, "sample_compact_counts_with_options_and_metrics")
    stages = _stage_list(controller, _METAL_EFFECTS, _METAL)
    lines = [
        "import Producer",
        "namespace CompactProducer",
        f"def sourceHeader : List HeaderField := [{', '.join('.' + x for x in labels)}]",
        "def sourceTable : List (Prod Column Column) := ["
        + ", ".join(f"(.{value}, .{width})" for value, width in output)
        + "]",
        f"def sourceMetalColumns : Prod Nat Nat := ({indexes[0]}, {indexes[1]})",
        f"def sourceWireTags : List Nat := [{magic}, {version}, {f32}, {f64}, {stochastic}]",
        f"def sourceHeaderSize : Nat := {_constant(root / _CODEC, 'HEADER_LEN')}",
        f"def sourceChecksumSize : Nat := {_constant(root / _CODEC, 'CHECKSUM_LEN')}",
        f"def sourceSmallWidth : Nat := {_constant(root / _CODEC, 'U32_WIDTH')}",
        f"def sourceLargeWidth : Nat := {_constant(root / _CODEC, 'U64_WIDTH')}",
        f"def sourceMetadataWords : Nat := {metadata_words}",
        f"def sourceRowWords : Nat := {_constant(root / _LAYOUT, 'COMPACT_SAMPLE_ROW_WORDS')}",
        f"def sourceMetalEffects : List CompactBoundary.Gate := [{stages}]",
        *_terminal_device(root, controller),
        "end CompactProducer",
    ]
    return "\n".join([*lines, ""])


def _check(root: Path) -> str:
    row_shape, indexes = _row_body(root)
    actual = _fingerprints(root, row_shape)
    expected = Path(__file__).with_name("producer.sha256").read_text(encoding="utf-8")
    if actual != expected:
        for a, e in zip(actual.splitlines(), expected.splitlines(), strict=True):
            if a != e:
                raise ValueError(f"unreviewed producer: {a.split(' ', 1)[1]}")
        raise ValueError("unreviewed producer: fingerprint manifest")
    return _source(root, indexes)


if __name__ == "__main__":
    try:
        print(_check(Path(sys.argv[1])), end="")
    except (IndexError, KeyError, OSError, ValueError) as err:
        raise SystemExit(str(err)) from None
