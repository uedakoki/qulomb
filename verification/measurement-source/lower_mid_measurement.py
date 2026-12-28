"""Read the audited finite-arithmetic leaves of the shared CubeCL measurement source."""

import ast
import hashlib
import re
import sys
from pathlib import Path

from lower_shot_schedule import SHOTS, _function


def _operand(pattern: str, source: str) -> str:
    matches = re.findall(pattern, source)
    if len(matches) != 1:
        raise ValueError(f"expected a single audited measurement operand: {pattern}")
    return matches[0]


def collapse_comparison(body: str) -> re.Match[str]:
    """Find the single packed-basis selector in the admitted collapse body."""
    # Lower the compared packed operands, not only the branch direction.
    # Keep this grammar deliberately local: either both full operands or
    # both operands masked by the same literal. The typed check demands full equality.
    matches = list(
        re.finditer(
            r"\bif (?:projected (?P<full>!=|==) selected|"
            r"\(projected & (?P<mask>\d+)usize\) (?P<masked>!=|==) "
            r"\(selected & (?P=mask)usize\)) \{",
            body,
        )
    )
    if len(matches) != 1:
        raise ValueError("expected one audited packed measurement collapse comparison")
    return matches[0]


def collapse_operand(compared: re.Match[str], name: str) -> str:
    """Translate one compared packed operand into Lean."""
    if compared["mask"] is None:
        return name
    mask = int(compared["mask"])
    if mask >= 2**64:
        raise ValueError("measurement collapse comparison mask does not fit u64")
    return f"({name} &&& {mask})"


def _section(source: str, function: str) -> str:
    return source.split(f"pub fn {function}(", 1)[1].split("\n}", 1)[0]


def _readback(root: Path) -> str:
    core = root / "crates/qulomb-core/src"
    gpu = (
        (core / "kernels/sampler.rs")
        .read_text()
        .split("pub fn aggregate_sparse_counts_kernel(", 1)[1]
    )
    metal = (core / "simulator/metal/readback.rs").read_text()
    metal = metal.split("fn decode_shot_metadata(", 1)[1].split("\n}", 1)[0]
    metal_caller = (core / "simulator/metal/sampling.rs").read_text()
    cuda = (core / "simulator/runtime/cuda/execution.rs").read_text()
    rust_bridge = (root / "crates/qulomb-python/src/simulator/core.rs").read_text()
    for clause, source in (
        ("failed = status[shot];", gpu),
        ("metadata[0] = failed;", gpu),
        ('let statuses = read_u32_buffer(self.context, status, shots, "CUDA shot status")?;', cuda),
        ("return Err(cuda_measurement_status_error(status_value));", cuda),
        ("let row_count = decode_shot_metadata(metadata_values, shots)?;", metal_caller),
        ("return Err(CoreError::BackendExecutionFailed(message.to_owned()));", metal),
        ("CoreError::BackendExecutionFailed(message.to_owned())", cuda),
        (
            "Device::Cuda => "
            "qulomb_core::simulator::run_cuda_shots(circuit, shots, precision, seed)",
            rust_bridge,
        ),
        ("metal::run_shots(circuit, shots, precision, seed)", rust_bridge),
    ):
        if clause not in source:
            raise ValueError(f"unreviewed mid-shot handoff: {clause}")
    latch = _operand(
        r"if failed == (\d+)u32 && status\[shot\] != 0u32 \{\s*failed = status\[shot\];", gpu
    )
    cuda_reject = _operand(
        (
            r"if let Some\(status_value\) ="
            r" statuses\.into_iter\(\)\.find\(\|&status\| status != (\d+)\) \{"
        ),
        cuda,
    )
    metal_reject = _operand(r"if metadata\[0\] != (\d+) \{", metal)
    carry = re.search(
        r"let count_index = existing \* row_words \+ \(row_words - 2usize\);\s*"
        r"let old = rows\[count_index\];\s*"
        r"rows\[count_index\] = old \+ (\d+)u32;\s*"
        r"if rows\[count_index\] == (\d+)u32 \{\s*"
        r"let old_high = rows\[count_index \+ 1usize\];\s*"
        r"rows\[count_index \+ 1usize\] = rows\[count_index \+ 1usize\] \+ (\d+)u32;",
        gpu,
    )
    if carry is None:
        raise ValueError("unreviewed carry slots or incremented low lane")
    metal_low, carry_point, metal_high = carry.groups()
    cuda_step = _operand(
        r"if let Some\(\(_, count\)\) = counts.iter_mut\(\).find\(\|\(observed, _\)\| observed "
        r"== &key\) \{\s*\*count = count.checked_add\((\d+)\).ok_or_else\(\|\| \{",
        cuda,
    )
    if "counts.push((key, 1));" not in cuda:
        raise ValueError("unreviewed initial CUDA count")
    if not re.search(
        r"rows\[destination \+ \(row_words - 2usize\)\] = 1u32;\s*"
        r"rows\[destination \+ \(row_words - 1usize\)\] = 0u32;",
        gpu,
    ):
        raise ValueError("unreviewed two-lane initial Metal count")
    # Compare each stored u32 word, including the final partial limb;
    # this is not a comparison of just the first (low) word of the key.
    if not re.search(
        r"let mut equal = true;\s*while limb < classical_words \{[\s\S]+?"
        r"equal = false;[\s\S]+?limb = limb \+ 1usize;",
        gpu,
    ):
        raise ValueError("unreviewed Metal shot row comparison")
    mismatches = _operand(
        r"if rows\[existing \* row_words \+ limb\] (!=|==) "
        r"classical\[shot \* classical_words \+ limb\] \{",
        gpu,
    )
    high_index, high_default, low_order, high_order, shift = _cuda_wire(cuda)
    return f"""
def sourceMetalStatus (old code : Nat) := if old = {latch} ∧ code ≠ 0 then code else old
def sourceMetalOk (status : Nat) := decide (status = {metal_reject})
def sourceCudaOk (status : Nat) := decide (status = {cuda_reject})
def sourceMetalCounter (lo hi : Nat) :=
  let next := (lo + {metal_low}) % 2^32
  (next, if next = {carry_point} then (hi + {metal_high}) % 2^32 else hi)
def sourceCudaCounter (n : Nat) := n + {cuda_step}
def sourceMetalWordMismatch (prior candidate : Nat) :=
  decide (prior {"≠" if mismatches == "!=" else "="} candidate)
def sourceCudaHigh (words : List Nat) (lowIndex : Nat) :=
  (words[lowIndex + {high_index}]?).getD {high_default}
def sourceCudaJoin (lo hi : Nat) := {low_order} ||| ({high_order} <<< {shift})
"""


def _cuda_wire(cuda: str) -> tuple[int, int, str, str, int]:
    match = re.search(
        r"let next_word = word.checked_add\((\d+)\)[^;]+;\s*"
        r"let low = words.get\(word\).copied\(\).unwrap_or\(0\);\s*"
        r"let high = words.get\(next_word\).copied\(\).unwrap_or\((\d+)\);\s*"
        r"key.push\(u64::from\((low|high)\) \| \(u64::from\((low|high)\) << (\d+)\)\);",
        cuda,
    )
    if match is None:
        raise ValueError("unreviewed CUDA classical readback packing")
    index, default, lo, hi, shift = match.groups()
    name = {"low": "lo", "high": "hi"}
    return int(index), int(default), name[lo], name[hi], int(shift)


def _stream(source: str, sample: str, root: Path) -> str:
    def digits(*patterns: str) -> list[int]:
        return [int(_operand(pattern, source).replace("_", ""), 0) for pattern in patterns]

    shifts = re.findall(
        r"mixed = \(mixed \^ \(mixed >> (\d+)u32\)\) \* (0x[\da-f_]+)u32;",
        source,
    )
    [(shift_a, mul_a), (shift_b, mul_b)] = ((int(x), int(y.replace("_", ""), 0)) for x, y in shifts)
    shift_c, a, b, c, d = digits(
        r"\n    mixed \^ \(mixed >> (\d+)u32\)",
        r"measurement_mix\(seed_low \^ (0x[\da-f_]+)u32\)",
        r"measurement_mix\(random \^ seed_high \^ (0x[\da-f_]+)u32\)",
        r"measurement_mix\(random \^ shot \^ (0x[\da-f_]+)u32\)",
        r"measurement_mix\(random \^ ordinal \^ (0x[\da-f_]+)u32\)",
    )
    launch = _function(root, SHOTS, "launch_measurement_sample_write")
    tail = (
        r"classical_words,\s*seed_low,\s*seed_high,\s*shot_offset,"
        r"\s*ordinal,\s*outcome_words == 2,\s*\);"
    )
    host_seed = r"let seed_low = seed as u32;\s*let seed_high = \(seed >> 32\) as u32;"
    for pattern, text in (
        (
            r"seed_low: u32,\s*seed_high: u32,\s*global_shot_offset: u32,\s*"
            r"measurement_ordinal: u32,\s*#\[comptime\] wide_outcome: bool,\s*"
            r"\) \{\s*let shot = ABSOLUTE_POS;",
            sample,
        ),
        (
            r"let random = measurement_hash\(\s*seed_low,\s*seed_high,\s*"
            r"global_shot_offset \+ shot as u32,\s*measurement_ordinal,\s*\);",
            sample,
        ),
        (
            host_seed
            + r"[\s\S]+?measurement_sample_write_kernel::launch_unchecked\([\s\S]+?"
            + tail,
            launch,
        ),
    ):
        _operand(pattern, text)
    return f"""
def sourceMix (x : BitVec 32) :=
  let a := (x ^^^ (x >>> {shift_a})) * {mul_a}
  let b := (a ^^^ (a >>> {shift_b})) * {mul_b}
  b ^^^ (b >>> {shift_c})

def sourceStream (lo hi shot ordinal : BitVec 32) :=
  let a := sourceMix (lo ^^^ {a})
  let b := sourceMix (a ^^^ hi ^^^ {b})
  let c := sourceMix (b ^^^ shot ^^^ {c})
  sourceMix (c ^^^ ordinal ^^^ {d})
"""


def _handoff(root: Path) -> str:
    paths = (
        (
            SHOTS.parent.parent / "metal/sampling.rs",
            ("launch_sparse_aggregation", "decode_shot_metadata", "decode_sparse_shot_counts"),
        ),
        (
            SHOTS.parent / "cuda/execution.rs",
            ("sync_client", "read_u32_buffer", "statuses.into_iter()", "decode_cuda_shot_counts"),
        ),
    )
    names = {
        "probabilities": "probability",
        "sample_write": "chooseAndWrite",
        "collapse": "collapse",
    }
    batch = _function(root, SHOTS, "execute_batch")
    sequence = re.findall(r"launch_measurement_(probabilities|sample_write|collapse)\(", batch)
    if sorted(sequence) != sorted(names):
        raise ValueError("each measurement stage must appear once")
    run = _function(root, SHOTS, "run")
    if run.index("execute_batch(") >= run.index("backend.finish("):
        raise ValueError("publishing before the latest active state")
    for path, tail in paths:
        source = _function(root, path, "finish")
        checks = [source.index(anchor) for anchor in tail]
        if sorted(checks) != checks:
            raise ValueError(f"{path}: changed terminal readback/error order")
    schedule = "[." + ", .".join(names[step] for step in sequence) + "]"
    factory = ast.parse((root / "python/qulomb_quri/sampler.py").read_text())
    runner_factory = next(
        n for n in factory.body if isinstance(n, ast.FunctionDef) and n.name == "create_shot_runner"
    )
    runner = next(
        n for n in runner_factory.body if isinstance(n, ast.FunctionDef) and n.name == "runner"
    )
    expected = ast.parse("""
normalized_shots = _validate_shot_runner_shots(shots)
normalized_seed = _validate_sampler_seed(seed)
if normalized_shots == 0:
    return ShotResult(classical_counts={})
native_circuit = _convert_shot_circuit(cast(_ShotCircuitLike, circuit))
counts = Simulator(device=device, precision=precision).run_shots(
    native_circuit, normalized_shots, seed=normalized_seed
)
return ShotResult(classical_counts=counts)
""")
    if [ast.dump(n) for n in runner.body] != [ast.dump(n) for n in expected.body]:
        raise ValueError("unreviewed QURI shot-runner control flow")
    conv = ast.parse((root / "python/qulomb_quri/convert.py").read_text())
    # These named glue functions are audited, not translated: pin their
    # ordered input conversion and the exact handoff to the builder. Checking
    # just builder.measure(targets, cbits) misses reordering upstream.
    functions = {n.name: n for n in conv.body if isinstance(n, ast.FunctionDef)}
    expected = {
        "_normalize_quri_qubit_indices": (
            "5634c0b741f053ff70c3fca324a2a9fff1d06c6cb70a6495a68953d12c06de80"
        ),
        "_validate_shot_measurements": (
            "c9b4be21518b3fd3d35191fd06adbd0417693a1159272bf701bbfcde97a22b6c"
        ),
        "_convert_shot_circuit": (
            "14954534fb229d646bcaff5aa5129e8f9ec2f56a1dc53c0c5bd4c61cc11edff4"
        ),
        "_gate_name": ("a9a56ecaac209d50ed4410da8b1e07cb8be6c98af0eb61fef9648ec1bce0109b"),
        "_append_concrete_gate": (
            "a69db4d447548d8d8dc369d28a60a81435000a200536ba8392a7e4ed9a2f761a"
        ),
        "_convert_circuit": ("5e9e04c90c901da58c34461cd96c1584eefc452bac8de1e1c73201f636ae5a09"),
    }
    for name, digest in expected.items():
        if hashlib.sha256(ast.dump(functions[name]).encode()).hexdigest() != digest:
            raise ValueError(f"unreviewed QURI ordered input glue: {name}")
    return f"""
inductive ShotStage where
  | convert | probability | chooseAndWrite | collapse | nativeRun
  deriving DecidableEq
def sourceQuriActions (shots : Nat) : List ShotStage :=
  if shots = 0 then [] else [.convert, .nativeRun]
def sourceMetalSteps : List ShotStage := {schedule}
def sourceCudaSteps : List ShotStage := {schedule}
"""


def _writer(sample: str) -> str:
    block = sample.split("let class_base = shot * classical_words;", 1)[1]
    word_bits, bit_bits, start, inverted, yes = _match_writer(block)
    return f"""
def sourceWriterIndex (shot stride destination : Nat) :=
  (shot * stride + destination / {word_bits}, destination % {bit_bits})
def sourceSetBit (selected slot : Nat) := ((selected >>> slot) &&& 1) != 0
def sourceWriteWord (old : BitVec 32) (offset : Nat) (on : Bool) :=
  let mask := ({start} : BitVec 32) <<< offset
  let cleared := old &&& ({inverted} ^^^ mask)
  if on then cleared {"|||" if yes == "|" else "&&&"} mask else cleared
"""


def _match_writer(block: str) -> tuple[str, str, str, str, str]:
    match = re.fullmatch(
        r"\s*let mut t = 0usize;\s*while t < target_count \{\s*"
        r"let cbit = cbits\[t\] as usize;\s*let word = class_base \+ cbit / (\d+)usize;\s*"
        r"let bit = cbit % (\d+)usize;\s*let mask = (\d+)u32 << u32::cast_from\(bit\);\s*"
        r"classical\[word\] = classical\[word\] & \((0x[\da-f]+)u32 \^ mask\);\s*"
        r"if \(\(selected >> t\) & 1usize\) != 0usize \{\s*"
        r"classical\[word\] = classical\[word\] ([|&]) mask;\s*\}\s*"
        r"t = t \+ 1usize;\s*\}\s*",
        block,
    )
    if match is None:
        raise ValueError("unreviewed ordered classical writer")
    return match[1], match[2], match[3], match[4], match[5]


def _lower(root: Path) -> str:
    source = (root / "crates/qulomb-core/src/kernels/measurement.rs").read_text()
    prob = _section(source, "measurement_probabilities_kernel")
    sample = _section(source, "measurement_sample_write_kernel")
    collapse = _section(source, "measurement_collapse_kernel")
    projection = _function(
        root, Path("crates/qulomb-core/src/kernels/measurement.rs"), "projected_outcome"
    )
    mask = _operand(
        r"let mut projected = 0usize;\s+let mut target_index = 0usize;\s+"
        r"while target_index < target_count \{\s+"
        r"let bit = \(basis >> \(targets\[target_index\] as usize\)\) & (\d+)usize;\s+"
        r"projected = projected \| \(bit << target_index\);\s+"
        r"target_index = target_index \+ 1usize;\s+\}\s+projected\s+\}$",
        projection,
    )
    for kernel in (prob, collapse):
        _operand(r"let projected = projected_outcome\(basis, targets, target_count\);", kernel)
    compare = _operand(r"if !found && threshold (<=|<) cumulative \{", sample)
    packed = collapse_comparison(collapse)
    op = "≠" if (packed["full"] or packed["masked"]) == "!=" else "="
    projected = collapse_operand(packed, "projected")
    chosen = collapse_operand(packed, "chosen")
    store = _operand(r"outcomes\[shot\] = (u16|u32|u64)::cast_from\(selected\);", sample)
    re = _operand(r"state_re\[row \+ basis\] = state_(re|im)\[row \+ basis\] \* scale;", collapse)
    im = _operand(r"state_im\[row \+ basis\] = state_(re|im)\[row \+ basis\] \* scale;", collapse)
    raw_shift, raw_mask = _operand(
        r"let mut uniform = \(random >> (\d+)u32\) as f32 \* 0\.000_000_059_604_645"
        r"\s+\+ \(random & (0x[0-9a-f]+)u32\) as f32 \* 0\.000_000_000_232_830_64;",
        sample,
    )
    error = _operand(r"if !found && status\[shot\] == (\d+)u32 \{\s+status\[shot\] = 6u32;", sample)
    if "let norm = probabilities[shot * (1usize << target_count) + selected];" not in collapse:
        raise ValueError("collapse norm indexed by a different result or row")
    return f"""import MidMeasurement

namespace MidMeasurement
def sourcePartition (basis target : Nat) := (basis >>> target) &&& {mask}
def sourceCollapseBit (basis target : Nat) := (basis >>> target) &&& {mask}
def sourceCrossing (threshold cumulative : Rat) := decide (threshold {compare} cumulative)
def sourceSelected (i : Nat) := (BitVec.ofNat {store[1:]} i).toNat
def sourceRawTicks (raw : Nat) := (raw >>> {raw_shift}) * 256 + (raw &&& {raw_mask})
def sourceDead (projected chosen : Nat) := decide ({projected} {op} {chosen})
def sourceScale (_re _im scale : Rat) := (_{re} * scale, _{im} * scale)
def sourceAbsent (before : Nat) := if before = {error} then 6 else before
{_readback(root)}
{_stream(source, sample, root)}
{_handoff(root)}
{_writer(sample)}
end MidMeasurement
"""


if __name__ == "__main__":
    print(_lower(Path(sys.argv[1])))
