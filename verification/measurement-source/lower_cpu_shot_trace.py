"""Lower the named Charon CPU shot control boundaries and check the live public bridge."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from check_shot_admission import is_public_seam, seam_receipt
from extract_shot_boundary import find_method, key_algorithm, scalar_algorithm
from lower_gpu_density import extract
from lower_seeded_trace import cpu_rng_source

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_HEADER = "// Full name: qulomb_core::simulator::cpu::sampling::"
_CORE = "crates/qulomb-core/src/simulator/cpu/"
_MEASUREMENT = _CORE + "measurement.rs"
_PYO = "crates/qulomb-python/src/"
_STATE = "crates/qulomb-core/src/statevector.rs"
_CIRCUIT = "crates/qulomb-core/src/circuit.rs"
_WHOLE_SOURCES = (
    _MEASUREMENT,
    "crates/qulomb-core/src/lib.rs",
    _PYO + "circuit.rs",
    "python/qulomb/circuit.py",
)
_CBIT_GUARD = r"if cbits\[index\] (>=|>) n_clbits "
_SNAPSHOT = (
    r"(Gate::Measurement \{ targets, cbits \} => Gate::Measurement \{\s*"
    r"targets: try_snapshot_vec\()(targets|cbits)(\)\?,\s*"
    r"cbits: try_snapshot_vec\()(targets|cbits)(\)\?,\s*\},)"
)
_RUST = {
    _CORE + "sampling.rs": "run_shots try_each_shot initialize_rng advance_rng next_random",
    _CORE + "sequence.rs": "try_gates",
    _PYO + "simulator.rs": "new",
    _PYO + "simulator/request.rs": "parse_device",
    _STATE: "state_len try_reserve_vec try_zeroed_vec try_zero_with_validated_len",
}


def _check_public() -> None:
    source = _ROOT / "python/qulomb/simulator.py"
    runner = find_method(source, "Simulator", "run_shots")
    scalar_algorithm(source, runner)
    key_algorithm(runner)
    admission = (_HERE / "shot_admission_source.sha256").read_text().splitlines(keepends=True)
    expected = "".join(
        row for row in admission if is_public_seam(row.split("  ", 1)[1].split(":", 1)[0])
    )
    if seam_receipt(public_only=True) != expected:
        raise ValueError("changed the live public CPU shot/error bridge")


def _bodies(llbc: str) -> dict[str, str]:
    named = {}
    for match in re.finditer(r"^" + _HEADER + r"([^\n]+)\n", llbc, re.M):
        (name,) = match.groups()
        body = llbc[match.end() : llbc.index("\n}\n", match.end())]
        if name in ("run_shots", "increment_sparse_count", "shot_classical_limb_count"):
            key = name
        elif name.startswith("shot_classical_limb_count::") and name.endswith("::call_once"):
            key = "shot_classical_limb_divide"
        elif name.startswith("run_shots::") and name.endswith("::call_mut"):
            if "'_17 Gate," in name:
                (kind,) = re.findall(r"\bsample_measurement_(f32|f64)<'", body)
                key = "measure_" + kind
            elif name.startswith("run_shots::{impl FnMut<(), Result<(), CoreError>>"):
                key = "shot"
            else:
                continue
        else:
            continue
        if key in named:
            raise ValueError(f"duplicate compiler body: {key}")
        named[key] = body
    if set(named) != {
        "run_shots",
        "increment_sparse_count",
        "measure_f32",
        "measure_f64",
        "shot",
        "shot_classical_limb_count",
        "shot_classical_limb_divide",
    }:
        raise ValueError(
            "expected exactly the live CPU shot controller, closures, sparse commit and limb sizing"
        )
    return named


def _classical_layout() -> tuple[str, str]:
    # The rest of the active module is byte-bound: a disabled decoy or a
    # displaced push/snapshot body is not the source selected by this check.
    circuit = (_ROOT / _CIRCUIT).read_text()
    validation = extract(circuit, "validate_gate")
    measurement = validation.split("Gate::Measurement { targets, cbits } => {", 1)[1].split(
        "Gate::X { target }", 1
    )[0]
    (classical,) = re.finditer(_CBIT_GUARD, measurement)
    duplicate = measurement.index(
        "if targets[..index].contains(target) || cbits[..index].contains(&cbits[index])"
    )
    qubit = measurement.index("validate_qubit(*target)?;")
    order = [kind for _, kind in sorted(((duplicate, 0), (qubit, 1), (classical.start(), 2)))]
    normalized, edits = re.subn(_CBIT_GUARD, "if cbits[index] COMPARE n_clbits ", circuit)
    if edits != 1:
        raise ValueError("expected one real classical destination check")
    ((_, targets, _, cbits, _),) = re.findall(_SNAPSHOT, extract(circuit, "try_snapshot_parts"))
    normalized, edits = re.subn(_SNAPSHOT, r"\1TARGET_INPUT\3CLASSICAL_INPUT\5", normalized)
    if edits != 1:
        raise ValueError("expected one live measurement snapshot pair")
    op = "<" if classical[1] == ">=" else "≤"
    return normalized, (
        f"def sourceAdmissionOrder : List Nat := {order}\n"
        f"def sourceCbitOK (dest width : Nat) : Bool := decide (dest {op} width)\n"
        # Keep a wrong source selection testable by its theorem, not an unused-binder warning.
        "def sourceSnapshot (_targets _cbits : List Nat) : List Nat \u00d7 List Nat :=\n"
        f"  (([] : List Nat) ++ _{targets}, ([] : List Nat) ++ _{cbits})"
    )


def _digest_map(bodies: dict[str, str]) -> str:
    # Bind entire modules including the real public entry and enclosing
    # declarations: a cfg-disabled old body can still match extract().
    reviewed = {f"{file}:*": (_ROOT / file).read_bytes() for file in _WHOLE_SOURCES}
    reviewed[f"{_CIRCUIT}:@classical-check"] = _classical_layout()[0].encode()
    for file, names in _RUST.items():
        src = (_ROOT / file).read_text()
        for name in names.split():
            reviewed[f"{file}:{name}"] = extract(src, name).encode()
    reviewed.update({f"LLBC:{name}": body.encode() for name, body in bodies.items()})
    return "".join(
        f"{sha256(body).hexdigest()}  {name}\n" for name, body in sorted(reviewed.items())
    )


def _phase_list(name: str, body: str, patterns: dict[str, str]) -> str:
    phases = []
    for line in body.splitlines():
        for phase, pattern in patterns.items():
            if re.search(r"^\s*_\d+ = (?:" + pattern + r")", line):
                phases.append("." + phase)
    return f"def {name} : List Phase := [{', '.join(phases)}]"


def _initial_state() -> str:
    """Read the real/imag initialization and computational-basis write in both arms."""
    src = (_ROOT / _STATE).read_text()
    init = extract(src, "try_zero_with_validated_len")
    zeroed = extract(src, "try_zeroed_vec")
    if not re.search(r"values\.resize\(len, T::default\(\)\);", zeroed):
        raise ValueError("expected the same-length zero-filled primitive planes")
    rows = []
    for bits in ("32", "64"):
        dtype = f"f{bits}"
        signature = (
            f"Precision::F{bits} => {{"
            f"let mut re = try_zeroed_vec::<{dtype}>(len)?;"
            "re[@index@] = @value@.0;"
            f"Ok(Self {{ storage: StateVectorStorage::F{bits} {{"
            f"re, im: try_zeroed_vec::<{dtype}>(len)?, }}, }}) }}"
        )
        pattern = (
            re.escape(signature.replace(" ", ""))
            .replace("@index@", r"(\d+)")
            .replace("@value@", r"(\d+)")
        )
        ((index, value),) = re.findall(pattern, re.sub(r"\s+", "", init))
        rows.append(f"def initial{bits} : Prod Nat (Prod Nat Nat) := ({index}, {value}, 0)")
    return "\n".join(rows)


def _selector() -> str:
    """Lower the checked threshold multiply and first strict crossing."""
    source = (_ROOT / _MEASUREMENT).read_text()
    select = extract(source, "select_measurement_outcome")
    advance = extract(source, "advance_distribution")
    (multiply,) = re.findall(r"let mut threshold = next_random\(rng\) (\*) total;", select)
    (compare,) = re.findall(r"if positive && \*threshold (<|<=) probability \{", advance)
    return (
        f"def sourceThreshold (draw total : Rat) : Rat := draw {multiply} total\n"
        f"def sourceCrosses (threshold weight : Rat) : Bool := decide (threshold {compare} weight)"
    )


def _model(bodies: dict[str, str]) -> str:
    (published,) = re.findall(r"^\s*(_\d+) = move counts$", bodies["run_shots"], re.M)
    outer = _phase_list(
        "requestPhases",
        bodies["run_shots"],
        {
            "seed": r"initialize_rng\(",
            "repeat": "try_each_shot<",
            "validate": r"validate\(",
            "publish": re.escape(f"Result::Ok {{ _0: move {published} }}"),
        },
    )
    # The one zero-words/state allocation is before the precision match.
    # Read each arm's visit and count, rather than letting the final arm win.
    shot = bodies["shot"]
    base_patterns = {
        "reserveWords": r"try_reserve_vec<u64>\(",
        "zeroWords": r"resize<[^\n]+const 0u64\)",
        "zeroState": r"try_zero_with_validated_len\(",
    }
    arms = list(re.finditer(r"^\s*_[0-9]+ = try_gates<'", shot, re.M))
    if len(arms) != 2:
        raise ValueError("each precision must visit the live gate list exactly once")
    shots = [
        _phase_list(
            "shot" + label + "Phases",
            shot[: arms[0].start()] + shot[arm.start() : end],
            {
                **base_patterns,
                "visit": "try_gates<'",
                "count": "increment_sparse_count<'",
            },
        )
        for label, arm, end in (("32", arms[0], arms[1].start()), ("64", arms[1], len(shot)))
    ]
    measures = [
        _phase_list(
            "measure" + tag + "Phases",
            bodies["measure_f" + tag],
            {
                "select": f"sample_measurement_f{tag}<'",
                "collapse": f"collapse_measurement_f{tag}<'",
                "write": "write_measurement_outcome<'",
            },
        )
        for tag in ("32", "64")
    ]
    gates = _phase_list(
        "gatePhases",
        bodies["measure_f32"] + bodies["measure_f64"],
        {"gate": r"apply_gate_f(?:32|64)<'"},
    )
    _, advance = cpu_rng_source(prefix="source")
    sparse = _phase_list(
        "sparsePhases",
        bodies["increment_sparse_count"],
        {
            "compareKey": "update_existing_count<'",
            "reserveRow": "try_reserve_exact<'",
            "checkRow": re.escape(
                _HEADER.removeprefix("// Full name: ") + "{ShotResourceEstimate}::checked("
            ),
            "appendRow": "push<'",
        },
    )
    # Both the live checked-add helper and its divide callback are
    # fingerprinted above; do not read a possibly cfg-disabled Rust item.
    (adjust,) = re.findall(
        r"^\s*_\d+ = copy _\d+ panic\.- const (\d+)usize$",
        bodies["shot_classical_limb_count"],
        re.M,
    )
    classical = _classical_layout()[1] + (
        f"\ndef sourceLimbCount (width limit : Nat) : Option Nat :=\n"
        f"  if width + (64 - {adjust}) ≤ limit then "
        f"some ((width + (64 - {adjust})) / 64) else none"
    )
    return "\n".join(
        [outer, *shots, *measures, gates, sparse, advance, _initial_state(), _selector(), classical]
    )


def _check_planes(llbc: str) -> None:
    # Follow each mutable slice from storage to the tagged return value.
    # The pinned shot body captures these fields as closure slots 0 and 1.
    (parts,) = re.findall(
        r"^// Full name: qulomb_core::statevector::\{StateVector\}::parts_mut\n(.*?)^\}",
        llbc,
        re.M | re.S,
    )
    for bits in ("32", "64"):
        (outputs,) = re.findall(
            rf"StateVectorPartsMut::F{bits} \{{ re: move (_\d+), im: move (_\d+) \}}", parts
        )
        for field, out in zip(("re", "im"), outputs, strict=True):
            (view,) = re.findall(rf"\b{out} = &mut \(\*(_\d+)\) with_metadata", parts)
            (borrow,) = re.findall(
                rf"\b{view} = deref_mut<'\d+, f{bits}, Global>\(move (_\d+)\)", parts
            )
            (local,) = re.findall(rf"\b{borrow} = &mut \(\*(\w+)\)", parts)
            (origin,) = re.findall(
                rf"\b{local} = &mut \(\(\*_2\) as variant StateVectorStorage::F{bits}\)\.(\w+)",
                parts,
            )
            if origin != field or "_2 = &mut (*self).storage" not in parts:
                raise ValueError("CPU shot storage planes are not in real/imaginary order")


def _writer_input(bodies: dict[str, str]) -> str:
    # Only the expression reaching the writer is variable. Keep the reviewed
    # fingerprints for every other byte, including the Continue projections,
    # plane borrows, captured RNG/key, error edges and both sparse handoffs.
    arms = []
    for bits in ("32", "64"):
        name = "measure_f" + bits
        body = bodies[name]
        (sample,) = re.findall(rf"(_\d+) = sample_measurement_f{bits}<'", body)
        (branch,) = re.findall(
            rf"(_\d+) = impl_Try_for_Result::branch<usize, CoreError>\(move {sample}\)", body
        )
        (value,) = re.findall(
            rf"(\w+) = copy \({branch} as variant ControlFlow::Continue\)\._0", body
        )
        (chosen,) = re.findall(rf"(\w+) = copy {value}$", body, re.M)
        (projection,) = re.findall(
            rf"collapse_measurement_f{bits}<'[^\n]+, move (_\d+)\)$", body, re.M
        )
        if not re.search(rf"^\s*{projection} = copy {chosen}$", body, re.M):
            raise ValueError("collapse must use the successful selection")
        (arg,) = re.findall(
            r"write_measurement_outcome<'\d+, '\d+>\(move _36, move _40, move (_\d+)\)", body
        )
        (operand,) = re.finditer(
            rf"^\s*{arg} = copy {chosen}(?P<xor> \^ const 1usize)?$", body, re.M
        )
        if operand["xor"]:
            bodies[name] = body[: operand.start("xor")] + body[operand.end("xor") :]
        arms.append("chosen ^^^ 1" if operand["xor"] else "chosen")
    return (
        "def writerInput (wide : Bool) (chosen : Nat) : Nat :=\n"
        f"  if wide then {arms[1]} else {arms[0]}"
    )


def _main() -> None:
    _check_public()
    llbc = Path(sys.argv[1]).read_text()
    _check_planes(llbc)
    bodies = _bodies(llbc)
    if sys.argv[2:] == ["--fingerprints"]:
        print(_digest_map(bodies), end="")
        return
    writer = _writer_input(bodies)
    if sys.argv[2:] or _digest_map(bodies) != (_HERE / "cpu-shot-trace.sha256").read_text():
        raise ValueError("changed actual CPU shot control, sparse commit or public boundary")
    template = (_HERE / "CpuShotTrace.lean").read_text()
    (before, after) = template.split("-- INSERT_ACTUAL_CPU_PHASES")
    print(before + _model(bodies) + "\n" + writer + after)


if __name__ == "__main__":
    _main()
