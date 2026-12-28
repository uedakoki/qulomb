"""Project the reached CPU custom diagonal address, with whole caller custody."""

import re
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / name)
    for name in ("noise-source", "pair-index", "gpu-unitary-source", "metal-sequence")
]
from extract_host_state_numbers import check_materialization, check_publication, lower  # noqa: E402
from lower_gpu_density import extract, squash  # noqa: E402

CORE = "crates/qulomb-core/src/"
FFI = "crates/qulomb-python/src/"
CPU = CORE + "simulator/cpu/kernels.rs"
CPU_SEQUENCE = CORE + "simulator/cpu/sequence.rs"
HOST = "../gpu-unitary-source/host.sha256"
RAW = "../measurement-source/terminal_source.sha256"
ABI = "../measurement-source/cpu-shot-abi.sha256"
STATE = "../state-ownership/return_reentry_source.sha256"
ASSEMBLY = "../gate-roundoff/fusion-assembly-source.sha256"


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _active_hash(path: str) -> str:
    (expected,) = [
        line.split()[0]
        for line in (HERE / ASSEMBLY).read_text().splitlines()
        if line.split()[1:] == [path]
    ]
    return expected


def _driver_order(root: Path) -> str:
    # Keep the active module, cursor, bound, Result propagation and increment
    # identical; project only the exact valid alternate subscript as reverse.
    source = (root / CPU_SEQUENCE).read_bytes()
    forward = b"perform(&gates[index])?;"
    backward = b"perform(&gates[gates.len() - 1 - index])?;"
    if (source.count(forward), source.count(backward)) not in {(1, 0), (0, 1)}:
        raise ValueError("unsupported CPU callback subscript")
    if _digest(source.replace(backward, forward)) != _active_hash(CPU_SEQUENCE):
        raise ValueError(f"changed active owned-unitary source: {CPU_SEQUENCE}")
    return "gates.reverse" if backward in source else "gates"


def _require(root: Path, table: str, paths: list[str]) -> None:
    rows = [
        line.split()
        for line in (HERE / table).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    for path in paths:
        (expected,) = [sha for sha, *row in rows if row in ([path], ["file", path, "-"])]
        if _digest((root / path).read_bytes()) != expected:
            raise ValueError(f"changed active owned-unitary source: {path}")


def _check_host_sources(root: Path) -> None:
    # The archived GPU launch predates checked f64 uploads. Use the active
    # admission and assembly receipts for the two shared CPU dependencies.
    _require(root, "../gate-roundoff/rotation-entry.sha256", [CORE + "gate.rs"])
    _require(
        root,
        HOST,
        [
            CORE + p
            for p in (
                "circuit.rs",
                "statevector.rs",
                "simulator/fusion/planner.rs",
                "simulator/fusion/assembly.rs",
                "simulator/cpu/execution.rs",
            )
        ]
        + [
            FFI + "circuit.rs",
            "python/qulomb/circuit.py",
            "python/qulomb/simulator.py",
        ],
    )
    _require(
        root,
        ASSEMBLY,
        [
            CORE + p
            for p in (
                "simulator/mod.rs",
                "simulator/plan.rs",
                "simulator/cpu.rs",
                "simulator/cpu/kernels/pair.rs",
                "simulator/fusion/planner/order.rs",
            )
        ],
    )
    _require(
        root, RAW, [FFI + "simulator.rs", FFI + "simulator/core.rs", FFI + "simulator/result.rs"]
    )
    _require(
        root,
        ABI,
        [
            FFI + "lib.rs",
            FFI + "error.rs",
            CORE + "error.rs",
            "python/qulomb/__init__.py",
            "python/qulomb/_error_translation.py",
            "python/qulomb/errors.py",
        ],
    )
    if _digest((root / "python/qulomb/statevector.py").read_bytes()) != (
        "ab9b3a464d5468bc9133f78c9f641cf11cb6f10eb6f54bc4a83265adfeed716e"
    ):
        raise ValueError("changed active raw Python state wrapper")
    _require(root, STATE, [FFI + "statevector.rs", "python/qulomb_quri/convert.py"])


def _diagonal_slots(source: str) -> tuple[str, str]:
    encoder = squash(extract(source, "encode_diagonal_gate"))
    (single,) = re.findall(
        r"gate\.single_qubit_matrix_f64\(\)\{\(0,logical_qubit_mask\(target\)\?,0,0,"
        r"\[\(matrix\.re\[(\d+)\],matrix\.im\[\1\]\),"
        r"\(matrix\.re\[(\d+)\],matrix\.im\[\2\]\),one,one,",
        encoder,
    )
    (double,) = re.findall(
        r"gate\.two_qubit_matrix_f64\(\)\{\(0,logical_qubit_mask\(targets\[0\]\)\?,"
        r"logical_qubit_mask\(targets\[1\]\)\?,0,\[([0-9,]+)\]\.map\("
        r"\|i\|\(matrix\.re\[i\],matrix\.im\[i\]\)\)",
        encoder,
    )
    kernel = squash(extract(source, "apply_diagonal_run_kernel"))
    for selector in (0, 1):
        if (
            f"if(index_low&selector{selector}_low)!=0||(index_high&selector{selector}_high)!=0"
            f"{{phase_index+={1 << selector};}}" not in kernel
        ):
            raise ValueError("changed diagonal phase selector")
    return ",".join(single), double


def _source(root: Path) -> str:
    from public_dense_source import require, shared_call

    _check_host_sources(root)
    core = root / CORE
    cpu = (root / CPU).read_text()
    shared_call(
        cpu,
        (core / "gate.rs").read_text(),
        (core / "simulator/runtime/rotation.rs").read_text(),
        (core / "kernels/single_qubit.rs").read_text(),
        (core / "kernels/two_qubit.rs").read_text(),
    )
    require(
        extract((core / "circuit.rs").read_text(), "try_snapshot_parts"),
        "Gate::UnitaryMatrix(unitary) => Gate::UnitaryMatrix(unitary.clone())",
    )
    require(
        extract(cpu, "launch_state"),
        "while let Some((operation, tail)) = remaining.split_first()",
        "remaining = tail; match operation { LoweredOperation::DiagonalRun(run) => {",
        "launch_diagonal::<F>(client, re, im, len, run.gates())?",
    )
    require(
        extract(cpu, "launch_diagonal"),
        "for gate in gates {encode_diagonal_gate(gate, &mut descriptors, &mut real, &mut imag)?; }",
        "apply_diagonal_run_kernel::launch_unchecked::<F>(",
        "BufferArg::from_raw_parts(selectors, descriptors.len()),"
        "BufferArg::from_raw_parts(phases_re, real.len()),"
        "BufferArg::from_raw_parts(phases_im, imag.len()),len,0,gates.len(),",
    )
    one, two = _diagonal_slots((core / "kernels/diagonal.rs").read_text())
    _require(
        root,
        "../raw-gpu-geometry/admission.sha256",
        [
            CORE + p
            for p in (
                "kernels/diagonal.rs",
                "kernels/single_qubit.rs",
                "kernels/two_qubit.rs",
                "simulator/runtime/rotation.rs",
            )
        ],
    )
    return _projection(_driver_order(root), one, two)


def _projection(walk: str, one: str, two: str) -> str:
    return f"""import UnitaryProof
import Refinement

namespace NativeCpuOwnedUnitary

def diagonalSlot (basis : Nat) (targets : List Nat) : Nat :=
  let i := NativeUnitary.pack basis (targets.map (1 <<< ·))
  match targets.length with
  | 1 => ([{one}] : List Nat)[i]?.getD 0
  | 2 => ([{two}] : List Nat)[i]?.getD 0
  | _ => i * 2^targets.length + i

def twoAddresses (base a b : Nat) : List Nat :=
  [base, base ||| (1 <<< a), base ||| (1 <<< b), base ||| (1 <<< a) ||| (1 <<< b)]

def coefficientSlot (row dim column : Nat) : Nat := row * dim + column

def gateWalk (gates : List G) : List G := {walk}

def genericAddress := UnitaryProof.cpuInsert

def ownerRoute (diagonal : Bool) (arity : Nat) : PlanModel.Family :=
  if diagonal then
    if arity ≤ 2 then .eligible true else .outOfInventory
  else .notDiagonal (arity == 1)

end NativeCpuOwnedUnitary
"""


def _main(root: Path, out: Path) -> None:
    (out / "NativeCpuOwnedUnitary.lean").write_text(_source(root))
    _write_raw_host(root, out)
    diagonal = (root / CORE / "kernels/diagonal.rs").read_text()
    swapped = diagonal.replace("[0, 5, 10, 15]", "[0, 10, 5, 15]")
    negative = out / "swapped"
    negative.mkdir()
    (negative / "NativeCpuOwnedUnitary.lean").write_text(
        _projection(_driver_order(root), *_diagonal_slots(swapped))
    )


def _write_raw_host(root: Path, out: Path) -> None:
    pair = HERE.parent / "pair-index"
    owner = HERE.parent / "state-ownership"
    (out / "OwnedRawHost.lean").write_text(
        "\n".join(
            (
                (pair / "ScalarAngle.lean").read_text(),
                check_materialization(root),
                lower(
                    (root / (FFI + "statevector.rs")).read_text(),
                    (root / "python/qulomb/statevector.py").read_text(),
                ),
                check_publication(root),
                (pair / "HostStateNumbers.lean").read_text(),
                (owner / "RawPublication.lean").read_text(),
            )
        )
    )


if __name__ == "__main__":
    _main(*map(Path, sys.argv[1:]))
