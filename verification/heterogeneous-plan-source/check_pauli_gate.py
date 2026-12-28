"""Check the plain Pauli route and project its actual traversal and matrices."""

import os
import re
import subprocess
import sys
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "noise-source"))
from lower_gpu_density import extract  # noqa: E402
from lower_owned_unitary import _digest, _require  # noqa: E402
from quri_pauli import pauli_ids  # noqa: E402

ROOT = HERE.parent.parent
CORE = "crates/qulomb-core/src/"
BRIDGE = "crates/qulomb-python/src/"
CPU = CORE + "simulator/cpu/kernels.rs"
METAL = CORE + "simulator/metal/dispatch.rs"
CUDA = CORE + "simulator/runtime/cuda/kernels.rs"
QURI = "python/qulomb_quri/convert.py"
FORWARD = "targets.iter().zip(paulis)"
REVERSE = "targets.iter().zip(paulis.iter().rev())"


def _guard(code: str, *parts: str) -> None:
    rest = "".join(code.split())
    for part in parts:
        key = "".join(part.split())
        if rest.count(key) != 1:
            raise ValueError(f"changed plain Pauli route: {part}")
        rest = rest.split(key, 1)[1]


def _body(path: str, fn: str) -> str:
    return extract((ROOT / path).read_text(), fn)


def _sources() -> None:
    _require(
        ROOT,
        "../gate-roundoff/rotation-entry.sha256",
        [
            "python/qulomb/__init__.py",
            "python/qulomb/circuit.py",
            CORE + "circuit.rs",
            CORE + "gate.rs",
            CORE + "lib.rs",
            BRIDGE + "circuit.rs",
            BRIDGE + "lib.rs",
        ],
    )
    _require(
        ROOT,
        "../measurement-source/cpu-shot-abi.sha256",
        [
            QURI,
            "python/qulomb/simulator.py",
            "python/qulomb/_error_translation.py",
            "python/qulomb/errors.py",
            "python/qulomb_quri/__init__.py",
            CORE + "error.rs",
            BRIDGE + "error.rs",
            BRIDGE + "simulator.rs",
            BRIDGE + "simulator/core.rs",
        ],
    )
    _require(
        ROOT,
        "../raw-gpu-geometry/admission.sha256",
        [
            CORE + "simulator/" + name
            for name in (
                "metal.rs",
                "metal/execution.rs",
                "metal/runtime.rs",
                "metal/readback.rs",
                "metal/device.rs",
                "plan.rs",
                "runtime.rs",
                "runtime/cuda.rs",
                "runtime/cuda/execution.rs",
            )
        ]
        + [CORE + "kernels/single_qubit.rs", CORE + "kernels/diagonal.rs"],
    )
    _require(
        ROOT,
        "../gate-roundoff/fusion-assembly-source.sha256",
        [
            CORE + "simulator/" + name
            for name in (
                "fusion/planner.rs",
                "cpu/execution.rs",
                "cpu/sequence.rs",
            )
        ],
    )


def _ids() -> dict[int, str]:
    return pauli_ids((ROOT / QURI).read_text())


def _routes() -> None:
    _guard(
        _body(CORE + "gate.rs", "validate_pauli_payload"),
        "if targets.is_empty()",
        "if targets.len() != paulis.len()",
        "for (index, target) in targets.iter().enumerate()",
        "if targets[..index].contains(target)",
    )
    _guard(
        _body(CORE + "circuit.rs", "validate_pauli_targets"),
        "if targets.is_empty() || targets.len() != paulis.len()",
        "if targets[..index].contains(target)",
        "if *target >= n_qubits",
        "return Err(CoreError::QubitOutOfRange(*target));",
    )
    _guard(
        _body(CORE + "circuit.rs", "push"),
        "validate_gate(self.n_qubits, self.n_clbits, &gate)?;",
        ".try_reserve(1)",
        "self.gates.push(gate);",
    )
    _guard(_body(CORE + "circuit.rs", "pauli"), "self.push(Gate::pauli(targets, paulis)?)")
    _guard(
        _body(BRIDGE + "circuit.rs", "pauli"),
        "paulis.into_iter()",
        "collect::<PyResult<Vec<_>>>()?",
        "self.push(Gate::pauli(targets, paulis).map_err(to_py_err)?)",
    )
    _guard(
        _body(METAL, "launch_gate"),
        "launch_gate_with_offset(client, re_handle, im_handle, len, gate, 0, unitary_scratch)",
    )
    _guard(
        _body(METAL, "launch_single_qubit"),
        "let [r00, i00, r01, i01, r10, i10, r11, i11] = matrix.kernel_entries();",
        "BufferArg::from_raw_parts(re_handle.clone(), len),",
        "BufferArg::from_raw_parts(im_handle.clone(), len),",
        "r00, i00, r01, i01, r10, i10, r11, i11,",
    )
    _guard(
        _body(CORE + "simulator/fusion/planner.rs", "diagonal_classification"),
        "Gate::Pauli { paulis, .. } | Gate::PauliRotation { paulis, .. }",
        "if paulis.iter().all(|pauli| *pauli == Pauli::Z) => { DiagonalClassification::Eligible }",
    )
    _guard(
        _body(CORE + "kernels/diagonal.rs", "encode_diagonal_gate").split("Gate::PauliRotation", 1)[
            0
        ],
        "let mask = |targets: &[usize]|",
        "targets.iter().try_fold(0u64, |bits, &target|",
        "logical_qubit_mask(target).map(|bit| bits | bit)",
        "let one = (1.0, 0.0);",
        "Gate::Pauli { targets, .. } => (1, mask(targets)?, 0, 0, [one, (-1.0, 0.0), one, one])",
    )
    _guard(
        _body(CPU, "launch"),
        "if let Some((target, matrix)) = gate.single_qubit_matrix_f64()",
        "return launch_single::<F>(client, re, im, len, index(target)?, matrix);",
    )


def _metal_arm(source: str) -> str:
    return (
        extract(source, "launch_gate_with_offset")
        .split("Gate::Pauli { targets, paulis } => {", 1)[1]
        .split("Gate::MultiControlled", 1)[0]
    )


def _active(path: str, manifest: str, source: str, roles: list[str]) -> None:
    rows = (HERE / ".." / manifest).read_text().splitlines()
    (expected,) = [row.split()[0] for row in rows if row.split()[1:] == [path]]
    # Mask only the recognized negative inside each active plain-Pauli body,
    # never a similarly named zip in a rotation, an alias or a cfg decoy.
    normalized = source
    for role in roles:
        if normalized.count(role) != 1:
            raise ValueError(f"ambiguous active plain Pauli route: {path}")
        normalized = normalized.replace(role, role.replace(REVERSE, FORWARD), 1)
    if _digest(normalized.encode()) != expected:
        raise ValueError(f"changed active plain Pauli source: {path}")


def _plane(values: str) -> list[int]:
    if values.strip() == "0.0; 4":
        return [0] * 4
    terms = [v.strip() for v in values.split(",")]
    if len(terms) != 4 or any(t not in {"0.0", "1.0", "-1.0"} for t in terms):
        raise ValueError("unsupported symbolic Pauli coefficient")
    return [int(float(x)) for x in terms]


def _extract(name: str, code: str, launcher: str) -> tuple[bool, dict[str, list[tuple[int, int]]]]:
    if (code.count(FORWARD), code.count(REVERSE)) not in {(1, 0), (0, 1)}:
        raise ValueError("expected one actual zipped plain Pauli visit")
    visit = REVERSE if REVERSE in code else FORWARD
    if name in ("cpu32", "cpu64", "cuda"):
        if name == "cuda":
            _guard(
                code, visit, "let factor = match pauli", "factor.single_qubit_matrix()", launcher
            )
        else:
            _guard(code, visit, "let factor = match axis", launcher)
        factors = re.findall(r"Pauli::([XYZ]) => Gate::([XYZ]) \{ target \}", code)
        if [label for label, _ in factors] != ["X", "Y", "Z"]:
            raise ValueError("unexpected Pauli factor selection")
        # Gate::single_qubit_matrix narrows the standard Gate rows. All
        # admitted symbolic entries (0 and ±1) are exactly representable.
        standard = _body(CORE + "gate.rs", "single_qubit_matrix_f64")
        rows = re.findall(
            r"Self::([XYZ]) \{ target \} => Some\(\(\s*\*target,\s*SingleQubitMatrixF64 \{\s*"
            r"re: \[([^]]+)\],\s*im: \[([^]]+)\],\s*\}",
            standard,
        )
        named = {k: list(zip(_plane(r), _plane(i), strict=True)) for k, r, i in rows}
        return REVERSE in code, {label: named[gate] for label, gate in factors}
    _guard(code, visit, "let matrix = match pauli", launcher)
    matrices = {}
    for label, reals, imags in re.findall(
        r"Pauli::([XYZ])\s*=>\s*SingleQubitMatrix(?:F64)?\s*\{\s*"
        r"re: \[([^]]+)\],\s*im: \[([^]]+)\],\s*\}",
        code,
    ):
        if label in matrices:
            raise ValueError("duplicate Pauli label arm")
        matrices[label] = list(zip(_plane(reals), _plane(imags), strict=True))
    if matrices.keys() != {"X", "Y", "Z"}:
        raise ValueError("expected all three actual matrix arms")
    return REVERSE in code, matrices


def project() -> str:
    """Return the accepted live Pauli dispatch projection."""
    _sources()
    _routes()
    cpu = (ROOT / CPU).read_text()
    metal = (ROOT / METAL).read_text()
    cpu_arm = extract(cpu, "launch").split("Gate::Pauli { targets, paulis } => {", 1)[1]
    cpu_arm = cpu_arm.split("Gate::Measurement", 1)[0]
    metal_arm = _metal_arm(metal)
    cuda = (ROOT / CUDA).read_text()
    cuda_arm = extract(cuda, "launch_gate").split("Gate::Pauli { targets, paulis } => {", 1)[1]
    cuda_arm = cuda_arm.split("Gate::PauliRotation", 1)[0]
    _active(CUDA, "raw-gpu-geometry/admission.sha256", cuda, [cuda_arm])
    _active(CPU, "heterogeneous-plan-source/host.sha256", cpu, [cpu_arm])
    _require(ROOT, "host.sha256", [CORE + "simulator/cpu.rs"])
    _active(METAL, "raw-gpu-geometry/admission.sha256", metal, [metal_arm])
    definitions = [
        "namespace NativePlainPauli",
        "inductive Backend where | cpu32 | cpu64 | metal | cuda",
        "inductive Factor where | x | y | z deriving DecidableEq, Repr",
    ]
    tables = []
    for name, code, launch in (
        ("cpu32", cpu_arm, "launch::<F>(client, re, im, len, &factor, target_offset)?;"),
        ("cpu64", cpu_arm, "launch::<F>(client, re, im, len, &factor, target_offset)?;"),
        (
            "cuda",
            cuda_arm,
            "launch_pauli_pair(context, buffers, len,"
            "offset_qubit(target, target_offset)?, matrix,)?;",
        ),
        (
            "metal",
            metal_arm,
            "launch_single_qubit(client, re_handle, im_handle, len,"
            "offset_qubit(target, target_offset)?, matrix,)?;",
        ),
    ):
        backward, matrices = _extract(name, code, launch)
        order = "labels.reverse" if backward else "labels"
        definitions.append(f"def {name}Order (labels : List Factor) := {order}")
        tables.extend(f"  | .{name}, .{f.lower()} => {row}" for f, row in matrices.items())
    ids = [f"  | {n} => some .{label.lower()}" for n, label in _ids().items()]
    return "\n".join(
        [
            *definitions,
            "def sourceId : Nat → Option Factor",
            *ids,
            "  | _ => none",
            "def matrix : Backend → Factor → List (Prod Int Int)",
            *tables,
            "end NativePlainPauli",
        ]
    )


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir()
    version = subprocess.check_output(["lean", "--version"], text=True)
    (out / "lean-version.txt").write_text(version)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("plain Pauli proof requires Lean 4.36.0")
    diagonal = HERE.parent / "gpu-diagonal-source"
    compile_env = dict(os.environ, LEAN_PATH=str(out))
    (out / "NativeDiagonal.lean").write_text(run_path(str(diagonal / "lower.py"))["lower"](ROOT))
    (out / "DiagonalProof.lean").write_bytes((diagonal / "DiagonalProof.lean").read_bytes())
    for name in ("NativeDiagonal", "DiagonalProof"):
        subprocess.run(
            ["lean", "-DwarningAsError=true", "-o", f"{name}.olean", f"{name}.lean"],
            cwd=out,
            env=compile_env,
            check=True,
        )
    path = out / "PlainPauli.lean"
    path.write_text(
        "import Lean.Elab.Command\nimport Lean.Util.CollectAxioms\nimport DiagonalProof\n"
        + project()
        + "\n"
        + (HERE.parent / "pair-index/PairIndex.lean").read_text()
        + "\n"
        + (HERE / "PlainPauli.lean").read_text()
    )
    (out / "source.txt").write_bytes(
        subprocess.check_output(["git", "-C", str(ROOT), "show", "-s", "--format=%H %T %P", "HEAD"])
    )
    raise SystemExit(
        subprocess.run(
            ["lean", "-DwarningAsError=true", str(path)], env=compile_env, check=False
        ).returncode
    )
