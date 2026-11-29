"""Bounded chemistry calculations for the adjacent marimo notebook.

This is example code, not a library VQE or benchmarking API.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qulomb_quri._estimator_result import ExactEstimate
    from quri_parts.core.estimator import Estimatable, QuantumEstimator
    from quri_parts.core.state import CircuitQuantumState, QuantumStateVector

CASES = ("H2", "H4", "H6", "H8", "H10", "H12", "water", "water20")
BACKENDS = (("cpu", "f64"), ("cpu", "f32"), ("metal", "f32"))
ROUTES = (*BACKENDS, ("qulacs", "f64"))


def validate_candidate() -> dict[str, Any]:
    """Accept only the expected installed preview, without source-tree shadowing."""
    import qulomb
    import qulomb._native
    import qulomb_quri

    preview = json.loads(Path(__file__).with_name("preview.json").read_text())
    if importlib.metadata.version("qulomb") != preview["version"]:
        raise ValueError("Installed Qulomb version is not the expected preview")
    wheel = Path(__file__).parent / ".wheels" / preview["wheel"]
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != preview["wheel_sha256"]:
        raise ValueError("Wheel hash mismatch; build or obtain the documented local preview")
    site_roots = {Path(sysconfig.get_path(kind)).resolve() for kind in ("purelib", "platlib")}
    packages = {
        "qulomb": Path(qulomb.__file__).resolve().parent,
        "qulomb_quri": Path(qulomb_quri.__file__).resolve().parent,
    }
    native = Path(qulomb._native.__file__).resolve()
    if any(directory.parent not in site_roots for directory in packages.values()) or (
        native.parent != packages["qulomb"]
    ):
        raise ValueError(
            "Qulomb must be imported from the installed wheel; source shadowing rejected"
        )
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            package, _, relative = name.partition("/")
            if (
                package in packages
                and relative
                and not name.endswith("/")
                and (packages[package] / relative).read_bytes() != archive.read(name)
            ):
                raise ValueError("Installed source/native does not match candidate wheel")
    native_sha256 = hashlib.sha256(native.read_bytes()).hexdigest()
    if native_sha256 != preview["native_sha256"]:
        raise ValueError("Installed native bytes do not match preview provenance")
    return {
        **preview,
        "installed_version": importlib.metadata.version("qulomb"),
        "native_sha256": native_sha256,
        "imports_from_site_packages": True,
    }


def energy_components(
    estimator: QuantumEstimator[CircuitQuantumState | QuantumStateVector],
    operator: Estimatable,
    bound_state: CircuitQuantumState | QuantumStateVector,
    evaluation_mode: str = "raw",
    *,
    raw_identity: bool = True,
) -> dict[str, Any]:
    """Evaluate H/I on the same bound object without changing its amplitudes."""
    from quri_parts.core.operator import PAULI_IDENTITY

    if evaluation_mode not in ("raw", "normalized"):
        raise ValueError("Unsupported evaluation mode")
    if evaluation_mode == "normalized" and not raw_identity:
        raise ValueError("Normalized mode requires the current raw-identity candidate")
    try:
        numerator = complex(estimator(operator, bound_state).value)
        denominator = (
            complex(estimator(PAULI_IDENTITY, bound_state).value) if raw_identity else None
        )
    except (TypeError, AttributeError) as error:
        raise ValueError("missing energy or norm squared") from error
    if (
        not math.isfinite(numerator.real)
        or not math.isfinite(numerator.imag)
        or abs(numerator.imag) > 1e-6
    ):
        raise ValueError("non-finite or complex energy")
    if denominator is not None and (
        not math.isfinite(denominator.real)
        or not math.isfinite(denominator.imag)
        or abs(denominator.imag) > 1e-6
        or denominator.real <= 0
    ):
        raise ValueError("non-finite or nonpositive norm squared")
    normalized = numerator.real / denominator.real if denominator is not None else None
    if normalized is not None and not math.isfinite(normalized):
        raise ValueError("non-finite normalized energy")
    return {
        "evaluation_mode": evaluation_mode,
        "raw_energy_ha": numerator.real if raw_identity else None,
        "norm_squared": denominator.real if denominator is not None else None,
        "normalized_energy_ha": normalized,
        "energy": normalized if evaluation_mode == "normalized" else numerator.real,
    }


def compare_backends(rows: list[dict[str, Any]]) -> None:
    """Compare only matching completed vectors against explicitly named routes."""
    if len({row.get("evaluation_mode", "raw") for row in rows}) > 1:
        raise ValueError("Cannot compare different evaluation modes")
    f64 = next(
        (
            r
            for r in rows
            if r.get("engine", "qulomb") == "qulomb"
            and (r["device"], r["precision"]) == ("cpu", "f64")
        ),
        None,
    )
    f32 = next(
        (
            r
            for r in rows
            if r.get("engine", "qulomb") == "qulomb"
            and (r["device"], r["precision"]) == ("cpu", "f32")
        ),
        None,
    )
    qulacs_reference = next((r for r in rows if r.get("engine") == "qulacs"), None)
    for row in rows:
        row["max_error_vs_cpu_f64"] = None
        if f64 and row["energies"] and len(row["energies"]) == len(f64["energies"]):
            error = max(abs(a - b) for a, b in zip(row["energies"], f64["energies"], strict=True))
            row["max_error_vs_cpu_f64"] = error
            if error > (1e-10 if row["precision"] == "f64" else 2e-5):
                raise ValueError("energy mismatch against CPU f64")
        row["max_error_vs_qulacs_f64"] = None
        if (
            qulacs_reference
            and row["energies"]
            and len(row["energies"]) == len(qulacs_reference["energies"])
        ):
            error = max(
                abs(a - b)
                for a, b in zip(row["energies"], qulacs_reference["energies"], strict=True)
            )
            row["max_error_vs_qulacs_f64"] = error
            if error > (1e-10 if row["precision"] == "f64" else 2e-5):
                raise ValueError("energy mismatch against Qulacs f64")
        if (row["device"], row["precision"]) == ("metal", "f32"):
            row["max_difference_vs_cpu_f32"] = None
            if f32 and row["energies"] and len(row["energies"]) == len(f32["energies"]):
                difference = max(
                    abs(a - b) for a, b in zip(row["energies"], f32["energies"], strict=True)
                )
                row["max_difference_vs_cpu_f32"] = difference
                if difference > 2e-5:
                    raise ValueError("energy mismatch between CPU f32 and Metal f32")
        values = row.get("gradient", {}).get("values")
        reference = f64.get("gradient", {}).get("values") if f64 else None
        if (
            values is not None
            and reference is not None
            and max(abs(a - b) for a, b in zip(values, reference, strict=True)) > 2e-4
        ):
            raise ValueError("gradient mismatch against CPU f64")


def pilot_parameters(parameters: Sequence[float], qubits: int) -> list[list[float]]:
    """Limit large pilots to one vector; small pilots sample two nearby vectors."""
    first = list(parameters)
    if qubits >= 20:
        return [first]
    return [first, [value + 0.002 for value in first], [value - 0.002 for value in first]]


def write_result(path: Path, result: dict[str, Any]) -> None:
    """Save progress atomically, including before an expensive call."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_bounded(
    case: str,
    *,
    seconds: float = 300,
    steps: int = 0,
    backends: Sequence[tuple[str, str]] = BACKENDS,
    operation: str = "full",
    evaluation_mode: str = "raw",
) -> dict[str, Any]:
    """Run one isolated child with a wall deadline and macOS memory guard."""
    if case not in CASES or not 0 < seconds <= 300 or not 0 <= steps <= 12:
        raise ValueError("Unsupported case, deadline, or step count")
    if steps and case != "H2":
        raise ValueError("Optimization is limited to the H2 checkpoint")
    if (
        not backends
        or len(set(backends)) != len(backends)
        or any(b not in ROUTES for b in backends)
    ):
        raise ValueError("Backend sequence must contain unique supported routes")
    if operation not in ("full", "energy-only", "metadata", "diagnostic") or (
        steps and operation != "full"
    ):
        raise ValueError("Unsupported operation; steps require full")
    if operation == "diagnostic" and (case != "water20" or seconds > 120):
        raise ValueError("The single water20 diagnostic is capped at 120 seconds")
    if evaluation_mode not in ("raw", "normalized") or (
        operation == "diagnostic" and evaluation_mode != "raw"
    ):
        raise ValueError("Unsupported evaluation mode; diagnostic requires raw")
    start = time.perf_counter()
    reason = None
    with tempfile.TemporaryDirectory(prefix="qulomb-chemistry-") as directory:
        output = Path(directory) / "result.json"
        with (Path(directory) / "stderr.txt").open("w+") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).resolve()),
                    case,
                    "--output",
                    str(output),
                    "--seconds",
                    str(seconds),
                    "--steps",
                    str(steps),
                    "--operation",
                    operation,
                    "--evaluation-mode",
                    evaluation_mode,
                    "--backends",
                    *(f"{device}-{precision}" for device, precision in backends),
                ],
                stdout=log,
                stderr=log,
                start_new_session=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "QULACS_NUM_THREADS": "1"},
            )
            try:
                while process.poll() is None:
                    elapsed = time.perf_counter() - start
                    if elapsed >= seconds:
                        reason = "wall deadline reached"
                    elif platform.system() == "Darwin":
                        try:
                            rss = subprocess.run(
                                ["/bin/ps", "-o", "rss=", "-p", str(process.pid)],
                                capture_output=True,
                                text=True,
                                check=False,
                                timeout=1,
                            )
                            rss.check_returncode()
                            rss_value = rss.stdout.strip()
                            if not rss_value.isdecimal():
                                raise ValueError("missing or invalid child RSS")
                            rss_kib = int(rss_value)
                            pressure = subprocess.run(
                                ["/usr/bin/memory_pressure", "-Q"],
                                capture_output=True,
                                text=True,
                                check=False,
                                timeout=1,
                            )
                            pressure.check_returncode()
                            free = re.search(
                                r"^System-wide memory free percentage:\s*(\d+)%\s*$",
                                pressure.stdout,
                                re.MULTILINE,
                            )
                            if free is None or not 0 <= int(free[1]) <= 100:
                                raise ValueError("missing or invalid system memory free percentage")
                            free_percent = int(free[1])
                        except (
                            subprocess.TimeoutExpired,
                            subprocess.CalledProcessError,
                            OSError,
                            ValueError,
                        ) as error:
                            # A finished child may disappear before ps samples its RSS.
                            if process.poll() is not None:
                                break
                            reason = f"resource monitor failed: {type(error).__name__}"
                        else:
                            if rss_kib > 4 * 1024**2:
                                reason = "child RSS exceeded 4 GiB"
                            if free_percent < 15:
                                reason = "system memory free percentage below 15%"
                    if reason:
                        process.kill()
                        break
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
            result = json.loads(output.read_text()) if output.exists() else {"case": case}
            if reason or process.returncode:
                result.update(
                    status="stopped", reason=reason or result.get("reason") or "child failed"
                )
            log.seek(0)
            result["diagnostics"] = re.sub(
                r"/[^\s\"']*/site-packages/", "<sandbox-site-packages>/", log.read()[-3000:]
            ).replace(str(Path(__file__).parent.resolve()), "<notebook-directory>")
    result["pilot_wall_seconds"] = time.perf_counter() - start
    return result


def calculate(
    case: str,
    output: Path,
    seconds: float,
    steps: int,
    backends: Sequence[tuple[str, str]] = BACKENDS,
    operation: str = "full",
    evaluation_mode: str = "raw",
) -> None:
    """Construct RHF/CASCI/JW chemistry and evaluate identical parameter sequences."""
    start = time.perf_counter()
    import numpy as np
    import qulacs_core
    import qulomb

    candidate = validate_candidate()
    from pyscf import gto, lib, mcscf, scf
    from qulomb_quri import convert_circuit, create_vector_estimator
    from quri_parts.chem.mol import ActiveSpace
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
    from quri_parts.circuit.utils.circuit_drawer import draw_circuit
    from quri_parts.core.estimator import create_general_estimator_from_estimator
    from quri_parts.core.estimator.gradient import create_parameter_shift_gradient_estimator
    from quri_parts.core.state import ParametricCircuitQuantumState, QuantumStateVector
    from quri_parts.openfermion.ansatz import KUpCCGSD
    from quri_parts.openfermion.mol import get_qubit_mapped_hamiltonian
    from quri_parts.pyscf.mol import get_spin_mo_integrals_from_mole
    from quri_parts.qulacs.estimator import create_qulacs_vector_estimator
    from quri_parts.qulacs.simulator import evaluate_state_to_vector

    lib.num_threads(1)
    result: dict[str, Any] = {
        "case": case,
        "status": "preprocessing",
        "mode": "LIVE",
        "operation": operation,
        "evaluation_mode": evaluation_mode,
        "backend_sequence": [f"{device}-{precision}" for device, precision in backends],
        "validation_scope": (
            "CPU f64 reference requested; completed values checked by route name"
            if ("cpu", "f64") in backends
            else "Qulomb CPU f64 skipped and unmeasured; Qulacs CPU complex128 is a separate "
            "reference if measured. CASCI is not an exact fixed-ansatz answer or VQE convergence"
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "marimo",
                    "numpy",
                    "pyscf",
                    "openfermion",
                    "matplotlib",
                    "quri-parts-core",
                    "quri-parts-chem",
                    "quri-parts-openfermion",
                    "quri-parts-pyscf",
                    "qulacs",
                    "quri-parts-qulacs",
                )
            },
            "imports_from_site_packages": True,
            "configured_threads": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "QULACS_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "BLIS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                )
            },
            "pyscf_num_threads_requested": 1,
            "numpy_blas": np.show_config(mode="dicts")
            .get("Build Dependencies", {})
            .get("blas", {})
            .get("name"),
            "qulacs_binary": Path(qulacs_core.__file__).name,
            "qulacs_binary_sha256": hashlib.sha256(
                Path(qulacs_core.__file__).read_bytes()
            ).hexdigest(),
            "thread_caveat": (
                "Configured limits do not prove actual OpenMP/BLAS implementation; "
                "one-thread Qulacs is not best possible performance."
            ),
            "qulomb_version": candidate["installed_version"],
            "native_sha256": candidate["native_sha256"],
            "wheel": candidate["wheel"],
            "wheel_sha256": candidate["wheel_sha256"],
            "wheel_source_tree": candidate["source_tree"],
            "build_input_sha256": candidate["build_input_sha256"],
            "example_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "notebook_lock_sha256": hashlib.sha256(
                Path(__file__).with_name("chemistry_current.py.lock").read_bytes()
            ).hexdigest(),
            "environment_script": "chemistry_current.py",
        },
        "backends": [],
        "optimization": [],
    }
    write_result(output, result)

    def budget(predicted: float = 0) -> None:
        if time.perf_counter() - start + predicted >= seconds - 2:
            raise TimeoutError("projected work exceeds remaining pilot budget")

    result["environment"]["notebook_sha256"] = hashlib.sha256(
        (Path(__file__).parent / "chemistry.py").read_bytes()
    ).hexdigest()
    chemistry_start = time.perf_counter()
    if case in ("water", "water20"):
        atom = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"
        basis, electrons, orbitals, core = "6-31g", 8, (10 if case == "water20" else 12), 1
    else:
        count = int(case[1:])
        atom = "; ".join(f"H 0 0 {i * 1.0}" for i in range(count))
        if count == 2:
            atom = "H 0 0 0; H 0 0 0.74"
        basis, electrons, orbitals, core = "sto-3g", count, count, 0
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", charge=0, spin=0, verbose=0)
    hf = scf.RHF(mol).run()
    if not hf.converged:
        raise ValueError("RHF did not converge")
    active = ActiveSpace(
        electrons, orbitals, active_orbs_indices=list(range(core, core + orbitals))
    )
    _, integrals = get_spin_mo_integrals_from_mole(mol, hf.mo_coeff, active)
    operator, mapping = get_qubit_mapped_hamiltonian(active, integrals, sz=0)
    result["chemistry_seconds"] = time.perf_counter() - chemistry_start
    result["inputs"] = {
        "atom_angstrom": atom,
        "basis": basis,
        "charge": 0,
        "spin_2sz": 0,
        "active_electrons": electrons,
        "active_spatial_orbitals": orbitals,
        "active_mo_indices_zero_based": list(range(core, core + orbitals)),
        "frozen_core_spatial_orbitals": core,
        "nuclear_energy": float(mol.energy_nuc()),
        "hamiltonian_constant": float(integrals.const),
        "hf_energy": float(hf.e_tot),
        "mapping": "untapered Jordan-Wigner; alpha/beta interleaved, q0 LSB",
        "ansatz": "1-UpCCGSD, singlet_excitation=True, delta_sz=0, Trotter=1",
        "seed": 526,
        "energy_unit": "Hartree; includes nuclear and frozen-core energy",
    }
    result["pauli_terms"] = len(operator)
    if case == "water20":
        result["inputs"]["excluded_external_virtual_mo_indices_zero_based"] = [11, 12]
    write_result(output, result)
    budget()
    reference_start = time.perf_counter()
    cas = mcscf.CASCI(hf, orbitals, electrons)
    cas.fcisolver.max_cycle = 50
    cas.run()
    if not cas.fcisolver.converged:
        raise ValueError("CASCI reference did not converge")
    result["reference"] = {
        "method": "PySCF CASCI in same RHF active orbitals / Nalpha=Nbeta",
        "energy": float(cas.e_tot),
        "seconds": time.perf_counter() - reference_start,
    }
    construction_start = time.perf_counter()
    circuit = LinearMappedParametricQuantumCircuit(2 * orbitals)
    hf_state = mapping.state_mapper(range(electrons))
    circuit.extend(hf_state.circuit)
    circuit.extend(KUpCCGSD(2 * orbitals, k=1, singlet_excitation=True))
    state = ParametricCircuitQuantumState(2 * orbitals, circuit)
    parameters = np.random.default_rng(526).uniform(-0.01, 0.01, circuit.parameter_count)
    sequence = pilot_parameters(parameters, circuit.qubit_count)
    result["circuit"] = {
        "qubits": circuit.qubit_count,
        "gates": len(circuit.gates),
        "depth": circuit.depth,
        "parameters": circuit.parameter_count,
        "hf_bits": hf_state.bits,
        "f32_statevector_bytes_estimate": 8 * 2**circuit.qubit_count,
        "construction_seconds": time.perf_counter() - construction_start,
    }
    result["parameter_sequence"] = sequence
    result["input_sha256"] = hashlib.sha256(
        json.dumps(
            {
                "inputs": result["inputs"],
                "operator": sorted((str(label), repr(value)) for label, value in operator.items()),
                "parameters": sequence,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    diagonal_hf = sum(
        coefficient.real * (-1) ** sum((hf_state.bits >> index) & 1 for index, _ in label)
        for label, coefficient in operator.items()
        if all(pauli == 3 for _, pauli in label)
    )
    if abs(diagonal_hf - hf.e_tot) > 1e-10:
        raise ValueError("JW determinant HF energy / integral convention mismatch")
    result["hf_diagonal_energy"] = diagonal_hf
    rendering_start = time.perf_counter()
    excerpt = QuantumCircuit(circuit.qubit_count)
    excerpt.extend(state.bind_parameters(parameters).circuit.gates[:12])
    with contextlib.redirect_stdout(io.StringIO()) as drawing:
        draw_circuit(excerpt)
    result["circuit_excerpt_first_12_gates"] = drawing.getvalue()
    result["rendering_seconds"] = time.perf_counter() - rendering_start
    result["timing_definition"] = (
        "Each energy timer includes binding, circuit/operator conversion, state preparation, "
        "execution, synchronization and scalar readback. General vector estimator, not "
        "native-parametric estimator. HF first call separate; "
        "three distinct vectors below 20 qubits; one reference/pair vector at 20-24 qubits. "
        "Fixed backend order. Component kernel/sync times are unmeasured. "
        "Norm readback is a separate untimed correctness check. Chemistry, CASCI, construction "
        "and rendering excluded from energy samples. No full 2^q by 2^q Hamiltonian."
    )
    result["timing_definition"] += (
        " H/I use the same bound-state object inside the timer; raw N, norm D and "
        "normalized R are saved. State amplitudes are not normalized."
    )
    result["gradient_caveat"] = (
        "Normalized shift estimates approximate ideal-circuit gradients, not exact "
        "derivatives of rounded f32 execution. QURI error=0 describes no shot noise, "
        "not a numerical error bound."
    )
    result["status"] = "evaluating"
    if operation == "diagnostic":
        failed = next(
            row
            for row in json.loads((Path(__file__).parent / "recorded.json").read_text())
            if row.get("recording_label") == "water20-qulacs-pilot"
        )
        if case != "water20" or seconds > 120 or result["input_sha256"] != failed["input_sha256"]:
            raise ValueError("Diagnostic must retain the failed water20 input and 120 s cap")
        original_qulacs = failed["backends"][0]["energies"][0]
        original_metal = failed["backends"][1]["energies"][0]
        diagnostic = result["numerical_diagnostic"] = {
            "purpose": "One unnormalized same-state diagnostic; not a benchmark retry",
            "failed_benchmark_source": failed["environment"]["example_source_commit"],
            "failed_benchmark_example_sha256": failed["environment"]["example_sha256"],
            "readback_caveat": (
                "Original benchmark vector was not saved; same input is reconstructed. "
                "Compare native expectation on extracted values to the original energy explicitly."
            ),
            "original_qulacs_circuit_f64_energy": original_qulacs,
            "original_metal_f32_energy": original_metal,
            "normalization_applied": False,
            "stage": "extracting Metal vector via public Simulator.run/to_numpy",
        }
        result["timing_definition"] = "Diagnostic wall only; no performance samples or speed ratio"
        result["validation_scope"] = "No pass reclassification; original failed benchmark preserved"
        write_result(output, result)
        budget()
        simulator = qulomb.Simulator(device="metal", precision="f32")
        vector = simulator.run(convert_circuit(state.bind_parameters(parameters).circuit))
        amplitudes = vector.to_numpy()
        diagnostic["metal_native_norm"] = float(vector.norm())
        promoted = np.asarray(amplitudes, dtype=np.complex128)
        if not np.all(np.isfinite(promoted)) or not np.array_equal(
            promoted, promoted.astype(np.complex64).astype(np.complex128)
        ):
            raise ValueError("Metal amplitudes must be finite and exactly representable as f32")
        diagnostic.update(
            metal_readback_dtype=str(amplitudes.dtype),
            metal_vector_f32_sha256=hashlib.sha256(
                promoted.astype(np.complex64).tobytes()
            ).hexdigest(),
            promoted_vector_norm_squared=float(np.vdot(promoted, promoted).real),
            stage="independent Qulacs f64 expectation on unchanged promoted values",
        )
        write_result(output, result)
        budget()
        same_state = QuantumStateVector(circuit.qubit_count, vector=promoted)
        loaded = evaluate_state_to_vector(same_state).vector
        if not np.array_equal(loaded, promoted):
            raise ValueError("Qulacs input load changed the unnormalized amplitudes")
        diagnostic["qulacs_load_preserves_values"] = True
        same_f64 = float(create_qulacs_vector_estimator()(operator, same_state).value.real)
        diagnostic.update(
            same_state_qulacs_f64_energy=same_f64, stage="native same-state expectation"
        )
        write_result(output, result)
        budget()
        with create_vector_estimator(device="metal", precision="f32") as estimator:
            same_native = float(estimator(operator, same_state).value.real)
        diagnostic.update(
            same_state_native_metal_f32_energy=same_native,
            native_same_minus_original_native=same_native - original_metal,
            native_same_minus_same_f64=same_native - same_f64,
            original_native_minus_same_f64=original_metal - same_f64,
            same_f64_minus_original_qulacs_circuit_f64=same_f64 - original_qulacs,
            stage="one Qulacs circuit f64 vector for raw norm/overlap",
        )
        write_result(output, result)
        budget()
        reference_vector = evaluate_state_to_vector(state.bind_parameters(parameters)).vector
        overlap = np.vdot(reference_vector, promoted)
        diagnostic.update(
            qulacs_circuit_vector_norm_squared=float(
                np.vdot(reference_vector, reference_vector).real
            ),
            raw_overlap_real=float(overlap.real),
            raw_overlap_imag=float(overlap.imag),
            raw_overlap_abs_squared=float(abs(overlap) ** 2),
            raw_vector_l2_difference=float(np.linalg.norm(promoted - reference_vector)),
            overlap_caveat="Raw overlap is unnormalized, not fidelity; no rescaling applied",
            stage="completed",
        )
        if any(not np.isfinite(value) for value in diagnostic.values() if isinstance(value, float)):
            raise ValueError("Non-finite diagnostic result")
        result["status"] = "diagnostic completed; benchmark remains failed"
        write_result(output, result)
        return
    if operation == "metadata":
        result["status"] = "metadata-only; no quantum execution"
        write_result(output, result)
        return
    write_result(output, result)
    for backend, precision in backends:
        engine, device = ("qulacs", "cpu") if backend == "qulacs" else ("qulomb", backend)
        budget(
            max(result["backends"][-1]["samples_seconds"], default=0) if result["backends"] else 0
        )
        row: dict[str, Any] = {
            "device": device,
            "engine": engine,
            "route_id": f"{engine}-{device}-{precision}",
            "state_dtype": "complex128" if precision == "f64" else "complex64",
            "expectation_convention": "raw v†Hv",
            "normalized_reference_ha": None,
            "evaluation_mode": evaluation_mode,
            "objective_evaluations": [],
            "precision": precision,
            "samples_seconds": [],
            "energies": [],
            "status": "running",
            "max_error_vs_cpu_f64": None,
            "energy_stages": [],
        }
        result["backends"].append(row)
        write_result(output, result)
        context = (
            contextlib.nullcontext(create_qulacs_vector_estimator())
            if engine == "qulacs"
            else create_vector_estimator(device=device, precision=precision)
        )
        with context as estimator:
            from qulomb_quri._estimator_result import ExactEstimate

            def objective(
                op: Estimatable,
                bound_state: CircuitQuantumState | QuantumStateVector,
                current_estimator: QuantumEstimator = estimator,
                records: list[dict[str, Any]] = row["objective_evaluations"],
                raw_identity: bool = True,
            ) -> ExactEstimate:
                # QURI binds its passed state, including primitive shifts; never rebind the ansatz.
                components = energy_components(
                    current_estimator,
                    op,
                    bound_state,
                    evaluation_mode,
                    raw_identity=raw_identity,
                )
                records.append(components)
                return ExactEstimate(complex(components["energy"]))

            general = create_general_estimator_from_estimator(objective)

            def energy(
                params: Sequence[float],
                current_estimator: object = general,
                samples: list[float] = row["samples_seconds"],
            ) -> float:
                budget(max(samples, default=0))
                value = current_estimator(operator, state, params).value
                if not np.isfinite(value) or abs(value.imag) > 1e-6:
                    raise ValueError("non-finite or complex energy")
                return float(value.real)

            row["hf_energy"] = diagonal_hf
            row["hf_check"] = "exact JW determinant diagonal vs PySCF (not timed quantum work)"
            if circuit.qubit_count < 20:
                row["stage"] = "quantum_hf_first_call"
                write_result(output, result)
                hf_tick = time.perf_counter()
                hf_energy = energy(np.zeros(circuit.parameter_count))
                row["hf_first_seconds"] = time.perf_counter() - hf_tick
                budget(3 * row["hf_first_seconds"])
                if abs(hf_energy - hf.e_tot) > 2e-5:
                    raise ValueError("HF mapping / integral convention mismatch")
            row["sample_window"] = (
                "varied parameters after quantum HF first call"
                if circuit.qubit_count < 20
                else "first energy for this route in pilot process; no quantum HF warmup"
            )
            row["operator_cache_scope"] = (
                "process-scoped; not shared between pilot children; "
                "earlier routes may warm shared converters; system/driver caches uncontrolled"
            )
            for sequence_index, params in enumerate(sequence):
                row["stage"] = f"sequence_energy_{sequence_index}"
                row["stage_started_seconds"] = time.perf_counter() - start
                row.pop("stage_completed_seconds", None)
                energy_stage = {
                    "index": sequence_index,
                    "started_seconds": row["stage_started_seconds"],
                }
                row["energy_stages"].append(energy_stage)
                write_result(output, result)
                tick = time.perf_counter()
                row["energies"].append(energy(params))
                row.setdefault("energy_components", []).append(row["objective_evaluations"][-1])
                row["samples_seconds"].append(time.perf_counter() - tick)
                row["stage_completed_seconds"] = time.perf_counter() - start
                energy_stage["completed_seconds"] = row["stage_completed_seconds"]
                write_result(output, result)
            try:
                compare_backends(result["backends"])
            finally:
                write_result(output, result)
            row["errors_vs_casci"] = [value - cas.e_tot for value in row["energies"]]
            row["stage"] = "state_norm_readback"
            row["stage_started_seconds"] = time.perf_counter() - start
            row["norm_started_seconds"] = row["stage_started_seconds"]
            row.pop("stage_completed_seconds", None)
            write_result(output, result)
            budget()
            norm_tick = time.perf_counter()
            if engine == "qulacs":
                vector = evaluate_state_to_vector(state.bind_parameters(parameters)).vector
                row["norm"] = float(np.vdot(vector, vector).real)
            else:
                vector = qulomb.Simulator(device=device, precision=precision).run(
                    convert_circuit(state.bind_parameters(parameters).circuit)
                )
                row["norm"] = vector.norm()
            row["norm_seconds"] = time.perf_counter() - norm_tick
            row["stage_completed_seconds"] = time.perf_counter() - start
            row["norm_completed_seconds"] = row["stage_completed_seconds"]
            write_result(output, result)
            if not np.isfinite(row["norm"]) or abs(row["norm"] - 1) > 1e-5:
                raise ValueError("state norm mismatch")
            if engine == "qulacs" and circuit.qubit_count <= 8:
                from quri_parts.core.operator import get_sparse_matrix

                independent = np.vdot(
                    vector, get_sparse_matrix(operator, circuit.qubit_count) @ vector
                )
                row["independent_small_reference"] = {
                    "method": "SciPy sparse Pauli expectation on Qulacs vector; bounded to <=8q",
                    "energy": float(independent.real),
                }
                if abs(independent - row["energies"][0]) > 1e-10:
                    raise ValueError("independent small sparse expectation mismatch")
            if operation == "full" and circuit.qubit_count <= 12:
                row["stage"] = "gradient"
                write_result(output, result)
                tick = time.perf_counter()
                if case == "H2":
                    gradient = create_parameter_shift_gradient_estimator(
                        general.concurrent_parametric_estimator
                    )
                    values = np.asarray(gradient(operator, state, parameters).values).real
                    label = "full QURI parameter-shift gradient"
                    if evaluation_mode == "normalized":
                        label = "normalized shift estimate: approximate ideal-circuit gradient"
                else:
                    # ponytail: one finite-difference coordinate; full gradients need a new budget.
                    budget(2 * max(row["samples_seconds"]))
                    plus, minus = parameters.copy(), parameters.copy()
                    plus[0] += 0.01
                    minus[0] -= 0.01
                    values = np.array([(energy(plus) - energy(minus)) / 0.02])
                    label = "partial numerical gradient: coordinate 0 only, delta=0.01"
                row["gradient"] = {
                    "kind": label,
                    "values": values.tolist(),
                    "gradient_l2": float(np.linalg.norm(values)),
                    "seconds": time.perf_counter() - tick,
                    "full_numerical_energy_calls": 2 * circuit.parameter_count,
                }
                if not np.all(np.isfinite(values)):
                    raise ValueError("non-finite gradient")
                compare_backends(result["backends"])
            else:
                row["gradient"] = {
                    "status": "not executed: energy-only"
                    if operation == "energy-only"
                    else "unmeasured: larger gradient budget deferred"
                }
            if steps:
                for iteration in range(steps):
                    budget(20 * max(row["samples_seconds"]))
                    tick = time.perf_counter()
                    grad = np.asarray(gradient(operator, state, parameters).values).real
                    norm = float(np.linalg.norm(grad))
                    en = energy(parameters)
                    result["optimization"].append(
                        {
                            "engine": engine,
                            "route_id": row["route_id"],
                            "device": device,
                            "precision": precision,
                            "iteration": iteration,
                            "energy": en,
                            **row["objective_evaluations"][-1],
                            "gradient_norm": norm,
                            "gradient_l2": norm,
                            "error_vs_casci": en - cas.e_tot,
                            "seconds": time.perf_counter() - tick,
                            "status": "threshold reached; convergence unconfirmed"
                            if norm < 1e-5
                            else "unfinished",
                            "stop_reason": "gradient threshold reached"
                            if norm < 1e-5
                            else "step limit"
                            if iteration == steps - 1
                            else "continuing",
                            "reference_validation": "unmeasured at optimization endpoint",
                            "convergence_confirmed": False,
                        }
                    )
                    write_result(output, result)
                    if norm < 1e-5:
                        break
                    parameters = parameters - 0.15 * grad
                parameters = np.array(sequence[0])
        row["status"] = "ok"
        row["stage"] = "completed"
        write_result(output, result)
    result["status"] = "ok"
    write_result(output, result)


def main() -> None:
    """Run one pilot child; retain failures alongside completed stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=[f"{d}-{p}" for d, p in ROUTES],
        default=[f"{d}-{p}" for d, p in BACKENDS],
    )
    parser.add_argument(
        "--operation", choices=("full", "energy-only", "metadata", "diagnostic"), default="full"
    )
    parser.add_argument("--evaluation-mode", choices=("raw", "normalized"), default="raw")
    args = parser.parse_args()
    try:
        calculate(
            args.case,
            args.output,
            args.seconds,
            args.steps,
            backends=[tuple(route.split("-")) for route in args.backends],
            operation=args.operation,
            evaluation_mode=args.evaluation_mode,
        )
    except (ValueError, TimeoutError, RuntimeError, TypeError) as error:
        result = (
            json.loads(args.output.read_text()) if args.output.exists() else {"case": args.case}
        )
        result.update(status="stopped", reason=str(error))
        write_result(args.output, result)
        raise


if __name__ == "__main__":
    main()
