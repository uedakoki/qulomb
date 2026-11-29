"""Exercise resource-monitor failures without running scientific calculations."""

import __future__

import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chemistry_pilot


class LiveOptimizationTests(unittest.TestCase):
    """Exercise the record expression and LIVE plot with no scientific imports."""

    def live_plot(self, result: dict[str, object]) -> Mock:
        """Call only the extracted rendering cell with mocked plotting axes."""
        tree = ast.parse(Path(__file__).with_name("chemistry.py").read_text())
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(child, ast.FunctionDef) and child.name == "live_plot"
                for child in node.body
            )
        )
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        plt = Mock()
        axes = [Mock(), Mock()]
        plt.subplots.return_value = (Mock(), axes)
        namespace["_"](plt)[0](result)
        return axes[1]

    def test_saved_engine_histories_are_plotted_separately(self) -> None:
        """The actual optimization record expression preserves both CPU f64 routes."""
        tree = ast.parse(Path(chemistry_pilot.__file__).read_text())
        record = next(
            node.args[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.slice, ast.Constant)
            and node.func.value.slice.value == "optimization"
        )
        expression = compile(ast.Expression(body=record), "chemistry_pilot.py", "eval")
        result = {"case": "H2", "status": "ok", "backends": [], "optimization": []}
        for engine, errors in (("qulacs", [0.11, 0.09]), ("qulomb", [0.12, 0.08])):
            backend = {
                "engine": engine,
                "device": "cpu",
                "precision": "f64",
                "route_id": f"{engine}-cpu-f64",
                "samples_seconds": [],
            }
            backend["objective_evaluations"] = [{"evaluation_mode": "raw", "energy": errors[-1]}]
            result["backends"].append(backend)
            for iteration, error in enumerate(errors):
                result["optimization"].append(
                    eval(
                        expression,
                        {
                            "engine": engine,
                            "row": backend,
                            "device": "cpu",
                            "precision": "f64",
                            "iteration": iteration,
                            "en": error,
                            "norm": 0.1 if iteration == 0 else 1e-6,
                            "cas": SimpleNamespace(e_tot=0),
                            "time": SimpleNamespace(perf_counter=lambda: 1),
                            "tick": 0,
                            "steps": 2,
                        },
                    )
                )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            chemistry_pilot.write_result(output, result)
            saved = json.loads(output.read_text())
        self.assertEqual(
            [row.get("engine") for row in saved["optimization"]],
            ["qulacs", "qulacs", "qulomb", "qulomb"],
        )
        self.assertEqual(saved["optimization"][-1]["stop_reason"], "gradient threshold reached")
        self.assertFalse(saved["optimization"][-1]["convergence_confirmed"])
        self.assertIn("unconfirmed", saved["optimization"][-1]["status"])
        self.assertIn("unmeasured", saved["optimization"][-1]["reference_validation"])
        self.assertEqual(
            self.live_plot(saved).plot.call_args_list,
            [
                unittest.mock.call([0, 1], [0.11, 0.09], "o-", label="qulacs-cpu-f64 / historical"),
                unittest.mock.call([0, 1], [0.12, 0.08], "o-", label="qulomb-cpu-f64 / historical"),
            ],
        )

    def test_legacy_qulomb_history_does_not_join_qulacs(self) -> None:
        """Missing engine/route fields retain the historical Qulomb fallback."""
        result = {
            "case": "H2",
            "status": "ok",
            "backends": [
                {"engine": "qulacs", "device": "cpu", "precision": "f64", "samples_seconds": []},
                {"device": "cpu", "precision": "f64", "samples_seconds": []},
            ],
            "optimization": [
                {"device": "cpu", "precision": "f64", "iteration": 0, "error_vs_casci": 0.12}
            ],
        }
        self.assertEqual(
            self.live_plot(result).plot.call_args_list,
            [unittest.mock.call([0], [0.12], "o-", label="qulomb-cpu-f64 / historical")],
        )

    def test_recorded_routes_are_not_combined(self) -> None:
        """The RECORDED plot also keeps distinct engine histories separate."""
        tree = ast.parse(Path(__file__).with_name("chemistry.py").read_text())
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and {"mo", "plt", "recorded", "selected", "time"} == {arg.arg for arg in node.args.args}
        )
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        plt = Mock()
        axes = [Mock(), Mock(), Mock()]
        plt.subplots.return_value = (Mock(), axes)
        selected = {
            "case": "H2",
            "backends": [],
            "optimization": [
                {
                    "route_id": route,
                    "device": "cpu",
                    "precision": "f64",
                    "iteration": 0,
                    "error_vs_casci": error,
                }
                for route, error in (("qulacs-cpu-f64", 0.1), ("qulomb-cpu-f64", 0.2))
            ],
        }
        namespace["_"](Mock(), plt, [], selected, SimpleNamespace(perf_counter=lambda: 0))
        self.assertEqual(
            axes[2].plot.call_args_list,
            [
                unittest.mock.call([0], [0.1], "o-", label="qulacs-cpu-f64 / historical"),
                unittest.mock.call([0], [0.2], "o-", label="qulomb-cpu-f64 / historical"),
            ],
        )


class ObjectiveTests(unittest.TestCase):
    """Exercise example-local ratios and actual QURI primitive binding without simulation."""

    def test_same_bound_and_explicit_mode(self) -> None:
        """Raw remains default and both calls share the bound object."""
        bound, operator = object(), object()
        estimator = Mock(side_effect=[SimpleNamespace(value=-4), SimpleNamespace(value=2)] * 2)
        raw = chemistry_pilot.energy_components(estimator, operator, bound)
        normalized = chemistry_pilot.energy_components(estimator, operator, bound, "normalized")
        self.assertEqual(raw["energy"], -4)
        self.assertEqual(normalized["energy"], -2)
        self.assertEqual(normalized["raw_energy_ha"], -4)
        self.assertEqual(normalized["norm_squared"], 2)
        self.assertTrue(all(call.args[1] is bound for call in estimator.call_args_list))
        with self.assertRaisesRegex(ValueError, "raw-identity"):
            chemistry_pilot.energy_components(
                estimator, operator, bound, "normalized", raw_identity=False
            )

    def test_invalid_norm_and_nonfinite_energy(self) -> None:
        """Reject absent, nonfinite and nonpositive norm/energy values."""
        for numerator, denominator in (
            (float("nan"), 1),
            (float("inf"), 1),
            (1, 0),
            (1, -1),
            (1, float("nan")),
            (1, float("inf")),
            (1, None),
            (1, 1j),
            (1j, 1),
            (1e308, 1e-308),
        ):
            with self.subTest(numerator=numerator, denominator=denominator):
                estimator = Mock(
                    side_effect=[
                        SimpleNamespace(value=numerator),
                        SimpleNamespace(value=denominator),
                    ]
                )
                with self.assertRaises(ValueError):
                    chemistry_pilot.energy_components(estimator, object(), object(), "normalized")

    def test_quri_shift_respects_primitive_state(self) -> None:
        """Bind the actual primitive circuit supplied by QURI shift."""
        import math

        from quri_parts.circuit import LinearMappedParametricQuantumCircuit
        from quri_parts.core.estimator import create_general_estimator_from_estimator
        from quri_parts.core.estimator.gradient import create_parameter_shift_gradient_estimator
        from quri_parts.core.operator import PAULI_IDENTITY, pauli_label
        from quri_parts.core.state import ParametricCircuitQuantumState

        circuit = LinearMappedParametricQuantumCircuit(1)
        theta = circuit.add_parameter("theta")
        circuit.add_ParametricRY_gate(0, {theta: 2.0})
        circuit.add_ParametricRY_gate(0, {theta: -0.5})
        state = ParametricCircuitQuantumState(1, circuit)
        seen = []

        def raw(op: object, bound: object) -> SimpleNamespace:
            seen.append(bound)
            angle = sum(g.params[0] for g in bound.circuit.gates)
            return SimpleNamespace(value=2 if op == PAULI_IDENTITY else 2 * math.cos(angle))

        # Extract the actual production objective; it must not capture/rebind the ansatz.
        tree = ast.parse(Path(chemistry_pilot.__file__).read_text())
        objective = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "objective"
        )
        namespace = {
            "energy_components": chemistry_pilot.energy_components,
            "estimator": raw,
            "row": {"objective_evaluations": []},
            "engine": "qulomb",
            "current_candidate": True,
            "evaluation_mode": "normalized",
            "ExactEstimate": lambda value: SimpleNamespace(value=value, error=0),
        }
        exec(
            compile(
                ast.Module(body=[objective], type_ignores=[]),
                "chemistry_pilot.py",
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            namespace,
        )
        general = create_general_estimator_from_estimator(namespace["objective"])
        gradient = create_parameter_shift_gradient_estimator(
            general.concurrent_parametric_estimator
        )
        value = gradient(pauli_label("Z0"), state, [0.2]).values[0].real
        self.assertAlmostEqual(value, -1.5 * math.sin(0.3))
        self.assertEqual(len(seen), 8)
        self.assertTrue(all(seen[i] is seen[i + 1] for i in range(0, len(seen), 2)))

    def test_modes_cannot_be_compared(self) -> None:
        """Do not mix raw and normalized route comparisons."""
        with self.assertRaisesRegex(ValueError, "different evaluation modes"):
            chemistry_pilot.compare_backends(
                [{"evaluation_mode": "raw"}, {"evaluation_mode": "normalized"}]
            )


class RunBoundedTests(unittest.TestCase):
    """Check partial results, child cleanup, and elapsed-time accounting."""

    def test_qulacs_is_not_qulomb_reference(self) -> None:
        """Distinct engines have separate f64 reference columns and thresholds."""
        rows = [
            {"engine": "qulacs", "device": "cpu", "precision": "f64", "energies": [-1.0]},
            {"engine": "qulomb", "device": "metal", "precision": "f32", "energies": [-1.000001]},
        ]
        chemistry_pilot.compare_backends(rows)
        self.assertIsNone(rows[1]["max_error_vs_cpu_f64"])
        self.assertAlmostEqual(rows[1]["max_error_vs_qulacs_f64"], 1e-6)
        rows.append(
            {"engine": "qulomb", "device": "cpu", "precision": "f64", "energies": [-1.000000001]}
        )
        with self.assertRaisesRegex(ValueError, "mismatch"):
            chemistry_pilot.compare_backends(rows)

    def test_energy_only_and_child_thread_limits(self) -> None:
        """Operation and pre-import limits are local to the launched child."""
        process = Mock(returncode=0)
        process.poll.return_value = 0

        def launch(args: list[str], **kwargs: object) -> Mock:
            self.assertEqual(args[args.index("--operation") + 1], "energy-only")
            self.assertEqual(args[args.index("--evaluation-mode") + 1], "raw")
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "1")
            self.assertEqual(kwargs["env"]["QULACS_NUM_THREADS"], "1")
            chemistry_pilot.write_result(Path(args[args.index("--output") + 1]), {"status": "ok"})
            return process

        with (
            patch.object(chemistry_pilot.subprocess, "Popen", side_effect=launch),
            patch.object(chemistry_pilot.time, "perf_counter", side_effect=[1, 2]),
        ):
            result = chemistry_pilot.run_bounded(
                "H2", operation="energy-only", backends=(("qulacs", "f64"),)
            )
        self.assertEqual(result["status"], "ok")
        with self.assertRaises(ValueError):
            chemistry_pilot.run_bounded("H2", operation="energy-only", steps=1)

    def test_normalized_mode_is_forwarded_and_invalid_mode_cannot_launch(self) -> None:
        """Only an explicit supported mode is forwarded to the child."""
        process = Mock(returncode=0)
        process.poll.return_value = 0

        def launch(args: list[str], **_kwargs: object) -> Mock:
            self.assertEqual(args[args.index("--evaluation-mode") + 1], "normalized")
            chemistry_pilot.write_result(Path(args[args.index("--output") + 1]), {"status": "ok"})
            return process

        with patch.object(chemistry_pilot.subprocess, "Popen", side_effect=launch) as child:
            chemistry_pilot.run_bounded("H2", evaluation_mode="normalized")
            self.assertEqual(child.call_count, 1)
            for kwargs in (
                {"evaluation_mode": "automatic"},
                {"operation": "diagnostic", "evaluation_mode": "normalized"},
            ):
                with self.assertRaises(ValueError):
                    chemistry_pilot.run_bounded("water20", seconds=120, **kwargs)
            self.assertEqual(child.call_count, 1)

    def test_child_scientific_failure_reason_is_retained(self) -> None:
        """An outer wrapper must not erase a saved numerical stopping reason."""
        process = Mock(returncode=1)
        process.poll.return_value = 1

        def launch(args: list[str], **_kwargs: object) -> Mock:
            chemistry_pilot.write_result(
                Path(args[args.index("--output") + 1]),
                {"status": "stopped", "reason": "energy mismatch against Qulacs f64"},
            )
            return process

        with (
            patch.object(chemistry_pilot.subprocess, "Popen", side_effect=launch),
            patch.object(chemistry_pilot.time, "perf_counter", side_effect=[1, 2]),
        ):
            result = chemistry_pilot.run_bounded("water20", operation="energy-only")
        self.assertEqual(result["reason"], "energy mismatch against Qulacs f64")

    def test_explicit_order_timeout_retains_metal_energy(self) -> None:
        """Forward the order and preserve a completed value on a later deadline."""
        process = Mock(pid=123, returncode=-9)
        process.poll.side_effect = [None, -9]
        saved = {
            "device": "metal",
            "precision": "f32",
            "energies": [-76.0],
            "norm": 1.0,
            "max_error_vs_cpu_f64": None,
        }

        def launch(args: list[str], **_kwargs: object) -> Mock:
            self.assertEqual(args[args.index("--backends") + 1 :], ["metal-f32", "cpu-f32"])
            chemistry_pilot.write_result(
                Path(args[args.index("--output") + 1]), {"case": "water", "backends": [saved]}
            )
            return process

        with (
            patch.object(chemistry_pilot.subprocess, "Popen", side_effect=launch),
            patch.object(chemistry_pilot.time, "perf_counter", side_effect=[10, 12, 12.1]),
        ):
            result = chemistry_pilot.run_bounded(
                "water", seconds=1, backends=(("metal", "f32"), ("cpu", "f32"))
            )
        self.assertEqual(result["reason"], "wall deadline reached")
        self.assertEqual(result["backends"], [saved])
        self.assertAlmostEqual(result["pilot_wall_seconds"], 2.1)
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with()

    def test_named_reference_and_separate_f32_difference(self) -> None:
        """A later f64 route updates earlier rows; absent f64 remains unmeasured."""
        rows = [
            {"device": "metal", "precision": "f32", "energies": [-1.000001]},
            {"device": "cpu", "precision": "f32", "energies": [-1.000002]},
        ]
        chemistry_pilot.compare_backends(rows)
        self.assertIsNone(rows[0]["max_error_vs_cpu_f64"])
        self.assertIsNone(rows[1]["max_error_vs_cpu_f64"])
        self.assertAlmostEqual(rows[0]["max_difference_vs_cpu_f32"], 0.000001)
        rows.append({"device": "cpu", "precision": "f64", "energies": [-1.0]})
        chemistry_pilot.compare_backends(rows)
        self.assertAlmostEqual(rows[0]["max_error_vs_cpu_f64"], 0.000001)
        self.assertAlmostEqual(rows[1]["max_error_vs_cpu_f64"], 0.000002)
        rows[1]["energies"] = [-1.1]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            chemistry_pilot.compare_backends(rows)

    def test_invalid_order_is_rejected_before_child(self) -> None:
        """Unsupported or duplicate routes cannot launch a scientific process."""
        with patch.object(chemistry_pilot.subprocess, "Popen") as launch:
            for routes in ((), (("metal", "f64"),), (("cpu", "f32"), ("cpu", "f32"))):
                with self.assertRaises(ValueError):
                    chemistry_pilot.run_bounded("H2", backends=routes)
            launch.assert_not_called()

    def test_successful_child_is_not_stopped(self) -> None:
        """Normal completion retains its status and uses the same wall-time return."""
        process = Mock(returncode=0)
        process.poll.return_value = 0

        def launch(args: list[str], **_kwargs: object) -> Mock:
            output = Path(args[args.index("--output") + 1])
            chemistry_pilot.write_result(output, {"case": "H2", "status": "ok"})
            return process

        with (
            patch.object(chemistry_pilot.subprocess, "Popen", side_effect=launch),
            patch.object(chemistry_pilot.time, "perf_counter", side_effect=[10, 10.75]),
        ):
            result = chemistry_pilot.run_bounded("H2")
        self.assertEqual(result["status"], "ok")
        self.assertNotIn("reason", result)
        self.assertEqual(result["pilot_wall_seconds"], 0.75)
        process.kill.assert_not_called()
        process.wait.assert_called_once_with()


class RecordedEnergyTests(unittest.TestCase):
    """Keep saved diagnostics and historical benchmark semantics distinct."""

    def test_saved_endpoint_render_separates_stop_and_reference_confirmation(self) -> None:
        """A saved f64 check is distinct from the Metal stop and model energy gap."""
        tree = ast.parse(Path(__file__).with_name("chemistry.py").read_text())
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and {"recorded_case", "selected"}.issubset(
                {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            )
        )
        self.assertFalse(any(isinstance(node, ast.Div) for node in ast.walk(cell)))
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        rows = json.loads(Path(__file__).with_name("recorded.json").read_text())
        mo = Mock()
        selected = namespace["_"](json, mo, rows, SimpleNamespace(value="H2-current-endpoint"))[0]
        summary = mo.ui.table.call_args.args[0]
        metal, reference = summary[:2]
        self.assertTrue(metal["Metal stop threshold reached"])
        self.assertIsNone(metal["independent f64 ansatz stationarity confirmed"])
        self.assertIsNone(reference["Metal stop threshold reached"])
        self.assertTrue(reference["independent f64 ansatz stationarity confirmed"])
        self.assertEqual(metal["stop reason"], "gradient threshold reached")
        self.assertLess(reference["gradient L2"], 1e-5)
        self.assertGreater(reference["normalized gap vs same-model CASCI / Ha"], 0)
        self.assertEqual(len(selected["optimization"]), 17)
        self.assertEqual(
            selected["optimization"][-1]["parameters"], selected["endpoint_parameters"]
        )
        self.assertFalse(
            selected["numerical_diagnostic"]["endpoint_comparison"]["chemical_accuracy_confirmed"]
        )
        self.assertIn("physical chemical accuracy is not confirmed", selected["validation_scope"])

    def test_current_hydrogen_preserves_missing_hash_and_unmeasured_direction(self) -> None:
        """Three fixed vectors do not acquire historical hashes or fidelity evidence."""
        rows = json.loads(Path(__file__).with_name("recorded.json").read_text())
        current = [
            r for r in rows if r.get("recording_label", "").endswith("-current-fixed-vector")
        ]
        self.assertEqual([r["case"] for r in current], ["H4", "H6", "H8"])
        for row in current:
            diagnostic = row["numerical_diagnostic"]
            self.assertIsNone(diagnostic["direction_comparison"])
            self.assertEqual(diagnostic["statevector_readbacks"], 0)
            self.assertFalse(diagnostic["convergence_confirmed"])
            self.assertEqual(len(row["parameter_sequence"]), 1)
            self.assertEqual(diagnostic["shared_process_counts"]["quantum_circuit_executions"], 9)
        h6 = current[1]["numerical_diagnostic"]
        self.assertIsNone(h6["historical_input_sha256"])
        self.assertIsNone(h6["full_legacy_hash_match"])
        self.assertFalse(h6["old_full_hash_comparison_available"])
        self.assertEqual(h6["saved_fields_hash"], h6["historical_saved_fields_hash"])
        self.assertTrue(current[0]["numerical_diagnostic"]["full_legacy_hash_match"])
        self.assertTrue(current[2]["numerical_diagnostic"]["full_legacy_hash_match"])

    def test_current_water_record_retains_three_distinct_results_and_stop(self) -> None:
        """Saved raw failure, norm/ratio diagnostics and original stop remain distinct."""
        rows = json.loads(Path(__file__).with_name("recorded.json").read_text())
        current = next(r for r in rows if r.get("recording_label") == "water20-current-candidate")
        original = next(r for r in rows if r.get("recording_label") == "water20-qulacs-pilot")
        self.assertEqual(current["inputs"], original["inputs"])
        self.assertEqual(current["parameter_sequence"], original["parameter_sequence"])
        self.assertEqual(current["input_sha256"], original["input_sha256"])
        self.assertIn("raw benchmark FAILED", current["status"])
        reference, metal = current["backends"]
        self.assertFalse(metal["raw_benchmark_pass"])
        self.assertTrue(metal["norm_pass"])
        self.assertTrue(metal["normalized_diagnostic_pass"])
        self.assertGreater(metal["max_error_vs_qulacs_f64"], 2e-5)
        self.assertLess(metal["norm_drift"], 1e-5)
        self.assertLess(metal["normalized_error_vs_qulacs_f64"], 2e-5)
        for backend, seconds in zip(
            (reference, metal), (5.534761084010825, 1.6001612499821931), strict=True
        ):
            self.assertEqual(backend["samples_seconds"], [seconds])
            self.assertEqual(backend["quantum_runs"], 1)
            self.assertAlmostEqual(
                backend["normalized_reference_ha"],
                backend["energies"][0] / backend["norm"],
                places=12,
            )
        diagnostic = current["numerical_diagnostic"]
        self.assertFalse(diagnostic["convergence_confirmed"])
        self.assertFalse(diagnostic["state_normalization_applied"])
        self.assertEqual(diagnostic["pre_quantum_stop"]["quantum_circuit_executions"], 0)
        self.assertFalse(diagnostic["pre_quantum_stop"]["input_matches_saved_metadata"])
        self.assertEqual(
            diagnostic["pre_quantum_stop"]["budget"]["wall_seconds"], 15.386034749972168
        )
        self.assertTrue(diagnostic["input_matches_saved_metadata"])
        self.assertEqual(current["pilot_wall_seconds"], 24.355873249965953)
        self.assertIn("tuple/list", diagnostic["pre_quantum_stop"]["interpretation"])
        self.assertEqual(len(diagnostic["raw_artifact_sha256"]), 10)
        self.assertEqual(
            current["environment"]["example_source_commit"],
            "c09dbeea85994437f8cc807c5e147ef25f89d0f6",
        )
        self.assertEqual(original["status"], "stopped")
        self.assertEqual(original["backends"][1]["samples_seconds"], [1.2069198749959469])

    def test_current_water_render_keeps_raw_fail_visible(self) -> None:
        """The actual RECORDED table shows FAIL/PASS/PASS without new calculation."""
        tree = ast.parse(Path(__file__).with_name("chemistry.py").read_text())
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and {"recorded_case", "selected"}.issubset(
                {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            )
        )
        self.assertFalse(any(isinstance(node, ast.Div) for node in ast.walk(cell)))
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        rows = json.loads(Path(__file__).with_name("recorded.json").read_text())
        mo = Mock()
        selected = namespace["_"](
            json, mo, rows, SimpleNamespace(value="water20-current-candidate")
        )[0]
        summary = mo.ui.table.call_args.args[0]
        metal = next(r for r in summary if r["backend"] == "qulomb-metal-f32")
        self.assertEqual(
            (metal["raw benchmark"], metal["norm check"], metal["normalized diagnostic"]),
            ("FAIL", "PASS", "PASS"),
        )
        self.assertEqual(metal["normalized reference / Ha"], -75.98072093341332)
        self.assertIn("raw benchmark FAILED", selected["status"])

    def test_saved_reference_has_corresponding_raw_norm_provenance(self) -> None:
        """References retain the actual saved energy/norm pair and source hashes."""
        rows = json.loads(Path(__file__).with_name("recorded.json").read_text())
        row = next(
            r for r in rows if r.get("recording_label") == "water20-numerical-diagnostic-completed"
        )
        diagnostic = row["numerical_diagnostic"]
        reference = row["energy_diagnostics"]["qulacs_same_vector"]
        self.assertEqual(reference["raw_energy_ha"], diagnostic["same_state_qulacs_f64_energy"])
        self.assertEqual(reference["norm_squared"], diagnostic["metal_native_norm"])
        self.assertEqual(
            reference["normalized_reference_ha"],
            diagnostic["recorded_scalar_arithmetic"]["quotient_energy_ha"],
        )
        for key in (
            "raw_energy_source",
            "norm_source",
            "reference_source",
            "source_commit",
            "wheel_source_commit",
            "wheel_sha256",
            "input_sha256",
            "vector_sha256",
        ):
            self.assertTrue(reference[key])
        self.assertIsNone(
            row["energy_diagnostics"]["historical_qulomb_same_vector"]["normalized_reference_ha"]
        )
        failed = next(r for r in rows if r.get("recording_label") == "water20-qulacs-pilot")
        self.assertEqual(failed["status"], "stopped")
        self.assertIn("energy mismatch", failed["reason"])
        self.assertNotIn("energy_diagnostics", failed)

    def test_recorded_render_keeps_missing_reference_null_without_division(self) -> None:
        """Rendering reads saved fields without inferring a normalized value."""
        tree = ast.parse(Path(__file__).with_name("chemistry.py").read_text())
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and {"recorded_case", "selected"}.issubset(
                {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            )
        )
        self.assertFalse(any(isinstance(node, ast.Div) for node in ast.walk(cell)))
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        backend = {
            "energies": [-75.98],
            "engine": "qulomb",
            "device": "metal",
            "precision": "f32",
            "status": "failed",
            "samples_seconds": [1],
            "norm": 1.000004,
        }
        row = {
            "case": "water20",
            "status": "failed",
            "backends": [backend],
            "reference": {"energy": -76},
        }
        mo = Mock()
        namespace["_"](json, mo, [row], SimpleNamespace(value="water20"))
        summary = mo.ui.table.call_args.args[0][0]
        self.assertIsNone(summary["normalized reference / Ha"])
        self.assertIn("historical mixed", summary["expectation convention"])


if __name__ == "__main__":
    unittest.main()
