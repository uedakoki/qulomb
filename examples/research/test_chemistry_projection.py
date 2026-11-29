"""Check public selection, one-sample plotting and installed-preview guards."""

import ast
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import chemistry_pilot

LABELS = [
    "H2-current-endpoint",
    "H4-current-fixed-vector",
    "H6-current-fixed-vector",
    "H8-current-fixed-vector",
    "water20-current-candidate",
    "water20-qulacs-pilot",
    "water20-numerical-diagnostic-completed",
]


class ProjectionTests(unittest.TestCase):
    """Selected recorded data cannot acquire misleading plot/selector semantics."""

    def test_selection_and_single_environment(self) -> None:
        """The default exists and only the thin launcher owns script metadata."""
        directory = Path(__file__).parent
        rows = json.loads((directory / "recorded.json").read_text())
        self.assertEqual([row["recording_label"] for row in rows], LABELS)
        ui = (directory / "chemistry.py").read_text()
        self.assertNotIn("# /// script", ui)
        self.assertEqual([p.name for p in directory.glob("*.lock")], ["chemistry_current.py.lock"])
        self.assertNotIn("quri-algo", (directory / "chemistry_current.py").read_text())
        tree = ast.parse(ui)
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and {arg.arg for arg in node.args.args} == {"mo", "recorded"}
        )
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        mo = Mock()
        namespace["_"](mo, rows)
        self.assertEqual(mo.ui.dropdown.call_args.kwargs["value"], LABELS[0])

    def test_labeled_hydrogen_uses_exact_single_hi_samples(self) -> None:
        """H4/H6/H8 enter the plot; water/H2 and historical H-only times do not."""
        directory = Path(__file__).parent
        rows = json.loads((directory / "recorded.json").read_text())
        tree = ast.parse((directory / "chemistry.py").read_text())
        cell = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and {arg.arg for arg in node.args.args} == {"mo", "plt", "recorded", "selected", "time"}
        )
        cell.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[cell], type_ignores=[]), "chemistry.py", "exec"), namespace)
        axes = [Mock(), Mock(), Mock()]
        plt = Mock()
        plt.subplots.return_value = (Mock(), axes)
        namespace["_"](Mock(), plt, rows, rows[0], SimpleNamespace(perf_counter=lambda: 0))
        expected = []
        for route in ("qulacs-cpu-f64", "qulomb-cpu-f32", "qulomb-metal-f32"):
            samples = [
                next(b for b in row["backends"] if b["route_id"] == route)["samples_seconds"][0]
                for row in rows[1:4]
            ]
            expected.append(call([8, 12, 16], samples, "o--", label=route + " / one H/I sample"))
        self.assertEqual(axes[0].plot.call_args_list, expected)
        self.assertIn("one sample", axes[0].set.call_args.kwargs["ylabel"])

    def test_no_private_host_path_or_authorization_metadata(self) -> None:
        """Projection excludes operational metadata while scientific hashes remain."""
        text = Path(__file__).with_name("recorded.json").read_text()
        for marker in ('"host":', "/Users/", "task-9/", "continuation_authority"):
            self.assertNotIn(marker, text)
        rows = json.loads(text)
        for row in rows:
            self.assertTrue(row["input_sha256"])
            self.assertTrue(row["environment"]["wheel_sha256"])
            self.assertTrue(row["environment"]["native_sha256"])


class CandidateTests(unittest.TestCase):
    """Use synthetic installed bytes to exercise the guard without science."""

    def test_expected_version_wheel_native_and_no_source_shadowing(self) -> None:
        """Accept matching bytes; reject old versions, changed files and source imports."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            site = directory / "site-packages"
            files = {
                "qulomb/__init__.py": b"public",
                "qulomb/_native.so": b"native",
                "qulomb_quri/__init__.py": b"adapter",
                "qulomb_quri/estimator.py": b"estimator",
            }
            for name, data in files.items():
                path = site / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            wheels = directory / ".wheels"
            wheels.mkdir()
            wheel = wheels / "preview.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                for name, data in files.items():
                    archive.writestr(name, data)
            preview = {
                "version": "0.1.0a1",
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "native_sha256": hashlib.sha256(b"native").hexdigest(),
            }
            (directory / "preview.json").write_text(json.dumps(preview))
            native = SimpleNamespace(__file__=str(site / "qulomb/_native.so"))
            package = SimpleNamespace(__file__=str(site / "qulomb/__init__.py"), _native=native)
            adapter = SimpleNamespace(__file__=str(site / "qulomb_quri/__init__.py"))
            with (
                patch.object(chemistry_pilot, "__file__", str(directory / "chemistry_pilot.py")),
                patch.object(chemistry_pilot.sysconfig, "get_path", return_value=str(site)),
                patch.object(
                    chemistry_pilot.importlib.metadata, "version", return_value="0.1.0a1"
                ) as version,
                patch.dict(
                    sys.modules,
                    {"qulomb": package, "qulomb._native": native, "qulomb_quri": adapter},
                ),
            ):
                self.assertTrue(chemistry_pilot.validate_candidate()["imports_from_site_packages"])
                version.return_value = "0.1.0"
                with self.assertRaisesRegex(ValueError, "version"):
                    chemistry_pilot.validate_candidate()
                version.return_value = "0.1.0a1"
                package.__file__ = str(directory / "python/qulomb/__init__.py")
                with self.assertRaisesRegex(ValueError, "shadowing"):
                    chemistry_pilot.validate_candidate()
                package.__file__ = str(site / "qulomb/__init__.py")
                (site / "qulomb_quri/estimator.py").write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "source/native"):
                    chemistry_pilot.validate_candidate()
                (site / "qulomb_quri/estimator.py").write_bytes(b"estimator")
                wheel.write_bytes(wheel.read_bytes() + b"modified")
                with self.assertRaisesRegex(ValueError, "Wheel hash"):
                    chemistry_pilot.validate_candidate()


if __name__ == "__main__":
    unittest.main()
