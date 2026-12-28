"""Check that a partial or substituted device matrix cannot pass."""

import os
import unittest
from contextlib import redirect_stderr
from io import StringIO
from subprocess import CalledProcessError
from unittest.mock import patch
from xml.etree import ElementTree

from observe import APPLE, COMMON, LINUX, check_results, main, matrix_names


class MatrixTests(unittest.TestCase):
    """Enforce all required device and precision pairs."""

    def test_required_cells(self) -> None:
        """Reject absent, skipped, failed, duplicated and substituted observations."""
        for matrix, size, required in (
            (LINUX, 54, "test_vm[vulkan-f64]"),
            (APPLE, 27, "test_vm[metal-f32]"),
        ):
            names = matrix_names(matrix)
            self.assertEqual(len(names), size)
            others = [ElementTree.Element("testcase", name=n) for n in names - {required}]
            case = ElementTree.Element("testcase", name=required)
            check_results([*others, case], names)
            for replacement in (
                [],
                [others[0]],
                [case, case],
                [ElementTree.Element("testcase", name="test_vm[metal-f64]")],
                [ElementTree.Element("testcase", name="test_vm[vulkan-f32]")],
            ):
                with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                    check_results(others + replacement, names)
            for status in ("skipped", "failure", "error"):
                case = ElementTree.Element("testcase", name=required)
                ElementTree.SubElement(case, status)
                with self.subTest(status=status), self.assertRaises(ValueError):
                    check_results([*others, case], names)

    @patch.dict(os.environ, clear=True)
    @patch("sys.argv", ["observe", "--apple-matrix"])
    @patch("observe.version", lambda package: "0.30.0")
    def test_apple_selection(self) -> None:
        """Select the supported Apple cells and propagate pytest failures."""
        names = [
            f"{test}[{pair}]" for test in COMMON for pair in ("cpu-f32", "cpu-f64", "metal-f32")
        ]
        failure = CalledProcessError(1, "pytest")
        with (
            patch("subprocess.run", side_effect=failure) as run,
            self.assertRaises(CalledProcessError),
        ):
            main()
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_args.kwargs["env"]["QULOMB_TEST_PRECISION_DEVICES"], "cpu,metal")
        self.assertCountEqual(
            run.call_args.args[0][4:-1],
            ["tests/quri/test_vm.py"]
            + [f"tests/quri/test_simulation_precision.py::{name}" for name in names],
        )

    def test_exclusive_options(self) -> None:
        """Reject requests to run both matrices."""
        with patch("sys.argv", ["observe", "--apple-matrix", "--linux-matrix"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
