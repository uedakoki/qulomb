"""Check monitor data, child-exit races and notebook budgets without scientific work."""

from __future__ import annotations
import __future__

import ast
import inspect
import json
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chemistry_pilot

PS = "/bin/ps"
PRESSURE = "/usr/bin/memory_pressure"
PARTIAL = {"case": "H2", "status": "preprocessing", "backends": [{"energies": [-1.0]}]}


class MonitorDataTests(unittest.TestCase):
    """Return saved progress and full wall time whenever a running monitor fails."""

    def run_monitor(
        self,
        command: str,
        response: subprocess.CompletedProcess[str] | Exception,
        *,
        saved: bool = True,
        exit_code: int | None = None,
    ) -> tuple[dict[str, object], Mock]:
        """Use an explicitly running child that exits on kill or during sampling."""
        process = Mock(pid=123, returncode=None)
        process.poll.side_effect = lambda: process.returncode
        process.kill.side_effect = lambda: setattr(process, "returncode", -9)

        def launch(args: list[str], **kwargs: object) -> Mock:
            if saved:
                result = (
                    PARTIAL
                    if exit_code is None
                    else {
                        **PARTIAL,
                        "status": "ok" if exit_code == 0 else "stopped",
                        **({"reason": "scientific failure"} if exit_code else {}),
                    }
                )
                chemistry_pilot.write_result(Path(args[args.index("--output") + 1]), result)
            kwargs["stderr"].write("saved stage\n")
            return process

        def monitor(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            if args[0] == command:
                if exit_code is not None:
                    process.returncode = exit_code
                if isinstance(response, Exception):
                    raise response
                return response
            return subprocess.CompletedProcess(
                args, 0, "1024\n" if args[0] == PS else "System-wide memory free percentage: 50%\n"
            )

        with (
            patch.object(chemistry_pilot.subprocess, "Popen", side_effect=launch),
            patch.object(chemistry_pilot.subprocess, "run", side_effect=monitor),
            patch.object(chemistry_pilot.platform, "system", return_value="Darwin"),
            patch.object(chemistry_pilot.time, "perf_counter", side_effect=[10, 10.25, 10.75]),
            patch.object(chemistry_pilot.time, "sleep") as sleep,
        ):
            result = chemistry_pilot.run_bounded("H2")
        sleep.assert_not_called()
        process.wait.assert_called_once_with()
        self.assertEqual(result["case"], "H2")
        self.assertEqual(result["pilot_wall_seconds"], 0.75)
        self.assertEqual(result["diagnostics"], "saved stage\n")
        return result, process

    def test_failures_preserve_partial_or_first_result_and_cleanup(self) -> None:
        """Both monitors reject bad exit/data and retain exception failure contracts."""
        for command in (PS, PRESSURE):
            valid = "1024\n" if command == PS else "System-wide memory free percentage: 50%\n"
            malformed = (
                "unknown" if command == PS else "System-wide memory free percentage: unknown%"
            )
            responses = (
                (subprocess.CompletedProcess([command], 1, valid), "CalledProcessError"),
                (subprocess.CompletedProcess([command], 0, ""), "ValueError"),
                (subprocess.CompletedProcess([command], 0, malformed), "ValueError"),
                (subprocess.TimeoutExpired(command, 1), "TimeoutExpired"),
                (OSError("cannot start monitor"), "OSError"),
            )
            for response, error_name in responses:
                for saved in (False, True):
                    with self.subTest(command=command, error=error_name, saved=saved):
                        result, process = self.run_monitor(command, response, saved=saved)
                        self.assertEqual(result["status"], "stopped")
                        self.assertEqual(result["reason"], f"resource monitor failed: {error_name}")
                        self.assertEqual(
                            result.get("backends"), PARTIAL["backends"] if saved else None
                        )
                        process.kill.assert_called_once_with()

    def test_invalid_readings_do_not_bypass_guards(self) -> None:
        """Reject negative/multiple RSS and missing units or out-of-range free percent."""
        for command, readings in (
            (PS, ("-1", "1_024", "1024\n2048")),
            (
                PRESSURE,
                (
                    "other output",
                    "System-wide memory free percentage: 50",
                    "System-wide memory free percentage: -1%",
                    "System-wide memory free percentage: 101%",
                ),
            ),
        ):
            for reading in readings:
                with self.subTest(command=command, reading=reading):
                    result, process = self.run_monitor(
                        command, subprocess.CompletedProcess([command], 0, reading)
                    )
                    self.assertEqual(result["reason"], "resource monitor failed: ValueError")
                    process.kill.assert_called_once_with()

    def test_child_exit_during_monitoring_keeps_child_result(self) -> None:
        """Missing RSS on exit and any monitor failure after exit do not stop success."""
        for command in (PS, PRESSURE):
            for response in (
                subprocess.CompletedProcess([command], 1, ""),
                subprocess.CompletedProcess([command], 0, ""),
                subprocess.CompletedProcess([command], 0, "malformed"),
                subprocess.TimeoutExpired(command, 1),
                OSError("cannot start monitor"),
            ):
                for exit_code in (0, 1):
                    with self.subTest(command=command, response=response, exit_code=exit_code):
                        result, process = self.run_monitor(command, response, exit_code=exit_code)
                        self.assertEqual(result["status"], "ok" if exit_code == 0 else "stopped")
                        self.assertEqual(
                            result.get("reason"), None if exit_code == 0 else "scientific failure"
                        )
                        self.assertEqual(result["backends"], PARTIAL["backends"])
                        process.kill.assert_not_called()

    def test_valid_threshold_readings_still_stop_running_child(self) -> None:
        """Keep the existing strict RSS/free thresholds and multiline pressure output."""
        for command, reading, reason in (
            (PS, str(4 * 1024**2 + 1), "child RSS exceeded 4 GiB"),
            (
                PRESSURE,
                "header\nSystem-wide memory free percentage: 14%\n",
                "system memory free percentage below 15%",
            ),
        ):
            with self.subTest(command=command):
                result, process = self.run_monitor(
                    command, subprocess.CompletedProcess([command], 0, reading)
                )
                self.assertEqual(result["reason"], reason)
                process.kill.assert_called_once_with()

    def test_monitor_elapsed_is_counted_by_both_notebook_forms(self) -> None:
        """Execute the actual budget cells with a monitor-stopped result and UI mocks."""
        result, _ = self.run_monitor(PS, subprocess.CompletedProcess([PS], 1, ""))
        tree = ast.parse(Path(chemistry_pilot.__file__).with_name("chemistry.py").read_text())
        for form_name in ("chain_form", "water_form"):
            with self.subTest(form=form_name):
                cell = next(
                    node
                    for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and {form_name, "spent", "run_bounded"}.issubset(
                        {arg.arg for arg in node.args.args}
                    )
                )
                cell.decorator_list = []
                namespace = {}
                exec(
                    compile(
                        ast.Module(body=[cell], type_ignores=[]),
                        "chemistry.py",
                        "exec",
                        flags=__future__.annotations.compiler_flag,
                    ),
                    namespace,
                )
                spent = [1199.5]
                run = Mock(return_value=result)
                mo = Mock()

                def stop(condition: bool, *_args: object) -> None:
                    if condition:
                        raise RuntimeError("cell stopped")

                mo.stop.side_effect = stop
                arguments = {name: Mock() for name in inspect.signature(namespace["_"]).parameters}
                arguments.update(json=json, mo=mo, run_bounded=run, spent=spent)
                arguments[form_name] = SimpleNamespace(
                    value={
                        "case": "H2",
                        "steps": 0,
                        "confirm": True,
                        "operation": "full",
                        "evaluation_mode": "raw",
                        "backends": "cpu-f64",
                    }
                )
                namespace["_"](**arguments)
                self.assertEqual(spent[0], 1200.25)
                self.assertEqual(run.call_args.kwargs["seconds"], 0.5)
                with self.assertRaisesRegex(RuntimeError, "cell stopped"):
                    namespace["_"](**arguments)
                run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
