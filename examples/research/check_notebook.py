"""Headless notebook guard and optional tiny installed-wheel scientific check."""

import argparse
import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from chemistry_pilot import pilot_parameters, run_bounded


def main() -> None:
    """Prove rendering never invokes a pilot and optionally check H2 numerics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    check = unittest.TestCase()
    parameters = [0.01, -0.01]
    for qubits in (20, 24):
        check.assertEqual(pilot_parameters(parameters, qubits), [parameters])
    check.assertEqual(
        pilot_parameters(parameters, 16),
        [parameters, [0.012, -0.008], [0.008, -0.012]],
    )
    print("PASS: 20/24-qubit scheduling retains only the reference/pair vector")
    directory = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("chemistry_notebook", directory / "chemistry.py")
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Rendering attempted a heavy pilot")

    import chemistry_pilot

    chemistry_pilot.run_bounded = forbidden
    chemistry_pilot.calculate = forbidden
    _, definitions = notebook.app.run()
    check.assertEqual(definitions["selected"]["case"], "H2")
    check.assertEqual(definitions["spent"], [0.0])
    print("PASS: unsubmitted forms render recorded data without a pilot")
    for row in definitions["recorded"]:
        _, selected_definitions = notebook.app.run(
            defs={"recorded_case": SimpleNamespace(value=row["recording_label"])}
        )
        check.assertEqual(selected_definitions["selected"], row)
        check.assertEqual(selected_definitions["spent"], [0.0])
    print("PASS: all seven recorded selections/plots/downloads execute zero science")
    if args.tiny:
        result = run_bounded("H2", seconds=60, steps=2)
        (directory / "live-h2-preview.json").write_text(json.dumps(result, indent=2) + "\n")
        check.assertEqual(result["status"], "ok", result.get("reason"))
        check.assertEqual(len(result["backends"]), 3)
        check.assertAlmostEqual(result["reference"]["energy"], -1.137283834488502, places=10)
        check.assertGreater(len(result["optimization"]), 0)
        print("PASS: tiny RHF/CASCI/gradient/optimization on CPU f64/f32 and Metal f32")


if __name__ == "__main__":
    main()
