"""Interactive H-chain scaling and frozen-core water chemistry pilots."""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full")


@app.cell
def _() -> tuple[object, ...]:
    """Load rendering tools and recorded data without computing chemistry."""
    import importlib.metadata
    import importlib.util
    import json
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    from chemistry_pilot import run_bounded

    notebook_dir = Path(mo.notebook_location())
    recorded = json.loads((notebook_dir / "recorded.json").read_text())
    spent = [0.0]
    runtime_environment = {
        "python": sys.version,
        "qulomb_version": importlib.metadata.version("qulomb"),
        "qulomb_import": Path(importlib.util.find_spec("qulomb").origin).name,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("marimo", "numpy", "pyscf", "quri-parts-core", "openfermion")
        },
    }
    mo.output.append(mo.accordion({"LIVE notebook environment": mo.json(runtime_environment)}))
    return json, mo, notebook_dir, plt, recorded, run_bounded, spent, time


@app.cell
def _(mo: object) -> tuple[object, ...] | None:
    """Explain controls and numerical conventions."""
    mo.md("""
    # Chemistry on CPU and Metal

    **H4-H12 / STO-3G (8-24 untapered JW qubits)** and a concrete
    **H2O / 6-31G frozen-core CAS(8e,12o), 24-qubit** candidate, using 1-UpCCGSD.
    GPU advantage is a measurement to make. Default view: **RECORDED** results.
    Forms run **LIVE** native calculations; opening, plotting and HTML export run no chemistry.

    CPU f64 is the numerical reference. CPU f32 and actual Metal f32 use identical
    Hamiltonian, circuit and parameter sequences. Total energies include nuclear and
    frozen-core contributions. CASCI uses the same RHF orbitals and electron/spin sector.

    Each pilot stops after 5 minutes, projected budget overrun, numerical mismatch,
    child RSS above 4 GiB or macOS memory pressure. The session pilot budget is 20 minutes.
    Full VQE optimization is limited to H2; larger-run budgets remain deferred.
    These are QURI Parts chemistry examples. LIVE resource guards are supported on
    macOS arm64 / Python 3.13; Linux LIVE support is unverified.

    Raw expectation is v†Hv; a normalized reference is raw energy divided by the
    corresponding v†v. Select normalized explicitly in a LIVE form; raw is the default.
    Normalized LIVE requires the documented current candidate launcher.
    No input is normalized automatically. Some historical recorded artifacts mixed
    identity=1 with raw non-identity terms, so those scalars must not simply be
    divided by norm. Current LIVE uses the validated raw-identity preview artifact.
    Saved references include raw/norm provenance; missing
    pairs remain null (unmeasured). The water20 benchmark remains FAILED.
    Normalized shift gradients approximate the ideal-circuit gradient, not the exact
    derivative of rounded f32 execution. A gradient L2 below 1e-5 stops the trace;
    scientific convergence remains unconfirmed without endpoint reference validation.
    """)
    return


@app.cell
def _(mo: object) -> tuple[object, ...] | None:
    """Confirm inputs with separate H-chain and water forms."""
    chain_form = mo.ui.dictionary(
        {
            "case": mo.ui.dropdown(
                ["H2", "H4", "H6", "H8", "H10", "H12"], value="H2", label="Hydrogen chain"
            ),
            "steps": mo.ui.slider(
                0, 12, value=0, label="H2 optimization steps (0 for larger chains)"
            ),
            "operation": mo.ui.dropdown(
                ["full", "energy-only"],
                value="full",
                label="Operation (energy-only skips gradients)",
            ),
            "evaluation_mode": mo.ui.dropdown(
                ["raw", "normalized"], value="raw", label="Evaluation mode"
            ),
            "backends": mo.ui.dropdown(
                ["cpu-f64,cpu-f32,metal-f32", "qulacs-f64,cpu-f64,cpu-f32,metal-f32"],
                value="cpu-f64,cpu-f32,metal-f32",
                label="Engine routes / order",
            ),
        }
    ).form(submit_button_label="Run H-chain pilot", show_clear_button=True)
    water_form = mo.ui.dictionary(
        {
            "confirm": mo.ui.checkbox(
                label="Run selected frozen-core water candidate (may stop at budget)"
            ),
            "case": mo.ui.dropdown(
                ["water", "water20"], value="water", label="Active space: water24q or water20q"
            ),
            "operation": mo.ui.dropdown(
                ["full", "energy-only", "metadata"],
                value="full",
                label="Operation (metadata runs no quantum work)",
            ),
            "evaluation_mode": mo.ui.dropdown(
                ["raw", "normalized"], value="raw", label="Evaluation mode (H2 evidence only)"
            ),
            "backends": mo.ui.dropdown(
                [
                    "cpu-f64,cpu-f32,metal-f32",
                    "metal-f32,cpu-f32",
                    "qulacs-f64,metal-f32",
                    "qulacs-f64,metal-f32,cpu-f64,cpu-f32",
                ],
                value="cpu-f64,cpu-f32,metal-f32",
                label="Engine routes / order (Qulacs f64 differs from Qulomb f64)",
            ),
        }
    ).form(submit_button_label="Run H2O pilot", show_clear_button=True)
    mo.hstack([chain_form, water_form])
    return chain_form, water_form


@app.cell
def _(
    live_plot: object,
    chain_form: object,
    json: object,
    mo: object,
    run_bounded: object,
    spent: object,
) -> tuple[object, ...] | None:
    """Run only when the H-chain form is submitted."""
    mo.stop(chain_form.value is None)
    mo.stop(
        chain_form.value["steps"] and chain_form.value["case"] != "H2",
        mo.md("Optimization is limited to H2."),
    )
    mo.stop(spent[0] >= 1200, mo.md("Session pilot budget exhausted."))
    mo.stop(
        chain_form.value["steps"] and chain_form.value["operation"] != "full",
        mo.md("Use zero steps for energy-only."),
    )
    chain_live = run_bounded(
        chain_form.value["case"],
        seconds=min(300, 1200 - spent[0]),
        steps=chain_form.value["steps"],
        operation=chain_form.value["operation"],
        evaluation_mode=chain_form.value["evaluation_mode"],
        backends=[tuple(route.split("-")) for route in chain_form.value["backends"].split(",")],
    )
    spent[0] += chain_live["pilot_wall_seconds"]
    mo.vstack(
        [
            mo.md("**LIVE H-chain** — completed or stopped stages retained"),
            mo.json(chain_live),
            live_plot(chain_live),
            mo.download(
                data=json.dumps(chain_live, indent=2).encode(),
                filename="live-chain.json",
                label="Download LIVE data",
            ),
        ]
    )
    return


@app.cell
def _(
    json: object,
    live_plot: object,
    mo: object,
    run_bounded: object,
    spent: object,
    water_form: object,
) -> tuple[object, ...] | None:
    """Run only when the water form is submitted with confirmation."""
    mo.stop(water_form.value is None or not water_form.value["confirm"])
    mo.stop(spent[0] >= 1200, mo.md("Session pilot budget exhausted."))
    water_live = run_bounded(
        water_form.value["case"],
        seconds=min(300, 1200 - spent[0]),
        backends=[tuple(route.split("-")) for route in water_form.value["backends"].split(",")],
        operation=water_form.value["operation"],
        evaluation_mode=water_form.value["evaluation_mode"],
    )
    spent[0] += water_live["pilot_wall_seconds"]
    mo.vstack(
        [
            mo.md("**LIVE H2O** — no presumed speedup"),
            mo.json(water_live),
            live_plot(water_live),
            mo.download(
                data=json.dumps(water_live, indent=2).encode(),
                filename="live-water.json",
                label="Download LIVE data",
            ),
        ]
    )
    return


@app.cell
def _(plt: object) -> tuple[object, ...]:
    """Render a LIVE result after the explicitly requested calculation."""

    def live_plot(result: dict[str, object]) -> object:
        """Show completed timing samples and any short optimization history."""
        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        for backend in result.get("backends", []):
            label = backend.get(
                "route_id",
                f"{backend.get('engine', 'qulomb')}-{backend['device']}-{backend['precision']}",
            )
            samples = backend["samples_seconds"]
            if samples:
                ax[0].plot(
                    range(len(samples)),
                    samples,
                    "o-",
                    label=label + " / " + backend.get("evaluation_mode", "historical"),
                )
            history = [
                row
                for row in result.get("optimization", [])
                if row.get(
                    "route_id",
                    f"{row.get('engine', 'qulomb')}-{row['device']}-{row['precision']}",
                )
                == label
            ]
            if history:
                ax[1].plot(
                    [row["iteration"] for row in history],
                    [row["error_vs_casci"] for row in history],
                    "o-",
                    label=label + " / " + backend.get("evaluation_mode", "historical"),
                )
        ax[0].set(
            xlabel="Sequence sample",
            ylabel="Energy evaluation seconds",
            title=f"LIVE {result['case']} / {result['status']}",
        )
        ax[1].set(
            xlabel="Iteration",
            ylabel="Energy - CASCI / Ha",
            title="VQE trace; endpoint convergence unconfirmed",
        )
        if any(b["samples_seconds"] for b in result.get("backends", [])):
            ax[0].legend(fontsize=7)
        if result.get("optimization"):
            ax[1].legend(fontsize=7)
        fig.tight_layout()
        return fig

    return (live_plot,)


@app.cell
def _(mo: object, recorded: object) -> tuple[object, ...] | None:
    """Select recorded results independently of live calculations."""
    recorded_case = mo.ui.dropdown(
        [row.get("recording_label", row["case"]) for row in recorded],
        value="H2-current-endpoint",
        label="RECORDED case",
    )
    mo.output.replace(recorded_case)
    return (recorded_case,)


@app.cell
def _(
    json: object, mo: object, recorded: object, recorded_case: object
) -> tuple[object, ...] | None:
    """Show circuit, energies, timings, provenance and stop conditions."""
    selected = next(
        row for row in recorded if row.get("recording_label", row["case"]) == recorded_case.value
    )
    _summary = []
    for _backend in selected.get("backends", []):
        _energies = _backend["energies"]
        _last_energy = _energies[-1] if _energies else None
        _summary.append(
            {
                "backend": _backend.get(
                    "route_id", f"qulomb-{_backend['device']}-{_backend['precision']}"
                ),
                "status": _backend["status"],
                "evaluation mode": _backend.get("evaluation_mode", "historical; see convention"),
                "recorded energy / Ha": _last_energy,
                "expectation convention": _backend.get(
                    "expectation_convention",
                    "raw v†Hv"
                    if _backend.get("engine") == "qulacs"
                    else "historical mixed: identity=1 / raw non-identity",
                ),
                "normalized reference / Ha": _backend.get("normalized_reference_ha"),
                "error vs CASCI / Ha": (
                    _last_energy - selected["reference"]["energy"]
                    if _last_energy is not None
                    else None
                ),
                "error vs Qulomb f64 / Ha": (
                    _backend["max_error_vs_cpu_f64"]
                    if _backend.get("max_error_vs_cpu_f64") is not None
                    else "unmeasured"
                ),
                "difference vs Qulomb f32 / Ha": (
                    _backend["max_difference_vs_cpu_f32"]
                    if _backend.get("max_difference_vs_cpu_f32") is not None
                    else "unmeasured"
                ),
                "norm squared (separate check)": _backend.get("norm"),
                "raw benchmark": ("PASS" if _backend["raw_benchmark_pass"] else "FAIL")
                if "raw_benchmark_pass" in _backend
                else "unmeasured",
                "norm check": ("PASS" if _backend["norm_pass"] else "FAIL")
                if "norm_pass" in _backend
                else "unmeasured",
                "normalized diagnostic": (
                    "PASS" if _backend["normalized_diagnostic_pass"] else "FAIL"
                )
                if "normalized_diagnostic_pass" in _backend
                else "unmeasured",
                "normalized diagnostic error vs Qulacs f64 / Ha": _backend.get(
                    "normalized_error_vs_qulacs_f64"
                ),
                "error vs Qulacs f64 / Ha": _backend.get("max_error_vs_qulacs_f64"),
                "sample window": _backend.get("sample_window", "historical; see provenance"),
                "energy samples / s": _backend["samples_seconds"],
                "gradient": _backend.get("gradient", {}).get("kind", "unmeasured"),
                "gradient L2": _backend.get("gradient", {}).get("gradient_l2"),
                "stop reason": _backend.get("stop_reason", "unmeasured"),
                "Metal stop threshold reached": _backend.get("stop_threshold_reached"),
                "independent f64 ansatz stationarity confirmed": _backend.get(
                    "reference_stationarity_confirmed"
                ),
                "normalized gap vs same-model CASCI / Ha": _backend.get(
                    "normalized_gap_vs_casci_ha"
                ),
            }
        )
    for _device, _precision in (("cpu", "f64"), ("cpu", "f32"), ("metal", "f32")):
        if not any(row["backend"] == f"qulomb-{_device}-{_precision}" for row in _summary):
            _summary.append(
                {
                    "backend": f"qulomb-{_device}-{_precision}",
                    "status": "skipped (unmeasured)"
                    if f"{_device}-{_precision}" in selected.get("skipped_backends", [])
                    else "unmeasured",
                    "error vs Qulomb f64 / Ha": "unmeasured",
                    "difference vs Qulomb f32 / Ha": "unmeasured",
                }
            )
    _counts = selected.get("circuit", {})
    mo.vstack(
        [
            mo.md(
                f"## RECORDED {recorded_case.value} — {selected['status']}\n\n"
                + selected.get("reason", "Fixed samples; no large-system convergence claim.")
                + "\n\n"
                + selected.get("stop_stage", "")
                + "\n\n"
                + selected.get("validation_scope", "")
            ),
            mo.hstack(
                [
                    mo.stat(_counts.get(key, "unmeasured"), label=label)
                    for label, key in (
                        ("Qubits", "qubits"),
                        ("Gates", "gates"),
                        ("Depth", "depth"),
                        ("Parameters", "parameters"),
                    )
                ]
            ),
            mo.ui.table(_summary, selection=None),
            mo.accordion(
                {
                    "Saved raw energy / norm / normalized reference (not a benchmark)": mo.json(
                        selected.get(
                            "energy_diagnostics",
                            {"normalized_reference_ha": None, "status": "unmeasured"},
                        )
                    ),
                    "Separate numerical diagnostic (benchmark status retained)": mo.json(
                        selected.get(
                            "numerical_diagnostic", {"status": "No diagnostic in this record"}
                        )
                    ),
                    "Saved optimization trace (no new calculation)": mo.json(
                        selected.get("optimization", [])
                    ),
                    "Forecast (operational ranges, not confidence intervals)": mo.json(
                        selected.get(
                            "forecast", {"status": "No forecast in this historical recording"}
                        )
                    ),
                    "Inputs, raw timings and provenance": mo.json(
                        {
                            key: value
                            for key, value in selected.items()
                            if key not in ("circuit_excerpt_first_12_gates", "optimization")
                        }
                    ),
                    "Circuit excerpt: first 12 gates (labels show indices)": mo.md(
                        "```text\n"
                        + selected.get("circuit_excerpt_first_12_gates", "Not reached")
                        + "\n```"
                    ),
                }
            ),
            mo.download(
                data=json.dumps(selected, indent=2).encode(),
                filename=f"{recorded_case.value}-recorded.json",
                label="Download RECORDED data",
            ),
        ]
    )
    return (selected,)


@app.cell
def _(
    mo: object, plt: object, recorded: object, selected: object, time: object
) -> tuple[object, ...] | None:
    """Plot completed energy samples and H2 optimization history."""
    _tick = time.perf_counter()
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for _route in ("qulacs-cpu-f64", "qulomb-cpu-f32", "qulomb-metal-f32"):
        _rows = [
            (row["circuit"]["qubits"], backend)
            for row in recorded
            if row.get("recording_label")
            in ("H4-current-fixed-vector", "H6-current-fixed-vector", "H8-current-fixed-vector")
            for backend in row["backends"]
            if backend.get("route_id") == _route and backend["samples_seconds"]
        ]
        if _rows:
            axes[0].plot(
                [q for q, _ in _rows],
                [b["samples_seconds"][0] for _, b in _rows],
                "o--",
                label=_route + " / one H/I sample",
            )
    for _route in dict.fromkeys(
        row.get("route_id", f"qulomb-{row['device']}-{row['precision']}")
        for row in selected.get("optimization", [])
    ):
        _history = [
            row
            for row in selected["optimization"]
            if row.get("route_id", f"qulomb-{row['device']}-{row['precision']}") == _route
        ]
        if _history:
            axes[2].plot(
                [row["iteration"] for row in _history],
                [row["error_vs_casci"] for row in _history],
                "o-",
                label=_route + " / " + selected.get("evaluation_mode", "historical"),
            )
    axes[0].set(
        xlabel="Qubits",
        ylabel="End-to-end H/I seconds (one sample)",
        yscale="log",
        title="Recorded H4/H6/H8 fixed vectors; no speedup claim",
    )
    axes[0].legend(fontsize=7)
    _error_key = "max_error_vs_cpu_f64"
    _reference_label = "Qulomb CPU f64"
    if not any(b.get(_error_key) is not None for b in selected.get("backends", [])):
        _error_key = "max_error_vs_qulacs_f64"
        _reference_label = "Qulacs f64"
    _backends = [row for row in selected.get("backends", []) if row.get(_error_key) is not None]
    axes[1].bar(
        [b.get("route_id", f"qulomb-{b['device']}-{b['precision']}") for b in _backends],
        [b[_error_key] for b in _backends],
    )
    axes[1].set(
        ylabel="Absolute energy error / Ha", title=f"{selected['case']} vs {_reference_label}"
    )
    axes[1].tick_params(axis="x", labelrotation=60, labelsize=7)
    if selected.get("case") == "water20" and _backends:
        axes[1].axhline(2e-5, color="red", linestyle="--", label="f32 stopping threshold")
        axes[1].legend(fontsize=7)
    if not _backends:
        axes[1].text(
            0.5, 0.5, "Energy comparison unmeasured", ha="center", transform=axes[1].transAxes
        )
    axes[2].set(
        xlabel="Iteration",
        ylabel="Energy - CASCI / Ha",
        title="Saved VQE status; historical labels retained",
    )
    if selected.get("optimization"):
        axes[2].legend(fontsize=7)
    else:
        axes[2].text(0.5, 0.5, "Optimization unmeasured", ha="center", transform=axes[2].transAxes)
    if selected.get("forecast"):
        axes[2].clear()
        for _index, (_route, _prediction) in enumerate(selected["forecast"]["routes"].items()):
            _center = _prediction.get("center_seconds")
            if _center is None:
                _center = _prediction["energy_allowance_candidate_seconds"]
            axes[2].bar(
                _index - 0.18,
                _center,
                width=0.36,
                color="silver",
                label="Center / candidate allowance" if _index == 0 else None,
            )
            _actual = next(
                (
                    b
                    for b in selected.get("backends", [])
                    if b.get("route_id") == _route and b["samples_seconds"]
                ),
                None,
            )
            if _actual:
                axes[2].bar(
                    _index + 0.18,
                    _actual["samples_seconds"][0],
                    width=0.36,
                    color="teal" if _actual["status"] == "ok" else "red",
                    label="Raw first energy (red: failed check)" if _index == 0 else None,
                )
        axes[2].set_xticks(
            range(len(selected["forecast"]["routes"])),
            selected["forecast"]["routes"],
            rotation=60,
            fontsize=7,
        )
        axes[2].set(
            ylabel="End-to-end energy seconds",
            title="Forecast / measured (no speedup claim)",
            yscale="log",
        )
        axes[2].legend(fontsize=7)
    elif selected.get("operation") == "energy-only" and selected.get("backends"):
        axes[2].clear()
        _completed = [b for b in selected.get("backends", []) if b["status"] == "ok"]
        axes[2].bar(
            [b["route_id"] for b in _completed],
            [b["samples_seconds"][0] for b in _completed if b["samples_seconds"]],
        )
        axes[2].set(
            ylabel="Energy seconds",
            title="Recorded first sample; see timing definition",
            yscale="log",
        )
        axes[2].tick_params(axis="x", labelrotation=60, labelsize=7)
    figure.tight_layout()
    mo.vstack(
        [
            figure,
            mo.md(f"Plot rendering: {time.perf_counter() - _tick:.3f} s. No quantum calculation."),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
