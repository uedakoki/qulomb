# QURI Parts chemistry notebook

[chemistry.py](chemistry.py) shows selected H-chain and frozen-core water records
and explicitly submitted LIVE calculations. The existing scientific helper uses
PySCF RHF/CASCI, QURI Parts chemistry / OpenFermion Jordan-Wigner mapping,
1-UpCCGSD and Qulomb's public vector estimator. There is no QSCI or QURI Algo
integration. Chemistry dependencies belong only to this example's environment.

## Unpublished local preview

The single thin [chemistry_current.py](chemistry_current.py) PEP 723 launcher and
[generated lock](chemistry_current.py.lock) own the environment. The UI has no
competing script metadata/lock. Do not add `--sandbox`; the launcher rejects it.

This candidate is **unpublished**. It uses a genuine local `0.1.0a1` CPU+Metal
wheel built using the existing `just build-metal-wheel` recipe, from projection
tree `7169cbc02ea0cdf157376104467e457e156492cb`. The wheel is ignored and is not
downloaded from PyPI. [preview.json](preview.json) records its actual source tree,
version, wheel/native SHA256 and build-input digest. The later notebook-only
changes do not change the runtime, build, packaging inputs or this wheel's source.
This native macOS 27.0 arm64 / CPython 3.13.13 preview is not a portable release
artifact or a newly measured replacement for the historical records below.
This frozen preview uses QURI Parts 0.27.0; the current package requires 0.28.0 or
newer. Do not use the preview lock with a new release wheel.

Place the matching wheel beside the launcher at:

```text
.wheels/qulomb-0.1.0a1-cp313-cp313-macosx_27_0_arm64.whl
SHA256 ca64cae7d94402574ab62c6a1ef17f7fc048e67a06c8106a9f3decc53f4398a6
```

From this directory, with uv installed (tested 0.11.14):

```bash
shasum -a 256 .wheels/qulomb-0.1.0a1-cp313-cp313-macosx_27_0_arm64.whl
uv lock --check --script chemistry_current.py
uv run --locked --script chemistry_current.py edit
uv run --locked --script chemistry_current.py export html -o chemistry.html
```

The lock uses the relative wheel path and real public-index chemistry dependencies.
The preview wheel must be present even for recorded viewing because the same
launcher owns both modes. Missing or different bytes are a failure, not permission
to bypass pins. For a rebuild, use the root recipe with a CPython 3.13 interpreter
and output to this directory's `.wheels`; record the actual new source/hashes and
explicitly regenerate this same lock. Do not rename an old `0.1.0` wheel.
Final removal of the local override and regeneration/verification from the real
public index remain launch-only tasks after publication; no final PyPI lock is
claimed here.

LIVE accepts only the expected installed version and wheel, checks installed
Python/native bytes against that wheel, rejects source-tree shadowing, and saves
actual candidate/lock/helper provenance. Historical source, input, artifact and
timing hashes in `recorded.json` remain historical; they are not replaced by the
preview hashes.

## Seven selected records

Opening, selecting, plotting, downloading recorded JSON and normal HTML export
perform **zero scientific calculations**. Host/local-path/internal authorization
metadata was projected out. All other selected record fields, including numbers,
failed/unmeasured statuses, thresholds, source/input/artifact hashes and timing
definitions, retain their original values. Projected JSON is not byte-identical
to the private original. Historical producer scripts are not all present; exact
replay of these observations is not promised. The current LIVE helper and viewing
historical records are separate activities.

| Selector | Observation and limits |
| --- | --- |
| `H2-current-endpoint` (default) | Normalized Metal trace: 16 updates / 17 points; independent Qulacs f64 checked the identical endpoint. Stationarity within this finite ansatz is separate from physical chemical accuracy. |
| `H4-current-fixed-vector` | One fixed vector at 8 qubits, three routes, no gradient/optimization or direction/fidelity measurement. |
| `H6-current-fixed-vector` | One fixed vector at 12 qubits; original full Hamiltonian hash is missing. Saved-field agreement does not fill that missing hash. |
| `H8-current-fixed-vector` | One fixed vector at 16 qubits; no generic safe-size or GPU-advantage conclusion. |
| `water20-current-candidate` | Raw benchmark **FAIL**, norm **PASS**, normalized diagnostic **PASS**; these do not reclassify the raw failure. |
| `water20-qulacs-pilot` | Historical mixed-identity native artifact. Raw energy mismatch stopped the pilot; Metal norm and Qulomb CPU routes remain unmeasured. |
| `water20-numerical-diagnostic-completed` | Separate unnormalized same-vector diagnostic; original benchmark remains failed. Raw overlap is not fidelity, and the saved scalar quotient is not a new benchmark. |

The H-chain plot uses the selected **H4/H6/H8**, route-labeled, **one-sample H/I**
times. It excludes H2 endpoint-route timings, water and old H-only timings. It does
not invent a mean, speedup or performance distribution. Binding, preparation /
conversion, H/I expectations and scalar readback are included; chemistry and file
writing are excluded. Prepared-state interval boundaries differ by route.

| Case | Qulacs CPU f64 / s | Qulomb CPU f32 / s | Metal f32 / s |
| --- | ---: | ---: | ---: |
| H4 | 0.0021556249994318932 | 0.002026625006692484 | 0.08966962498379871 |
| H6 | 0.007937124988529831 | 0.08260879199951887 | 0.07868720800615847 |
| H8 | 0.23145954200299457 | 1.685617374983849 | 0.29576779098715633 |

H2 at 0.74 Angstrom / STO-3G / CAS(2e,2o) has same-model CASCI
`-1.137283834488502 Ha`. Metal endpoint N/D/R are `-1.13728397117709`,
`1.0000001192092896`, `-1.1372838356022918`; Qulacs f64 N/D/R are
`-1.1372838344748695`, `1.0000000000000002`, `-1.1372838344748692`.
Metal gradient L2 `9.430088951573046e-6` and independent f64 L2
`9.399974795077764e-6` are below the unchanged `1e-5` threshold. This is finite
basis/active-space/geometry evidence, not physical molecular chemical accuracy.
The slightly lower f32 energy is finite-precision error, not a better state.

Current water20 uses CAS(8e,10o), 4079 Pauli terms, 548 gates / depth 265 /
90 parameters, with retained same-model CASCI `-76.07307238792039 Ha`.
The current single Qulacs / Metal H/I samples are `5.534761084010825` /
`1.6001612499821931 s`. Metal raw error `2.8147721110372004e-4 Ha` exceeds
`2e-5`; norm drift `3.6954879760742188e-6` is below `1e-5`; separate normalized
error `6.913650878459521e-7 Ha` is below `2e-5`. The original zero-quantum
tuple/list stop, consumed budget, corrected observation and failure are preserved.
The historical pilot's raw difference `2.941165769e-5 Ha` also failed `2e-5`.
Its native artifact mixed identity=1 with raw non-identity terms: do not divide
that scalar by norm and call it a normalized energy. The subsequent diagnostic
does not establish a reduction defect or relax that threshold. Complete raw
values, failures, forecasts, stage timings and provenance are in the JSON.

## Explicit bounded LIVE

Supported minimum for this example's LIVE resource guards: **macOS arm64,
Python 3.13**. Linux library support does not establish Linux notebook LIVE
support. Default case is tiny H2 with zero optimization steps. H4/H6/H8/H10/H12,
water CAS(8e,12o) and water20 CAS(8e,10o) remain explicit options; water requires
confirmation. H2 permits at most 12 gradient-descent updates. Larger cases retain
fixed-vector execution: three nearby vectors below 20 qubits, one vector at
20–24 qubits. `energy-only` skips gradients and `metadata` skips quantum work.
Backends and raw/normalized mode remain explicit. Larger-case execution is not
part of preparation acceptance and can stop at the forecast/budget boundary.

Each child has a maximum 300-second wall cap. The session accumulates at most
1200 seconds. Existing predicted-work checks, atomic partial results, process
isolation, child thread settings, 4 GiB RSS limit, macOS memory-free threshold
15%, monitor failures and shutdown handling remain. A monitor timeout, startup
failure, nonzero exit, or missing/invalid reading stops a running child. If a
monitor fails after the child has exited, the child keeps its own completion or
scientific failure result. Returned wall time includes monitor/shutdown overhead.
These guards do not measure GPU memory. Stopped or failed stages retain completed
values and elapsed budget; no silent retry or
reference substitution occurs. Qulacs f64 and Qulomb CPU f64 are distinct routes.

Raw evaluates H/I on the same bound state; normalized explicitly selects N/D.
No amplitudes are rescaled. Missing/nonfinite/nonpositive norm is rejected.
Parameter-shift respects QURI's passed primitive state. The gradient is an
ideal-circuit approximation, not the exact derivative of rounded f32 arithmetic.
QURI `error=0` denotes absence of shot noise, not numerical accuracy. LIVE stopping
at gradient L2 `1e-5` does not confirm convergence without endpoint validation.
The unchanged cross-backend energy `2e-5 Ha` and gradient `2e-4` criteria are
distinct from the approximate chemical-accuracy heuristic 1 kcal/mol / 0.0016 Ha.

## Focused checks

`uv sync --locked --script chemistry_current.py --output-format json` reports the
isolated environment interpreter. Use it for:

```bash
<script-environment-python> -m unittest discover -s . -p 'test_chemistry*.py' -v
<script-environment-python> check_notebook.py
```

These reader/selector/plot/installed-artifact/resource-guard checks run no science.
The headless check forbids pilot calls while rendering. The optional explicit
`check_notebook.py --tiny` performs one existing H2 checkpoint with a **60-second**
cap and two updates on CPU f64/f32 and Metal f32, saving ignored
`live-h2-preview.json`. It is acceptance smoke, not a large-case measurement.

Dependency implementations and conventions: [QURI Parts chemistry integrals](https://github.com/QunaSys/quri-parts/blob/v0.27.0/packages/pyscf/quri_parts/pyscf/mol/non_relativistic.py),
[1-UpCCGSD](https://github.com/QunaSys/quri-parts/blob/v0.27.0/packages/openfermion/quri_parts/openfermion/ansatz/kupccgsd.py),
[PySCF CASCI](https://pyscf.org/user/mcscf.html) and
[uv script locks](https://docs.astral.sh/uv/guides/scripts/).
