# Small Apple Silicon research workflows

[日本語の実行例](https://uedakoki.github.io/qulomb/ja/workflows.html) · [English examples](https://uedakoki.github.io/qulomb/en/workflows.html)

Apple Silicon で VQE のパラメーター更新とノイズを含む測定を試します。
CPU の `f64` を基準に、CPU と Metal の `f32` を比較します。
[ソースからの実行](#reproduce-from-a-checkout)と[インストール済み wheel での実行](#reproduce-with-an-installed-wheel)の
どちらでも、QURI Parts はリポジトリの `uv.lock` に従います。0.1.0a4 の wheel では
通常の CPython 3.12・3.13 を使います。Metal を使うには対応する GPU とランタイムが必要です。

The [estimator helpers](../examples/quri_estimator_helpers.py) and
[stochastic sampler](../examples/quri_stochastic_sampler.py) examples demonstrate
repeated VQE updates and finite-shot noise estimation on Apple Silicon.
Compare CPU and Metal `f32` against a CPU `f64` reference. Both the checkout
and installed-wheel procedures use the QURI Parts versions in `uv.lock`.

## Reproduce from a checkout

Use the [checkout installation](user_guide.md#install-a-checkout), then run from
the repository root. Use the ordinary Rust/uv setup or optional Nix shell,
with Apple Silicon and Xcode Command Line Tools for Metal:

```bash
uv sync --locked --group test --extra quri --reinstall-package qulomb \
  --config-setting=build-args=--features=metal
uv run --no-sync python -m qulomb._metal_diagnostics

for variant in cpu-f64 cpu-f32 metal-f32; do
  device="${variant%-*}"
  precision="${variant#*-}"
  uv run --no-sync python examples/quri_estimator_helpers.py --vqe \
    --device "$device" --precision "$precision" --iterations 8 --measured-runs 3
  uv run --no-sync python examples/quri_stochastic_sampler.py \
    --device "$device" --precision "$precision" --shots 128 --seed 7 --measured-runs 3
done
```

Require the Metal diagnostic to report `available`. Each route is selected explicitly;
there is no fallback to CPU. Use `--no-sync` after the Metal build so a default
CPU-only installation does not replace it or remove the QURI extra. The explicit
reinstall also handles a checkout previously built without Metal. On a CPU-only host, run just the two
CPU variants. Output contains values and raw timing samples; the stochastic
example prints a short summary before its JSON. These are local example results,
not a new benchmark artifact format. Record the input, dependency versions, selected backend and output alongside the command.

## Repeated VQE

The ansatz is `RY(theta)|0>` on one qubit, with `H = Z0 + 0.5 X0`.
Its energy is `cos(theta) + 0.5 sin(theta)` and its derivative is
`-sin(theta) + 0.5 cos(theta)`. The actual gradient comes from QURI's standard
`create_parameter_shift_gradient_estimator`, wrapping the existing vector
estimator. Start at `theta = pi/4`, use learning rate `0.4`, and perform eight
updates `theta -= 0.4 * gradient`. Every repeat resets the initial angle.
Each repeat evaluates energy and gradient at nine points, including the final
point after the eighth update. The original helper demonstration is still
available without `--vqe`.

The example checks the whole trajectory against an independent analytic `f64`
recurrence with absolute tolerance `1e-12` for CPU `f64` and `1e-5` for `f32`.
Tests also compare both `f32` routes directly with CPU `f64`, including angles,
energies, and gradients. Initial energy is `1.060660171780`; the CPU `f64` final
angle, energy, and gradient are `3.256912762354`, `-1.050890340441`, and
`-0.381614324113`. Eight updates illustrate descent; they do not reach the exact
minimum `-sqrt(1.25)`.

Warmup times circuit/state/operator construction, factory and helper creation,
and one complete energy/gradient evaluation. Repeated-call timers include QURI
parameter binding, conversion, state preparation, execution, synchronization,
and scalar readback. They exclude the already-created circuit/factory, Python
imports, process startup, printing, and analytic checks after each timed repeat.
The estimator is closed after the repeats, outside their timers. There is one
warmup per process; this is not a guarantee of a cold GPU/driver shader cache.

## Noise sampling versus density

Both routes use the same one-qubit X circuit, `NoiseModel([BitFlipNoise(0.25)])`,
and Z observable. Z measurement adds no basis rotation and therefore no extra
gate/noise application. The expected density result is exactly `-0.5`.
Stochastic sampling draws a fresh trajectory for each shot; density propagates
the mean channel and has no shot error. For examples of `MeasurementNoise` selectors, see the [readout noise guide](https://uedakoki.github.io/qulomb/en/quri.html#measurement-noise).

Use 128 shots per call, seeds 7, 8, and 9 for the three measured calls. Warmup
uses seed 7 in a separate sampler, so it does not consume the first measured
stream. Within-backend seeded reproducibility is checked; equal seeds do not
promise bitwise equality across backends or future implementations.

For independent +/-1 shots, the theoretical standard error is
`sqrt(0.75 / shots) = 0.076546554462` at 128 shots. The sampling estimator reports the empirical
standard error `sqrt((1 - sample_mean**2) / shots)` without Bessel correction.
It can be zero for a small sample with no observed variance. The example uses
the conservative Hoeffding bound `sqrt(2*log(2/1e-9)/shots)` for its statistical
check, with failure probability at most `1e-9` per independent call under the
model. This is an assertion bound, not a typical error bar; at 128 shots it is
`0.578473381755`. Regression tests use 256 shots, where the bound is below 0.5,
so omitting the bit-flip channel fails while rare sample fluctuations are allowed.

Circuit/state/noise/observable construction has a separate `setup_seconds`.
Each route then has one full warmup call and three repeated calls. Every call
includes sampler/estimator creation, conversion, state preparation, noise
execution, synchronization, and result readback. QURI's lazy sampling value and
error are materialized before stopping the timer. Checks and printing are
outside it. These are completed QURI results: the timer includes materializing the value and error.

## Memory estimates and scope limits

The scripts report wall time and numerical results. They do not measure peak
process/device memory, allocator residency, transfer volume or internal stage
timings. Physical host RAM is configuration, not a measured workload peak.
The following are theoretical payload sizes for one complex f32 state:

| Qubits | Vector: `8 * 2**n` bytes | Density: `8 * 4**n` bytes |
| ---: | ---: | ---: |
| 1 (executed) | 16 B | 32 B |
| 10 (estimate only) | 8 KiB | 8 MiB |
| 15 (estimate only) | 256 KiB | 8 GiB |
| 16 (estimate only) | 512 KiB | 32 GiB |

CPU f64 doubles those payloads. Working buffers, host copies, conversion,
runtime overhead, and other applications need additional memory. A 16-qubit
f32 density payload alone is 32 GiB; the estimate is not a runnable capacity claim.
The larger rows are estimates, not execution evidence.
Trajectory sampling avoids the full density payload but its time grows with
shots; per-shot execution, synchronization and result costs warrant keeping this
demonstration bounded.

## Reproduce with an installed wheel

Follow the [local wheel instructions](distribution.md#install-a-local-wheel).
Use a 0.1.0a4 Apple Silicon wheel for standard CPython 3.12 or 3.13.
A compatible wheel needs no Rust or Nix to execute.
Examples are checkout files, not wheel contents. Copy the two scripts into an
isolated directory and run entirely against installed runtime packages.
For source preparation, export the tracked lock from the repository root
(inside `nix develop`, or with separately installed Python 3.13 and `uv`):

```bash
WHEEL="/absolute/path/to/qulomb-0.1.0a4-cp313-cp313-macosx_27_0_arm64.whl"
RUN_DIR="$(mktemp -d)"
uv export --locked --extra quri --no-dev --no-emit-project --no-emit-local \
  --no-header --no-annotate --no-hashes --format requirements.txt \
  --output-file "$RUN_DIR/requirements.txt"
uv venv --python python3.13 "$RUN_DIR/env"
uv pip install --python "$RUN_DIR/env/bin/python" --only-binary=:all: \
  -r "$RUN_DIR/requirements.txt" "$WHEEL"
uv pip check --python "$RUN_DIR/env/bin/python"
shasum -a 256 "$WHEEL"
cp examples/quri_estimator_helpers.py examples/quri_stochastic_sampler.py "$RUN_DIR/"
cd "$RUN_DIR"
"$RUN_DIR/env/bin/python" -I -c 'import qulomb; print(qulomb.__file__)'
for variant in cpu-f64 cpu-f32 metal-f32; do
  "$RUN_DIR/env/bin/python" -I quri_estimator_helpers.py --vqe \
    --device "${variant%-*}" --precision "${variant#*-}" --measured-runs 1
  "$RUN_DIR/env/bin/python" -I quri_stochastic_sampler.py \
    --device "${variant%-*}" --precision "${variant#*-}" --shots 128 --measured-runs 1
done
```

Use an absolute candidate path matching the interpreter and the actual prepared
wheel. Require an installed `site-packages` import path
and explicit Metal success. This leaves the environment available for inspection
and performs no publication. Capture stdout, dependency versions, source SHA and
wheel checksum alongside the commands; retain temporary outputs for a finite
period. For the published release, see the [distribution guide](distribution.md#install-from-pypi).
