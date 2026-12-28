"""Check the limited operand projection of the actual seeded trajectory bridge."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SAMPLER = "python/qulomb_quri/sampler.py"
PY_NATIVE = "crates/qulomb-python/src/simulator.rs"
CORE_BRIDGE = "crates/qulomb-python/src/simulator/core.rs"
DEVICE = "crates/qulomb-core/src/simulator/runtime/cuda/device.rs"
TRAJECTORY = "crates/qulomb-core/src/simulator/trajectory.rs"
CHANNELS = "crates/qulomb-python/src/simulator/trajectory.rs"
CONSTRUCTOR = "crates/qulomb-core/src/simulator/density.rs"
CUDA_ARM = b"Device::Cuda => qulomb_core::simulator::trajectory::run_cuda(request),"
CPU_SUBSTITUTION = b"Device::Cuda => run_cpu(request),"

# Lexical alternatives at the bridge operand slots. Full bytes outside
# these exact slots remain compared, including cfg/bindings/control. Unknown
# shapes fail closed; this deliberately does not interpret arbitrary Rust/Python.
CUDA_F32 = "crate::simulator::runtime::run_cuda_trajectory(request)"
CUDA_F64 = "gpu::run(super::gpu::Gpu::Cuda, request)"
SHARED = "crates/qulomb-core/src/simulator/trajectory/gpu.rs"
GPU = "crates/qulomb-core/src/simulator/gpu.rs"
SLOTS = {
    SHARED: (
        (".checked_mul(6)", ".checked_mul(4)", "missingTree"),
        ("if largest > limit", "if largest >= limit", "strictPage"),
    ),
    GPU: (
        ("if requested_bytes > limit_bytes", "if requested_bytes >= limit_bytes", "strictTotal"),
    ),
    TRAJECTORY: (
        (
            f"Precision::F32 => {{\n            {CUDA_F32}",
            f"Precision::F32 => {{\n            {CUDA_F64}",
            "sharedF32",
        ),
        (f"Precision::F64 => {CUDA_F64}", f"Precision::F64 => {CUDA_F32}", "directF64"),
    ),
    PY_NATIVE: (
        ("channels.get(index)", "channels.get(channels.len() - 1 - index)", "channelIndex"),
    ),
    CORE_BRIDGE: (
        (
            "        applications,\n        shots,\n        seed,\n    };",
            "        applications,\n        shots,\n        seed: Some(0),\n    };",
            "nativeSeed",
        ),
    ),
    CHANNELS: (("view[(operator, row, column)]", "view[(operator, column, row)]", "transpose"),),
    SAMPLER: (
        (
            "seed = int(rng.bit_generator.random_raw())",
            "seed = int(rng.bit_generator.random_raw()) & 0xffffffff",
            "wideSeed",
        ),
    ),
}


def _normalize(path: str, data: bytes) -> tuple[bytes, dict[str, bool]]:
    choices = {}
    for stock, variant, name in SLOTS.get(path, ()):
        original, alternate = stock.encode(), variant.encode()
        counts = data.count(original), data.count(alternate)
        # The narrow seed variant contains the original prefix. Check the
        # complete statement including its line ending before normalizing.
        if name == "wideSeed":
            original += b"\n"
            alternate += b"\n"
            counts = data.count(original), data.count(alternate)
        if counts not in {(1, 0), (0, 1)}:
            raise ValueError(f"unrecognized source operand {name} in {path}")
        choices[name] = counts == (0, 1)
        operand = alternate if choices[name] else original
        data = data.replace(operand, f"/*QURI_TRAJECTORY_{name}*/\n".encode(), 1)
    return data, choices


def _constructor_reverses_targets() -> bool:
    # Use the original whole-file receipt, restoring only this recognized
    # alternative to its stock spelling before the custody comparison.
    result = (
        b"        Ok(Self {\n            targets,\n            operators,\n            dimension,"
    )
    reverse = b"        let mut targets = targets;\n        targets.reverse();\n" + result
    body = (ROOT / CONSTRUCTOR).read_bytes()
    if body.count(result) != 1:
        raise ValueError("unrecognized KrausChannel::new construction")
    rows = [line.split() for line in (HERE / "thermal_native.sha256").read_text().splitlines()]
    (expected,) = [digest for digest, path in rows if path == CONSTRUCTOR]
    restored = body.replace(reverse, result, 1)
    if hashlib.sha256(restored).hexdigest() != expected:
        raise ValueError(
            f"changed trajectory constructor outside projected target order: {CONSTRUCTOR}"
        )
    return restored != body


def ordered(data: str, fragments: tuple[tuple[str, str], ...]) -> str:
    """Collect each reviewed source event exactly once in program order."""
    positions = []
    for label, source in fragments:
        if data.count(source) != 1:
            raise ValueError(f"unrecognized CUDA admission event: {label}")
        positions.append((data.index(source), label))
    return "[" + ", ".join('"' + name + '"' for _, name in sorted(positions)) + "]"


def _shared_admission(source: str, choices: dict[str, bool]) -> str:
    """Follow the shared CUDA f64 and Vulkan positive-shot route."""
    checks = ordered(
        source,
        (
            ("client", "gpu.client(precision)?"),
            ("page", "if largest >"),
            ("capacity", "check_capacity("),
            ("grid", "check_grid(&client"),
        ),
    )
    run = ordered(
        source,
        (
            ("shots", "usize::try_from(request.shots)"),
            ("request", "validate_request(&request"),
            ("preflight", "preflight(gpu, &request"),
            ("state", "StateVector::try_zero_with_validated_len"),
            ("initialize", "super::initialize_state("),
            ("launch", "catch_stage(gpu.name()"),
        ),
    )
    execute = ordered(
        source,
        (
            ("initialRe", "host::upload(client, re)?"),
            ("initialIm", "host::upload(client, im)?"),
            ("active", "state: Planes::empty"),
            ("scratch", "scratch: Planes::empty"),
            ("tree", "tree: Tree::new"),
            ("channels", "prepare_channel(client"),
            ("weights", "try_reserve_vec(max_ops)"),
            ("counts", "try_reserve_vec(len.min(shots))"),
            ("rng", "initialize_rng(request.seed)"),
            ("restore", "shot.restore::<F>"),
            ("schedule", "try_schedule("),
            ("reduce", ".reduce::<F>(client, &shot.state.re"),
            ("sample", ".sample(client, F::coefficient"),
            ("count", "increment_count(&mut counts"),
        ),
    )
    return f"""
def sourceSharedChecks : List String := {checks}
def sourceSharedRun : List String := {run}
def sourceSharedExecute : List String := {execute}
def sourceSharedScratch (plane gate : Nat) := plane * {4 if choices["missingTree"] else 6} + gate
def sourceSharedPage (largest limit : Nat) : Bool :=
  decide (largest {">=" if choices["strictPage"] else ">"} limit)
def sourceSharedCapacity (requested limit : Nat) : Bool :=
  decide (requested {">=" if choices["strictTotal"] else ">"} limit)
"""


def _cuda_admission(device: str) -> str:
    """Lower reached stages and the portable allocation arithmetic."""
    shots = (
        (ROOT / "python/qulomb_quri/errors.py")
        .read_text()
        .split("def _validate_sampler_shots(")[1]
        .split("\ndef ", 1)[0]
    )
    input_tests = ordered(
        shots,
        (
            ("integral", "not isinstance(shots, bool) and isinstance(shots, Integral)"),
            ("admitted", "if not is_supported_shots:\n        raise _invalid_sampler_shots(shots)"),
            ("convert", "normalized_shots = int(shots)"),
            (
                "nonnegative",
                "if normalized_shots < 0:\n        raise _invalid_sampler_shots(normalized_shots)",
            ),
            (
                "fits",
                "if normalized_shots > _PORTABLE_USIZE_MAX:\n        raise _invalid_sampler_shots(",
            ),
            ("return", "return normalized_shots"),
        ),
    )
    py = (ROOT / SAMPLER).read_text()
    admitted = py.split("def create_stochastic_vector_sampler(", 1)[1].split(
        "def create_concurrent_vector_sampler(", 1
    )[0]
    check = (
        "_validate_sampler_shots(shots)\n        if normalized_shots == 0:\n            return {}"
    )
    if admitted.count(check) != 2:
        raise ValueError("stochastic shot admission no longer precedes the zero shortcut")
    outer = ordered(
        py.split("def _stochastic_trajectory_counts(", 1)[1].split(
            "def create_stochastic_vector_sampler(", 1
        )[0],
        (
            ("plan", "plan = _plan_noise_model("),
            ("materialize", "applications, _ = _materialize_noise_plan(plan)"),
            ("construct", "simulator = Simulator(device=device, precision=precision)"),
            ("seed", "seed = int(rng.bit_generator.random_raw())"),
            ("native", "rows = simulator._run_trajectory("),
        ),
    )
    constructor = (
        (ROOT / PY_NATIVE)
        .read_text()
        .split("fn new(device: &str, precision: &str)", 1)[1]
        .split("#[pyo3(signature", 1)[0]
    )
    construction = ordered(
        constructor,
        (
            ("device", "request_bridge::parse_device(device).map_err(to_py_err)?"),
            ("precision", "request_bridge::parse_precision(precision).map_err(to_py_err)?"),
            (
                "os",
                "matches!(device, Device::Cuda) && "
                "!qulomb_core::simulator::cuda_target_os_supported()",
            ),
            ("availability", 'std::env::var("QULOMB_FORCE_CUDA_UNAVAILABLE")'),
            ("return", "Ok(Self { device, precision })"),
        ),
    )
    directory = ROOT / "crates/qulomb-core/src/simulator/runtime/cuda"
    trajectory = (directory / "trajectory.rs").read_text()
    prologue = trajectory.split("\nfn run_cuda_trajectory(", 1)[1].split("for _ in 0..shots", 1)[0]
    preflight = ordered(
        prologue,
        (
            ("shotWidth", "usize::try_from(request.shots).map_err("),
            ("request", "validate_request(&request, PlanBackendKind::CudaDirect)?"),
            (
                "gates",
                "execution::validate_f32_gates(request.circuit.n_qubits(), "
                "request.circuit.gates())?",
            ),
            ("layouts", "prepare_channel_layouts(&request)?"),
            ("sizing", "let sizing = checked_sizing(&request, len, shots, &channel_layouts)?;"),
            ("hostState", "initial_state_parts(request.options.initial_state, len)?"),
            ("hostCounts", ".try_reserve_exact(sizing.count_capacity)"),
            ("hostProbabilities", "try_reserve_vec::<f64>(sizing.max_operator_count)?"),
            ("context", "dispatch.initialize_client()?"),
            (
                "quota",
                "preflight_device_allocations(&context, &request, &sizing, &channel_layouts)?",
            ),
            (
                "deviceInitial",
                "resource::CudaStateBuffers::initialize_from_parts("
                "&context, &initial_re, &initial_im)",
            ),
            ("upload", "upload_channels(&context, &request, &channel_layouts)?"),
            ("rng", "initialize_rng(request.seed)?"),
        ),
    )
    sizing = trajectory.split("\nfn checked_sizing(", 1)[1].split(
        "\nfn prepare_channel_layouts(", 1
    )[0]
    prefix = """    request: &StochasticRequest<'_>,
    len: usize,
    shots: usize,
    channels: &[ChannelLayout],
) -> Result<TrajectorySizing, CoreError> {
    let state_plane_bytes = resource::state_component_bytes(len)?;
    let tree_elements = len.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
        operation: "CUDA trajectory probability tree element count",
    })?;
    let tree_bytes = checked_bytes::<f32>(tree_elements, "CUDA trajectory probability tree bytes")?;
    let count_capacity = shots.min(len);
    let count_bytes =
        checked_bytes::<(u64, u64)>(count_capacity, "CUDA trajectory result count bytes")?;
"""
    returned = re.search(
        r"    Ok\(TrajectorySizing \{\n        len,\n"
        r"        state_plane_bytes(?:: (?P<state_plane_bytes>[^,\n]+))?,\n"
        r"        tree_bytes(?:: (?P<tree_bytes>[^,\n]+))?,\n"
        r"        scalar_bytes: (?P<scalar_bytes>[^,\n]+),\n"
        r"        outcome_bytes: (?P<outcome_bytes>[^,\n]+),\n"
        r"        count_capacity,\n        count_bytes(?:: (?P<count_bytes>[^,\n]+))?,\n"
        r"        max_operator_count,\n        needs_unitary_scratch,\n    }\)\n}\n\s*$",
        sizing,
    )
    fixed = ("state_plane_bytes", "tree_bytes", "scalar_bytes", "outcome_bytes")
    values = {
        "state_plane_bytes": "4 * len",
        "tree_bytes": "4 * (len * 2)",
        "count_bytes": "16 * min shots len",
        "std::mem::size_of::<f32>()": "4",
        "std::mem::size_of::<u64>()": "8",
    }
    # Project the returned operands, not just the local size calculations.
    # The known Rust shape keeps these immutable locals and one constructor.
    if (
        not sizing.startswith("\n" + prefix)
        or not returned
        or sizing.count("Ok(TrajectorySizing {") != 1
        or re.search(r"\breturn\b", sizing)
        or any(
            re.search(
                r"\b(len|shots|tree_elements|count_capacity|count_bytes|state_plane_bytes|tree_bytes)\b",
                binder,
            )
            for binder in re.findall(
                r"\blet\s+([^=;]+?)\s*=", sizing[len(prefix) + 1 : returned.start()]
            )
        )
        or sum(
            bool(re.search(r"\bsizing\b", binder))
            for binder in re.findall(r"\blet\s+([^=;]+?)\s*=", prologue)
        )
        != 1
    ):
        raise ValueError("changed portable CUDA sizing bindings")
    checked_bytes = (
        "fn checked_bytes<T>(count: usize, operation: &'static str) -> Result<usize, CoreError> {\n"
        """    count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}"""
    )
    if trajectory.count(checked_bytes) != 1:
        raise ValueError("changed portable CUDA byte arithmetic")
    operands = {field: operand or field for field, operand in returned.groupdict().items()}
    if (
        any(operands[k] not in values or operands[k] == "count_bytes" for k in fixed)
        or operands["count_bytes"] not in values
    ):
        raise ValueError("unbound CUDA sizing return operand")
    sizes = {field: values[operand] for field, operand in operands.items()}
    allocation = trajectory.split("\nfn preflight_device_allocations(", 1)[1].split(
        "\nfn allocate_state(", 1
    )[0]
    # Bind the single ordered loop and its early return, not just its ingredients.
    loop = re.fullmatch(
        r".*?\) -> Result<\(\), CoreError> \{\n"
        r"    execution::preflight_device_allocations\(context, sizing\.len, "
        r"request\.circuit\.gates\(\)\)\?;\n"
        r"    let limit_bytes = resource::max_allocation_bytes\(context\)\?;\n"
        r"    for bytes in \[\n(?P<fields>(?:        sizing\.[a-z_]+,\n)+)    \] \{\n"
        r"        resource::preflight_allocation\(bytes, limit_bytes\)\?;\n    }\n"
        r"    for channel in channels \{.*",
        allocation,
        re.S,
    )
    fields_in_order = re.findall(r"sizing\.([a-z_]+)", loop["fields"]) if loop else []
    if sorted(fields_in_order) != sorted(fixed):
        raise ValueError("unrecognized ordered CUDA fixed allocation checks")
    quota_sizes = sizes | {
        "state_plane_bytes": "(sourceBytes len 0).1",
        "tree_bytes": "(sourceBytes len 0).2.1",
    }
    allocation_list = ", ".join(quota_sizes[field] for field in fields_in_order)
    resource = (directory / "resource.rs").read_text()
    # The reported page comes from this dispatch's client. Bind the local
    # readback and conversion, not an occurrence of max_page_size elsewhere.
    client_binding = """    pub(in crate::simulator::runtime) const fn client(&self) -> &Client {
        &self.client
    }"""
    initialize = """    pub(in crate::simulator::runtime) fn initialize_client(self) \
-> Result<CudaContext, CoreError> {
        let context = self.open_client()?;
        crate::simulator::dispatch::check_gpu_precision(
            &context.client().properties().features,
            crate::statevector::Precision::F32,
        )?;
        Ok(context)
    }"""
    selected_client = """    pub(in crate::simulator::runtime) fn open_client(self) \
-> Result<CudaContext, CoreError> {
        cuda_runtime_preflight(
            cuda_target_os_supported(),
            std::env::var("QULOMB_FORCE_CUDA_UNAVAILABLE")
                .ok()
                .as_deref()
                == Some("1"),
        )?;
        let device = CudaDevice::new(self.ordinal);
        let client = catch_stage("cuda", LifecycleStage::PreContext, || {
            Ok(cubecl::Device::Cuda(device).client())
        })?;
        Ok(CudaContext { client })
    }"""
    context_use = """    let context = dispatch.initialize_client()?;
    preflight_device_allocations(&context, &request, &sizing, &channel_layouts)?;"""
    page_readback = """pub(super) fn max_allocation_bytes(context: &CudaContext) \
-> Result<usize, CoreError> {
    usize::try_from(context.client().properties().memory.max_page_size).map_err(|_| {
        CoreError::ResourceSizeOverflow {
            operation: "CUDA device max_page_size conversion",
        }
    })
}"""
    if (
        device.count(client_binding) != 1
        or device.count(initialize) != 1
        or device.count(selected_client) != 1
        or prologue.count(context_use) != 1
        or resource.count("fn max_allocation_bytes(") != 1
        or resource.count(page_readback) != 1
    ):
        raise ValueError("unbound CUDA quota: selected client page-size readback or conversion")
    # Bind both formals from function entry to branch and payload. Unknown
    # executable prefixes/branches (including rebinding a formal) fail closed.
    quota = re.search(
        r"(?m)^pub\(super\) fn preflight_allocation\(bytes: usize, limit_bytes: usize\)"
        r" -> Result<\(\), CoreError> \{\n"
        r"    if bytes (?P<comparison>>=?) limit_bytes \{\n"
        r"        return Err\(CoreError::ResourceLimitExceeded \{\n"
        r"            requested_bytes: (?P<requested>bytes|limit_bytes),\n"
        r"            (?P<limit>limit_bytes|limit_bytes: bytes),\n"
        r"        }\);\n    }\n    Ok\(\(\)\)\n}$",
        resource,
    )
    # One declaration, one checked body: don't accept a second matching copy.
    if not quota or resource.count("fn preflight_allocation(") != 1:
        raise ValueError("unbound CUDA quota parameters: comparison or payload is not direct")
    comparison = {">": "limit < bytes", ">=": "limit ≤ bytes"}[quota["comparison"]]
    requested = {"bytes": "bytes", "limit_bytes": "limit"}[quota["requested"]]
    limit = {"limit_bytes": "limit", "limit_bytes: bytes": "bytes"}[quota["limit"]]
    component_size = (
        "pub(super) fn state_component_bytes(len: usize) -> Result<usize, CoreError> {\n"
        """    checked_device_bytes(len, "CUDA statevector component buffer")
}

fn checked_device_bytes(elements: usize, operation: &'static str) -> Result<usize, CoreError> {
    elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}"""
    )
    if resource.count(component_size) != 1:
        raise ValueError("unbound CUDA component size")
    core_error = (ROOT / "crates/qulomb-python/src/error.rs").read_text()
    translation = (ROOT / "python/qulomb/_error_translation.py").read_text()
    for field in ("requested_bytes", "limit_bytes"):
        if (
            f'value.setattr("{field}", {field})?' not in core_error
            or f'{field} = _native_resource_bytes(exc, "{field}")' not in translation
            or f"{field}={field}," not in translation
        ):
            raise ValueError(f"unbound public resource attribute: {field}")
    if "} => (Some(*requested_bytes), Some(*limit_bytes))," not in core_error:
        raise ValueError("changed ordered PyO3 resource-limit fields")
    return f"""
def sourceShotChecks : List String := {input_tests}
def sourceOuter : List String := {outer}
def sourceConstructor : List String := {construction}
def sourcePreflight : List String := {preflight}
abbrev sourceQuotaFails (bytes limit : Nat) : Prop := {comparison}
def sourceQuotaFields (bytes limit : Nat) : Prod Nat Nat := ({requested}, {limit})
def sourceBytes (len shots : Nat) : Prod Nat (Prod Nat Nat) :=
  ({sizes["state_plane_bytes"]}, {sizes["tree_bytes"]}, {sizes["count_bytes"]})
def sourceFixedAllocations (len : Nat) : List Nat := [{allocation_list}]
def sourceReadPageLimit (reported usizeMax : Nat) : Except String Nat :=
  if reported ≤ usizeMax then .ok reported else .error "CUDA device max_page_size conversion"
"""


ADAPTER = "python/qulomb_quri/_density_noise.py"
CURRENT = b"applications.append((boundary, targets, converted[key][0]))"
FIRST = CURRENT.replace(b" targets,", b" plan.scheduled[0][1],")


def _projection(adapter: bytes | None = None, *, overrides: dict[str, bytes] | None = None) -> str:
    def read(path: str) -> bytes:
        if overrides and path in overrides:
            return overrides[path]
        return (ROOT / path).read_bytes()

    choices = {}
    seen = set()
    cuda_uses_cpu = None
    for line in (HERE / "quri_trajectory_bridge_source.sha256").read_text().splitlines():
        expected, path = line.split()
        if path in seen:
            raise ValueError(f"duplicate trajectory bridge source: {path}")
        seen.add(path)
        data = read(path)
        if path == ADAPTER:
            if adapter is not None:
                data = adapter
            if (data.count(CURRENT), data.count(FIRST)) not in {(1, 0), (0, 1)}:
                raise ValueError("unrecognized materialization target operand")
            choices["firstTargets"] = FIRST in data
            data = data.replace(FIRST, CURRENT)
        if path == CORE_BRIDGE:
            branches = data.count(CUDA_ARM), data.count(CPU_SUBSTITUTION)
            if branches not in {(1, 0), (0, 1)}:
                raise ValueError("unrecognized CUDA trajectory dispatch destination")
            cuda_uses_cpu = branches == (0, 1)
            # Retain the existing binding/cfg custody for every other byte.
            data = data.replace(CPU_SUBSTITUTION, CUDA_ARM, 1)
        body, observed = _normalize(path, data)
        actual = hashlib.sha256(body).hexdigest()
        if actual != expected:
            raise ValueError(f"changed trajectory bridge source outside projected operands: {path}")
        choices.update(observed)
    if missing := SLOTS.keys() - seen:
        raise ValueError(f"missing trajectory bridge operand sources: {sorted(missing)}")
    if cuda_uses_cpu is None:
        raise ValueError("missing CUDA trajectory dispatch source")
    cuda_choice = str(cuda_uses_cpu).lower()
    reverse_targets = str(_constructor_reverses_targets()).lower()
    targets = "(allTargets.headD [])" if choices["firstTargets"] else "current"
    index = "n - 1 - i" if choices["channelIndex"] else "i"
    transpose = str(choices["transpose"]).lower()
    wide_seed = str(not choices["wideSeed"]).lower()
    native_seed = str(not choices["nativeSeed"]).lower()
    return f"""import Lean
import Lean.Util.CollectAxioms

namespace QuriTrajectoryBridge
def sourceTargets ({"allTargets" if choices["firstTargets"] else "_allTargets"} : List (List Nat))
    ({"_current" if choices["firstTargets"] else "current"} : List Nat) := {targets}
def sourceChannelIndex ({"n" if choices["channelIndex"] else "_n"} i : Nat) : Nat := {index}
def sourceTranspose : Bool := {transpose}
def sourceReverseTargets : Bool := {reverse_targets}
def sourceWideSeed : Bool := {wide_seed}
def sourceNativeSeed : Bool := {native_seed}
def sourceCudaUsesCpu : Bool := {cuda_choice}
def sourceUsesSharedGpu (isF64 : Bool) : Bool :=
  if isF64 then {str(not choices["directF64"]).lower()} else {str(choices["sharedF32"]).lower()}
{_cuda_admission(read(DEVICE).decode())}
{_shared_admission(read(SHARED).decode(), choices)}end QuriTrajectoryBridge
"""


def _mutations() -> None:
    """Reject a constructor ban, bypassed feature validation and either wrong route."""
    for path, old, new, reason in (
        (SHARED, "shot.restore::<F>(&initial)?;", "", f"projected operands: {SHARED}"),
        (SHARED, "(re, im), launch_f64", "(re, im), launch_f32", f"projected operands: {SHARED}"),
        (
            PY_NATIVE,
            "Device::Metal) && precision == Precision::F64",
            "Device::Metal | Device::Cuda) && precision == Precision::F64",
            f"projected operands: {PY_NATIVE}",
        ),
        (
            DEVICE,
            "self.open_client()?;",
            "self.open_client()?; return Ok(context);",
            "unbound CUDA quota",
        ),
    ):
        source = (ROOT / path).read_text()
        if source.count(old) != 1:
            raise ValueError(f"missing mutation site in {path}")
        try:
            _projection(overrides={path: source.replace(old, new).encode()})
        except ValueError as exc:
            if reason not in str(exc):
                raise
        else:
            raise ValueError(f"accepted changed admission: {path}")
    for path in (TRAJECTORY, SHARED, GPU):
        source = (ROOT / path).read_text()
        for stock, variant, name in SLOTS[path]:
            changed = source.replace(stock, variant)
            projected = _projection(overrides={path: changed.encode()})
            result = subprocess.run(
                ["lean", "-DwarningAsError=true", "--stdin"],
                input=projected + (HERE / "QuriTrajectoryBridge.lean").read_text(),
                text=True,
                capture_output=True,
                check=False,
            )
            theorem = {
                "missingTree": "shared_workspace",
                "strictPage": "shared_limits",
                "strictTotal": "shared_limits",
            }.get(name, "cuda_precision_route")
            if (
                result.returncode != 1
                or f"QuriTrajectoryBridge.{theorem} [sorryAx]" not in result.stdout
            ):
                raise ValueError(
                    f"expected Lean route rejection for {name}: {result.stdout}{result.stderr}"
                )
    print("Rejected nine CUDA and shared GPU trajectory mutations")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new evidence directory")
    parser.add_argument("--mutations", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    try:
        generated = _projection()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    (args.output / "projected.lean").write_text(generated, encoding="utf-8")
    typed = args.output / "QuriTrajectoryBridge.lean"
    typed.write_text(
        generated + (HERE / "QuriTrajectoryBridge.lean").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", "-o", typed.with_suffix(".olean").name, typed.name],
        cwd=typed.parent.resolve(),
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    if args.mutations:
        _mutations()


if __name__ == "__main__":
    _main()
