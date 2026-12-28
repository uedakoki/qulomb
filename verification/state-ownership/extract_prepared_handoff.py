"""Project the accepted prepared-owner moves; the native allocator is external."""

import ast
import json
import re
import sys
import tomllib
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "verification/pair-index"
sys.path.insert(0, str(PAIR))
from extract_prepared_ownership import _python_function, _rust_function  # noqa: E402

CORE = "crates/qulomb-core/src"
BRIDGE = "crates/qulomb-python/src"
CUDA_EXEC = f"{CORE}/simulator/runtime/cuda/execution.rs"

# The ordinary ownership extractor also checks the exact reached bodies and
# two-slot commit, including Python error translation. Reuse whole-source
# receipts here to bind their active declarations and opaque constructors.
PINNED = (
    {
        f"{CORE}/{p}"
        for p in (
            "lib.rs",
            "error.rs",
            "simulator/metal/device.rs",
            "simulator/metal/runtime.rs",
            "simulator/mod.rs",
            "simulator/prepared.rs",
            "simulator/cpu.rs",
            "simulator/cpu/prepared.rs",
            "simulator/metal.rs",
            "simulator/metal/prepared.rs",
            "simulator/dispatch.rs",
            "simulator/runtime.rs",
            "simulator/runtime/cuda.rs",
        )
    }
    | {
        f"{BRIDGE}/{p}"
        for p in (
            "lib.rs",
            "error.rs",
            "simulator.rs",
            "simulator/core.rs",
            "simulator/error.rs",
            "simulator/prepared.rs",
            "simulator/request.rs",
        )
    }
    | {
        "python/qulomb/errors.py",
        "python/qulomb_quri/errors.py",
        "python/qulomb_quri/_estimator_execution.py",
        "python/qulomb_quri/_estimator_result.py",
        "python/qulomb/__init__.py",
        "python/qulomb/simulator.py",
        "python/qulomb/_prepared_state.py",
        "python/qulomb/_error_translation.py",
        "python/qulomb_quri/__init__.py",
        "python/qulomb_quri/estimator.py",
    }
)


def _check_sources() -> None:
    missing = PINNED.copy()
    receipt = ROOT / "verification/pauli-egress/sources.sha256"
    for line in receipt.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        expected, path, role = line.split()
        if path not in PINNED or role != "*":
            continue
        if path not in missing or sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"unreviewed prepared-owner source: {path}")
        missing.remove(path)
    if missing:
        raise SystemExit(f"missing prepared-owner sources: {sorted(missing)}")
    cuda = ROOT / "verification/raw-gpu-geometry/admission.sha256"
    lines = (line.split() for line in cuda.read_text().splitlines())
    (expected,) = [digest for digest, path in lines if path == CUDA_EXEC]
    if sha256((ROOT / CUDA_EXEC).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"unreviewed prepared-owner source: {CUDA_EXEC}")


def _lower_slots() -> str:
    source = (ROOT / f"{CORE}/simulator/prepared.rs").read_text()
    cases = []
    for name in ("cpu", "metal", "cuda"):
        (variant,) = re.findall(
            rf"fn new_{name}\([^{{]+\{{\s*Self \{{\s*host: Some\(host\),"
            r"\s*backend: Some\(PreparedBackend::(Cpu|Metal|Cuda)\(state\)\),"
            r"\s*accounting,\s*\}\s*\}",
            source,
        )
        cases.append(f"  | .{name} => (some host, some (.{variant.lower()}, state), accounting)")
    accounting = source.split("fn prepared_state_accounting(", 1)[1].split("\n}", 1)[0]
    ((estimate, actual),) = re.findall(
        r"estimated_readback_bytes: (\d+),\s+actual_readback_bytes: (\d+),", accounting
    )
    return f"""namespace PreparedHandoffSource
inductive Device where | cpu | metal | cuda
  deriving DecidableEq

def stored (kind : Device) (host : H) (state : B) (accounting : A) :
    Prod (Option H) (Prod (Option (Prod Device B)) A) :=
  match kind with
{chr(10).join(cases)}

def sourceInitialReadback : Prod Nat Nat := ({estimate}, {actual})
def sourceNativeMember (opaqueState : A) : A := opaqueState
def sourceWrapperMember (native : Nat) : Nat := native
end PreparedHandoffSource
"""


def _require(source: str, fragment: str) -> None:
    if " ".join(fragment.split()) not in " ".join(source.split()):
        raise SystemExit(f"unsupported prepared release: {fragment}")


def _sync_target(device: str, source: str) -> str:
    # Bind both operands of the same receiver. Keep duplicates and order
    # observable to Lean, even when the handles have identical extents.
    ((client, first, second),) = re.findall(
        r"\{\s*sync_client\(&self\.(\w+), &\[&self\.([\w.]+), &self\.([\w.]+)\]\)\s*\}",
        _rust_function(source, "synchronize"),
    )
    if device == "metal":
        fields = {"re_handle": "real", "im_handle": "imag"}
        _require(source, "PreparedMetalState { client, re_handle, im_handle, len, }")
        _require(
            _rust_function(source, "close"), "{ synchronize_then_release(self, Self::synchronize) }"
        )
        _require(
            _rust_function(source, "synchronize_then_release"),
            "{ let result = synchronize(&state); drop(state); result }",
        )
        driver = (ROOT / f"{CORE}/simulator/metal/device.rs").read_text()
        _require(
            _rust_function(driver, "sync_client"),
            """
            match catch_unwind(AssertUnwindSafe(|| {
            cubecl::future::block_on(client.sync_buffers(outputs.iter().copied()))
            })) { Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(CoreError::BackendExecutionFailed(format!(
            "metal synchronization failed: {error}" ))),
            Err(_) => Err(backend_panic_error("metal synchronization failed")), } }""",
        )
        _require(
            (ROOT / f"{CORE}/simulator/metal/runtime.rs").read_text(),
            "fn backend_panic_error(message: &'static str) -> CoreError { "
            "CoreError::BackendExecutionFailed(message.to_owned()) }",
        )
        expected_client = "client"
    else:
        fields = {"buffers.real": "real", "buffers.imag": "imag"}
        _require(source, "Ok(PreparedCudaState { context, buffers, len, })")
        _require(
            _rust_function(source, "close"),
            "{ let result = self.synchronize(); drop(self); result }",
        )
        _require(
            _rust_function(source, "sync_client"),
            'catch_stage("cuda", LifecycleStage::Synchronization, || {',
        )
        _require(
            _rust_function(source, "sync_client"),
            """
            cubecl::future::block_on(context.client().sync_buffers(outputs.iter().copied()))
            .map_err(|error| error.to_string()) }) }""",
        )
        device_source = (ROOT / f"{CORE}/simulator/runtime/cuda/device.rs").read_text()
        _require(
            _rust_function(device_source, "client"), "fn client(&self) -> &Client { &self.client }"
        )
        runtime = (ROOT / f"{CORE}/simulator/runtime.rs").read_text()
        _require(
            _rust_function(runtime, "catch_stage"),
            """{
            match catch_unwind(AssertUnwindSafe(operation)) {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(detail)) => Err(stage_error(backend, stage, Some(detail))),
            Err(_) => Err(stage_error(backend, stage, None)), } }""",
        )
        _require(
            _rust_function(runtime, "stage_error"),
            """{
            if stage == LifecycleStage::PreContext { return CoreError::DeviceUnavailable(backend); }
            let suffix = detail.map_or_else(String::new, |detail| format!(": {detail}"));
            CoreError::BackendExecutionFailed(format!("{backend} {} stage failed{suffix}",
            stage.label())) }""",
        )
        expected_client = "context"
    if client != expected_client:
        raise SystemExit(f"unsupported {device} synchronization receiver: {client}")
    return f"  | .{device} => some (b.client, b.{fields[first]}, b.{fields[second]})"


def _routes() -> str:
    # Only successful production constructors, not device availability.
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["maturin"]
    if (
        config["module-name"] != "qulomb._native"
        or config["manifest-path"] != "crates/qulomb-python/Cargo.toml"
    ):
        raise SystemExit("unsupported prepared extension")
    features = tomllib.loads((ROOT / "crates/qulomb-python/Cargo.toml").read_text())["features"]
    core = tomllib.loads((ROOT / "crates/qulomb-core/Cargo.toml").read_text())["features"]
    for name, backend in (("cuda", "cuda"), ("metal", "metal-native"), ("vulkan", "wgpu")):
        if features[name] != [f"qulomb-core/{name}"] or f"cubecl/{backend}" not in core[name]:
            raise SystemExit(f"unsupported prepared feature: {name}")
    bridge = _rust_function((ROOT / f"{BRIDGE}/simulator/core.rs").read_text(), "prepare_state")
    _require(bridge, "Device::Cpu => cpu::prepare_state(circuit, options, gate_fusion),")
    _require(
        bridge, '#[cfg(feature = "metal")] { metal::prepare_state(circuit, options, gate_fusion) }'
    )
    for device in ("cuda", "vulkan"):
        _require(
            bridge,
            f'#[cfg(feature = "{device}")] Device::{device.title()} => '
            f"qulomb_core::simulator::prepare_{device}(circuit, options, gate_fusion),",
        )
    dispatch = (ROOT / f"{CORE}/simulator/dispatch.rs").read_text()
    _require(
        _rust_function(dispatch, "prepare_cuda"),
        "match options.precision { "
        "Precision::F32 => prepare_cuda_f32(circuit, options, gate_fusion), "
        "Precision::F64 => super::gpu::Gpu::Cuda.prepare(circuit, options, gate_fusion), }",
    )
    _require(
        _rust_function(dispatch, "prepare_vulkan"),
        '#[cfg(target_os = "linux")] { '
        "super::gpu::Gpu::Vulkan.prepare(circuit, options, gate_fusion) }",
    )
    # The Lean release model below covers the original three backing types.
    # Check the shared resident owner separately at its construction and disposal sites.
    gpu = (ROOT / f"{CORE}/simulator/gpu.rs").read_text()
    _require(
        _rust_function(gpu, "prepare"),
        "let (plan, _, resident) = self.execute(circuit, options, fusion, "
        "PlanReadback::NoReadback)?; "
        "Ok(PreparedState { accounting: prepared_state_accounting(&plan)?, "
        "host: Some(plan.into_host()), "
        "backend: Some(PreparedBackend::Gpu(resident)), })",
    )
    _require(
        _rust_function(gpu, "synchronize"),
        "catch_stage(self.gpu.name(), LifecycleStage::Synchronization, || { "
        "cubecl::future::block_on(self.client.sync()).map_err(|e| e.to_string()) })",
    )
    routes = []
    for route, path, method in (
        (".cpu32 | .cpu64", "cpu/prepared", "prepare_state"),
        (".metal32", "metal/prepared", "prepare_state"),
        (".cuda32", "dispatch", "prepare_cuda_f32"),
    ):
        source = (ROOT / f"{CORE}/simulator/{path}.rs").read_text()
        (ctor,) = re.findall(r"Ok\(PreparedState::new_(\w+)\(", _rust_function(source, method))
        routes.append(f"  | {route} => .{ctor}")
    return "\n".join(routes)


def _lower_release() -> str:
    core = (ROOT / f"{CORE}/simulator/prepared.rs").read_text()
    _require(
        _rust_function(core, "dispose_with"),
        """{
        let backend = self.backend.take(); drop(self.host.take());
        match backend { Some(backend) => release(backend), None => Ok(()), } }""",
    )
    _require(
        _rust_function(core, "dispose"),
        """{
        self.dispose_with(|backend| match backend { PreparedBackend::Cpu(_) => Ok(()),
        #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
        PreparedBackend::Gpu(state) => state.synchronize(),
        #[cfg(feature = "cuda")] PreparedBackend::Cuda(state) => state.close(),
        #[cfg(feature = "metal")] PreparedBackend::Metal(state) => state.close(), }) }""",
    )
    metal = _sync_target("metal", (ROOT / f"{CORE}/simulator/metal/prepared.rs").read_text())
    cuda = _sync_target("cuda", (ROOT / CUDA_EXEC).read_text())
    code, category, message = _translation()
    closed = _estimator()
    return _release_lean(metal, cuda, code, category, message, closed)


def _translation() -> tuple[str, str, str]:
    bridge = (ROOT / f"{BRIDGE}/simulator/prepared.rs").read_text()
    _require(bridge, "fn new(state: PreparedState) -> Self { Self { state } }")
    _require(_rust_function(bridge, "close"), "{ self.state.dispose().map_err(to_py_err) }")
    _require((ROOT / f"{BRIDGE}/lib.rs").read_text(), "module.add_class::<NativePreparedState>()?;")
    _require((ROOT / f"{BRIDGE}/simulator/error.rs").read_text(), "use crate::error::to_py_err;")
    errors = (ROOT / f"{CORE}/error.rs").read_text()
    _require(
        errors,
        "Self::BackendExecutionFailed(_) | Self::CompactNativeCounts(_) => { "
        "CoreErrorCode::BackendExecutionFailed }",
    )
    (code,) = re.findall(r'Self::BackendExecutionFailed => "(\w+)"', errors)
    native = (ROOT / f"{BRIDGE}/error.rs").read_text()
    _require(native, "let code = err.code(); let error_code = code.as_str();")
    _require(native, 'value.setattr("error_code", error_code)?;')
    _require(
        native,
        "CoreError::BackendExecutionFailed(_) | CoreError::CompactNativeCounts(_) | "
        "CoreError::ResourceLimitExceeded { .. } | CoreError::ResourceAllocationFailed { .. }"
        " => { pyo3::exceptions::PyRuntimeError::new_err(message) }",
    )
    _require(
        native,
        "attach_py_error_metadata( &py_err, error_code, category, &message_attr, "
        "capability_code, requested_bytes, limit_bytes, ); py_err",
    )
    wrapper = (ROOT / "python/qulomb/_prepared_state.py").read_text()
    _require(wrapper, "self._native = native")
    _require(wrapper, "import raise_public_native_error as _raise_public_native_error")
    _require(
        wrapper,
        "try: self._native.close() except (RuntimeError, MemoryError, ValueError) as exc: "
        "_raise_public_native_error(exc)",
    )
    translate = (ROOT / "python/qulomb/_error_translation.py").read_text()
    _require(translate, "code = native_error_code(exc)")
    (message,) = re.findall(rf'if code == "{code}":\s+message = "([^"]+)"', translate)
    _require(
        translate,
        "raise ExecutionError( message, error_code=code, category=category_for_code(code), "
        "requested_bytes=requested_bytes, limit_bytes=limit_bytes, ) from exc",
    )
    (category,) = re.findall(rf'"{code}": "(\w+)"', (ROOT / "python/qulomb/errors.py").read_text())
    return code, category, message


def _estimator() -> str:
    estimator = (ROOT / "python/qulomb_quri/estimator.py").read_text()
    exports = (ROOT / "python/qulomb_quri/__init__.py").read_text()
    _require(
        exports,
        "from .estimator import ( ExactEstimate, create_general_vector_estimator, "
        "create_vector_estimator,",
    )
    _require(exports, '"create_vector_estimator",')
    _require(estimator, "return _VectorEstimator(device=device, precision=precision)")
    execution = (ROOT / "python/qulomb_quri/_estimator_execution.py").read_text()
    for helper in ("_estimate_native_z_only_terms", "_estimate_native_general_pauli_terms"):
        body = ast.unparse(_python_function(execution, "", helper))
        _require(
            body,
            "owns_prepared = prepared_state is None if prepared_state is not None: prepared = "
            "cast(Any, prepared_state)",
        )
        _require(body, "if owns_prepared: with suppress(BaseException): prepared.close() raise")
    _require(
        execution,
        "converted_circuit = convert_circuit(state.circuit) if prepared_state is None else None",
    )
    _require(
        execution,
        "if not z_qubit_terms: resolved_expectations = () value = "
        "_weighted_expectations(resolved_expectations, terms)",
    )
    _require(ast.unparse(_python_function(execution, "", "_weighted_expectations")), "start=0j)")
    _require(
        (ROOT / "python/qulomb_quri/_estimator_result.py").read_text(),
        "return ExactEstimate(value=estimate.value)",
    )
    guard = _python_function(estimator, "_VectorEstimator", "_require_open")
    (raised,) = [node.exc for node in ast.walk(guard) if isinstance(node, ast.Raise)]
    return " ".join(json.dumps(ast.literal_eval(arg.value)) for arg in raised.keywords)


def _release_lean(
    metal: str, cuda: str, code: str, category: str, message: str, closed: str
) -> str:
    return f"""namespace PreparedHandoffSource
inductive Route where | cpu32 | cpu64 | metal32 | cuda32
def selected : Route → Device
{_routes()}

structure Buffers where
  extent : Nat
  client : Nat
  real : Nat
  imag : Nat

abbrev Target := Prod Nat (Prod Nat Nat)
def sourceTarget (kind : Device) (b : Buffers) : Option Target :=
  match kind with
  | .cpu => none
{metal}
{cuda}

inductive Sync where | ok | returned (detail : String) | caught
inductive Failure where
  | primary (object : Nat) (cause : Option Nat)
  | execution (code category message : String) (runtimeCause : Nat)
  | closed (code category : String)

def sourceClosed := Failure.closed {closed}
inductive CoreFailure where | backendExecutionFailed
structure RuntimeError where
  object : Nat
  code : String

def sourceCore : Sync → Except CoreFailure Unit
  | .ok => .ok ()
  | .returned _ | .caught => .error .backendExecutionFailed

def sourceNative (runtime : Nat) : CoreFailure → RuntimeError
  | .backendExecutionFailed => ⟨runtime, "{code}"⟩

def sourceTranslate (exc : RuntimeError) : Failure :=
  .execution exc.code "{category}" "{message}" exc.object

inductive Event where
  | take (handle generation : Nat)
  | dropHost (host : Nat)
  | sync (device : Device) (target : Target) (outcome : Sync)
  | dropBackend (device : Device) (buffers : Buffers)

-- Lower dispose_with and the consuming close bodies above. The callback
-- is the observation of sync_buffers inside the catch boundary.
def sourceDispose (handle generation host : Nat) (device : Device) (buffers : Buffers)
    (barrier : Device → Target → Sync) : Prod (List Event) (Except CoreFailure Unit) :=
  let before := [Event.take handle generation, .dropHost host]
  let (steps, result) := match sourceTarget device buffers with
    | none => (([], .ok ()) : Prod (List Event) (Except CoreFailure Unit))
    | some target =>
      let outcome := barrier device target
      ([Event.sync device target outcome], sourceCore outcome)
  (before ++ steps ++ [.dropBackend device buffers], result)
end PreparedHandoffSource
"""


if __name__ == "__main__":
    _check_sources()
    print((PAIR / "PreparedAccounting.lean").read_text())
    print(_lower_slots(), end="")
    print(_lower_release(), end="")
