"""Lower both prepared density loops and success-only plane transfers."""

import ast
import re
import sys
from pathlib import Path

from density_execution_probe import HERE, _check_seams, _source_map
from lower_cpu_sampler import _host
from lower_density_factory import NATIVE, _fn
from lower_density_observable import _source_custody
from lower_gpu_density import extract, squash
from lower_gpu_density_host import (
    CUDA_RESULT,
    CUDA_TRANSFER,
    DIAGONAL_COUNT,
    METAL_RESULT,
    SOURCE,
    check,
    kernel_call,
    require,
    require_body,
)

LOOP = """let mut application_index = 0;
for boundary in 0..=gates.len() {
    while application_index < channel_applications.len()
        && channel_applications[application_index].after_gate() == boundary {
        @channel@
        application_index += 1;
    }
    if let Some(gate) = gates.get(boundary) { @gate@ }
}
Ok(())"""


def loop(source: str, metal: bool) -> str:
    """Recognize the complete scan, including both offsets and conjugations."""
    body = extract(source, "apply_density_operations")
    args = "client,state_re,state_im" if metal else "context,state"
    channel = "launch_kraus_channel" if metal else "apply_kraus_channel"
    channel += (
        f"({args},workspace,matrix_len,len,channel_applications[application_index].channel(),"
    )
    channel += "limits,)?;" if metal else ")?;"
    gate = (
        "dispatch::launch_gate_with_offset"
        if metal
        else "kernels::execute_prepared_gate_with_offset"
    )
    call = f"{gate}({args},matrix_len,gate,"
    offsets = re.findall(re.escape(call) + r"(qubit_count|0),workspace,\)\?;", squash(body))
    first, second = offsets
    conj = (
        "launch_conjugate_density_imaginary(client,state_im,matrix_len)?;"
        if metal
        else 'catch_stage("cuda",LifecycleStage::Launch,||{'
        "kernels::launch_conjugate_density_imaginary(context,&state.imag,matrix_len)})?;"
    )
    passes = "".join(call + x + ",workspace,)?;" + conj for x in offsets)
    phase = "matches!(gate,Gate::GlobalPhase{..})"
    guard = f"if !{phase}{{{passes}}}" if metal else f"if {phase}{{continue;}}{passes}"
    scan = ("let gates = circuit.gates();" if metal else "") + LOOP
    require_body(body, scan.replace("@channel@", channel).replace("@gate@", guard), "GPU scan")
    return f"({first}, {second})"


def commit(source: str, metal: bool) -> str:
    """Interpret the statements between the fallible launch and Ok, plane by plane."""
    if metal:
        handles = (
            "state_re.clone()",
            "state_im.clone()",
            "scratch.re.clone()",
            "scratch.im.clone()",
            "targets_handle",
            "kraus_re_handle",
            "kraus_im_handle",
        )
        sizes = ("matrix_len",) * 4 + ("arity", "matrix_elements", "matrix_elements")
        launch = (
            kernel_call(
                "kraus_density_kernel",
                "client",
                tuple(zip(handles, sizes, strict=True)),
                ("len", "arity", "dimension", "operator_count", "false"),
            )
            + "})?;"
        )
        name = "launch_kraus_channel"
        pairs = ("state_re,&mut scratch.re", "state_im,&mut scratch.im")
    else:
        launch = CUDA_TRANSFER.split("std::mem::swap")[0]
        name = "apply_kraus_channel"
        pairs = ("&mut state.real,&mut workspace.real", "&mut state.imag,&mut workspace.imag")
    body = squash(extract(source, name))
    _, tail = body.split(squash(launch))
    roles = []
    for i, pair in enumerate(pairs, 1):
        swap = squash(f"std::mem::swap({pair});")
        selected = tail.startswith(swap)
        roles.append(f"{'next' if selected else '_old'}.{i}")
        tail = tail.removeprefix(swap)
    if tail != "Ok(())}":
        raise ValueError("unsupported plane transfer")
    return "(" + ", ".join(roles) + ")"


def route(metal: bool) -> tuple[str, str, str, str]:
    """Bind the scan to the same state and scalar-before-diagonal readback."""
    path = "metal" if metal else "runtime/cuda"
    source = (SOURCE / "simulator" / path / "density.rs").read_text()
    run = extract(source, "run_density" if metal else "run_cuda_density")
    require(run, DIAGONAL_COUNT, "probability count")
    init = (
        "initialize_density(&client,&state_re,&state_im,len,request.options.initial_state,)?;"
        "apply_density_operations(&client,&mut state_re,&mut state_im,&mut workspace,matrix_len,"
        "len,request.circuit.n_qubits(),request.circuit,request.channel_applications,limits,)?;"
        if metal
        else "initialize_density(&context,&state,len,matrix_len,request.options.initial_state,)?;"
        "apply_density_operations(&context,&mut state,&mut workspace,matrix_len,len,"
        "request.circuit.n_qubits(),request.circuit.gates(),request.channel_applications,)?;"
    )
    pattern = (
        r"launch_diagonal\(&client,&state_(re|im),diagonal_output,len\)\?;"
        if metal
        else r"kernels::launch_density_diagonal\(&context,&state\.(real|imag),"
        r"diagonal,len,matrix_len\)"
    )
    (plane,) = re.findall(pattern, squash(run))
    diagonal = (
        f"launch_diagonal(&client,&state_{plane},diagonal_output,len)?;"
        if metal
        else f"kernels::launch_density_diagonal(&context,&state.{plane},diagonal,len,matrix_len)"
    )
    trace = (
        "launch_pauli_contributions(&client,&state_re,&state_im,&contribution_buffer,len,0,0,0,0,0,)?;"
        if metal
        else "launch_pauli_reduction(&context,&state,&contribution,len,matrix_len,"
        "&scalar_output,0,0,0,0,)?;"
    )
    sync = (
        "sync_client(&client,&[&scalar_output])?;"
        if metal
        else "execution::sync_client(&context,&[&scalar_output])?;"
    )
    read = (
        "let scalar_bytes=read_buffer(&client,scalar_output)?;"
        if metal
        else "let mut scalar_values=read_f32_as_f64(&context,&scalar_output,scalar_count,"
    )
    scalar = (
        "let trace=f64::from(scalar_values[0]);" if metal else "let trace=scalar_values.remove(0);"
    )
    rest = squash(run)
    for part in (init, diagonal, trace, sync, read, scalar, METAL_RESULT if metal else CUDA_RESULT):
        require(rest, part, path)
        rest = rest.split(squash(part))[1]
    guard = "if!trace.is_finite()" in squash(run)
    if guard != (not metal) or (
        guard
        and "if!trace.is_finite(){returnErr(CoreError::BackendExecutionFailed(" not in squash(run)
    ):
        raise ValueError("unexpected trace refusal")
    field = "1" if plane in {"re", "real"} else "2"
    return loop(source, metal), commit(source, metal), str(guard).lower(), field


def project() -> str:
    """Only successful grammar matches produce an executable projection."""
    require(
        extract(Path(NATIVE).read_text(), "run"),
        "if probabilities { DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms) }",
        "sampler output",
    )
    root = Path("python/qulomb_quri")
    validate = _fn((root / "_sampling_backend.py").read_text(), "validated_probability_vector")
    tests = [ast.unparse(x.test) for x in validate.body if isinstance(x, ast.If)]
    if tests != [
        "not bool(np.all(np.isfinite(probabilities)))",
        "bool(np.any(probabilities < 0.0))",
        "precision is None",
        "not np.isfinite(total) or not np.isclose(total, 1.0, rtol=tolerance, atol=tolerance)",
    ]:
        raise ValueError("sampler guard order")
    require_body(
        extract((SOURCE / "simulator/density.rs").read_text(), "after_gate"),
        "self.after_gate",
        "DensityChannelApplication::after_gate",
    )
    m, c = route(True), route(False)
    return f"""import DensityFactory
import GpuDensityExecution
namespace ActualGpuSampler
open DensityFactory
inductive Lane where | metal | cuda
def offsets (qubit_count : Nat) : Lane → Prod Nat Nat
  | .metal => {m[0]}
  | .cuda => {c[0]}
def commit {{F : Type}} (_old next : Prod F F) : Lane → Prod F F
  | .metal => {m[1]}
  | .cuda => {c[1]}
def plane (x : Prod F F) : Lane → F
  | .metal => x.{m[3]}
  | .cuda => x.{c[3]}
def traceGuard : Lane → Bool
  | .metal => {m[2]}
  | .cuda => {c[2]}
def scan (gate : Nat → S → S) (channel : S → C → S) (count : Nat) :=
  GpuDensityExecution.visit gate channel (List.replicate (count+1) []) 0
{_host(root)}
end ActualGpuSampler"""


if __name__ == "__main__":
    if sys.argv[1:] == ["--custody"]:
        check(Path("."))
        for family in ("execution", "observable"):
            manifest = HERE / f"density_{family}_source.sha256"
            pins = dict(line.split() for line in manifest.read_text().splitlines())
            if family == "execution":
                _check_seams(_source_map(Path(".")), pins)
            elif _source_custody(Path(".")) != pins:
                raise ValueError("changed density readback source")
    else:
        print(project())
