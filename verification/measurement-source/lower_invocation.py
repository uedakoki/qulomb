"""Project Qulomb's plane arguments at the packed GPU gate calls."""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "crates/qulomb-core/src/simulator"


def compact(path: Path) -> str:
    """Read the source without whitespace."""
    return re.sub(r"\s+", "", path.read_text())


def require(text: str, fragment: str) -> None:
    """Require a unique source fragment."""
    if text.count(fragment) != 1:
        raise ValueError(fragment)


cpu = compact(SIM / "cpu/sampling.rs")
require(
    cpu,
    "try_gates($gates,&mut|gate|{iflet$measurement{targets,cbits}=gate{"
    "let(outcome,descriptor)=$sample($state,targets,$probabilities,$rng)?;"
    "$collapse($state,descriptor,outcome)?;"
    "write_measurement_outcome($classical,cbits,outcome)?;"
    "}else{$apply($state,gate)?;}Ok(())})?;",
)
require(
    cpu,
    "state.initialize()?;"
    "execute_shot_gates!(circuit.gates(),Gate::Measurement,&mutstate,"
    "&mutprobabilities,&mutrng,&mutclassical;Shot::sample,Shot::collapse,apply);"
    "state.finish()?;record(classical)",
)
require(cpu, "letapply=|s:&mutShot<'_,$scalar>,gate:&Gate|s.apply(gate,$launch);")
for fp in ("f32", "f64"):
    require(cpu, f"Precision::{fp.upper()}=>run_typed!({fp},launch_{fp}),")
measurement = compact(SIM / "cpu/measurement.rs")
require(measurement, "launch(self.client,&mutself.re,&mutself.im,self.len,gate)")
require(measurement, "host::sync(self.client,&[&self.re,&self.im])")

shared = compact(SIM / "runtime/shots.rs")
require(
    shared,
    "execute_batch(backend,&mutbuffers,gates,measurements,layout,count,seed,shot_offset,)?;"
    "letpartial=backend.finish(&buffers.state,&buffers.status,&buffers.classical,count)?;",
)
require(shared, "letlen=shots.checked_mul(state_len).ok_or_else(size_error)?;")
require(shared, "forgateingates{ifletGate::Measurement{..}=gate{")
require(shared, "backend.gate(&mutbuffers.state,&mutbuffers.scratch,len,gate)?;")
cuda = compact(Path(sys.argv[2]) if len(sys.argv) > 2 else SIM / "runtime/cuda/execution.rs")
require(
    cuda, "shots::run(&mutbackend,circuit.gates(),shots,actual_seed,&layout.device_measurements,"
)
require(
    cuda,
    "letmutactive=buffers(state);letmutspare=scratch.as_ref().map(buffers);"
    "kernels::execute_prepared_gate(self.context,&mutactive,len,gate,&mutspare)?;",
)
require(cuda, "state.real=active.real;state.imag=active.imag;")
require(cuda, "*scratch=spare.map(|s|shots::State{real:s.real,imag:s.imag,});")
require(cuda, "sync_client(self.context,&[status,classical,&state.real,&state.imag])?;")
(cuda_args,) = re.findall(
    r"letbuffers=\|s:&shots::State\|resource::CudaStateBuffers\{"
    r"real:s\.(real|imag)\.clone\(\),imag:s\.(real|imag)\.clone\(\),\};",
    cuda,
)
metal = compact(Path(sys.argv[1]))
require(metal, "letgates=plan.circuit().gates();")
require(metal, "shots::run(&mutbackend,gates,shots,actual_seed,&measurements,")
require(metal, "sync_client(client,&[&metadata,&rows,&state.real,&state.imag])?;")
(unitary_args,) = re.findall(
    r"ifletGate::UnitaryMatrix\(unitary\)=gate\{"
    r"letmutspare=scratch\.take\(\)\.map\(\|s\|UnitaryScratch\{re:s\.real,im:s\.imag,\}\);"
    r"launch_unitary\(self\.client,&mutstate\.(real|imag),&mutstate\.(real|imag),"
    r"len,unitary,&mutspare,\)\?;"
    r"\*scratch=spare\.map\(\|s\|shots::State\{real:s\.re,imag:s\.im,\}\);",
    metal,
)
(metal_args,) = re.findall(
    r"}else\{launch_gate\(self\.client,&mutstate\.(real|imag),&mutstate\.(real|imag),"
    r"len,gate,&mutNone,\)\}",
    metal,
)
slots = {"real": 1, "imag": 2}
require(
    metal,
    "launch_ideal_counts(&execution.client,&execution.re_handle,"
    "&execution.im_handle,&weighted_counts_handle,shots,execution.len,)?;"
    "sync_client(&execution.client,&[&weighted_counts_handle])?;",
)

tree = ast.parse((ROOT / "python/qulomb_quri/sampler.py").read_text())
calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
for factory, extra in (
    ("create_vector_sampler", ""),
    ("create_vector_state_sampler", ", initial_state"),
):
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == factory)
    actual = [
        ast.unparse(c)
        for c in ast.walk(fn)
        if isinstance(c, ast.Call) and ast.unparse(c.func) == "_sample_native_circuit"
    ]
    if actual != [
        f"_sample_native_circuit(device, precision, rng, native_circuit, normalized_shots{extra})"
    ]:
        raise ValueError(actual)
for extra in ("", ", initial_state=initial_state"):
    expected = (
        "_sampling_backend.native_sample_counts(device, circuit, shots, "
        f"native_seed, precision=precision{extra})"
    )
    if sum(ast.unparse(c) == expected for c in calls) != 1:
        raise ValueError(expected)
for backend, (real, imag) in (
    ("metal", metal_args),
    ("metalUnitary", unitary_args),
    ("cuda", cuda_args),
):
    print(f"def {backend}Pair (p : A \u00d7 A) := (p.{slots[real]}, p.{slots[imag]})")
require(
    metal,
    "ExecutionPlan::new_with_readback_and_pre_dispatch_outputs(circuit,options,"
    "PlanBackendKind::MetalFused,&[DeviceAllocationMember::Output(counts_bytes),",
)
require(
    metal,
    "let(execution,(counts_handle,rows_handle,metadata_handle))="
    "execute_plan_to_device_with_lifecycle_and_allocation(&plan,Some(&mutlifecycle),",
)
require(
    metal,
    "letexecution=execute_to_device_with_fusion_and_extra(circuit,options,true,"
    "&[DeviceAllocationMember::Output(weighted_counts_bytes)],ideal_counts_readback,)?;",
)
print("""def standardInput : Sum C (C \u00d7 Option V) → C \u00d7 Option V
  | .inl c => (c, none)
  | .inr (c, v) => (c, v)""")
