"""Check both CUDA state paths and their retained reduction outputs."""

import re
import subprocess
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract, squash

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1] / "crates/qulomb-core/src/simulator"
CUDA = "runtime/cuda/execution.rs"
FILES = (
    CUDA,
    "dispatch.rs",
    "gpu.rs",
    "device_reduction.rs",
    "prepared.rs",
    "runtime.rs",
    "runtime/folded.rs",
    "../../../qulomb-python/src/simulator/core.rs",
)


def ordered(body: str, events: dict[str, str]) -> str:
    """Preserve the unique source occurrence of each required step."""
    for marker in events:
        if body.count(marker) != 1:
            raise ValueError(f"missing or repeated CUDA event: {marker}")
    return ", ".join("." + events[token] for token in sorted(events, key=body.index))


def lower(sources: dict[str, str]) -> str:
    """Extract the state route, terminal fences and reduction widths."""

    def body(path: str, name: str) -> str:
        return squash(extract(sources[path], name))

    routes = []
    for method, prepared in (("run", "false"), ("prepare", "true")):
        dispatch = body("dispatch.rs", method + "_cuda")
        for p in ("f32", "f64"):
            (handler,) = re.findall(
                rf"Precision::{p.upper()}=>([\w:.]+)\(circuit,options,gate_fusion\),", dispatch
            )
            path = {
                f"{method}_cuda_f32": "direct",
                f"super::gpu::Gpu::Cuda.{method}": "shared",
            }.get(handler)
            if not path:
                raise ValueError("unexpected CUDA handler")
            routes.append(f"  | .{p}, {prepared} => .{path}")

    if not body(CUDA, "prepare_f32").endswith("{self.execute_to_device(request)}"):
        raise ValueError("unexpected prepared CUDA f32 readback")
    if not body(CUDA, "run_f32").endswith(
        '{letstate=self.execute_to_device(request)?;readback_state(&state.context,state.buffers,state.len,"CUDAexecution")}'
    ):
        raise ValueError("unexpected CUDA f32 state readback")
    if "self.execute(circuit,options,fusion,PlanReadback::NoReadback)?;" not in body(
        "gpu.rs", "prepare"
    ) or "backend:Some(PreparedBackend::Gpu(resident))" not in body("gpu.rs", "prepare"):
        raise ValueError("expected retained resident without host readback")
    if "self.execute(circuit,options,fusion,PlanReadback::StateVector)?;" not in body(
        "gpu.rs", "run"
    ) or "lettransfer=matches!(readback,PlanReadback::StateVector);" not in body(
        "gpu.rs", "execute"
    ):
        raise ValueError("unexpected GPU state readback mode")
    direct = body(CUDA, "execute_to_device")
    read = body(CUDA, "readback_statevector")
    if not direct.endswith(
        "sync_client(&context,&[&buffers.real,&buffers.imag])?;Ok(PreparedCudaState{context,buffers,len,})}"
    ):
        raise ValueError("CUDA planes must be fenced before publication")
    direct_reads = ordered(
        read,
        {
            ".read_one(buffers.real.clone())": "real",
            ".read_one(buffers.imag.clone())": "imag",
        },
    )
    shared = body("gpu.rs", "launch")
    shared_events = ordered(
        shared,
        {
            "resident.synchronize()?;": "fence",
            "resident.read(&resident.re,real)?;": "real",
            "resident.read(&resident.im,imag)?;": "imag",
        },
    )
    if (
        not shared.endswith(
            "resident.synchronize()?;iftransfer{resident.read(&resident.re,real)?;resident.read(&resident.im,imag)?;}Ok(resident)}"
        )
        or "precision:plan.options().precision," not in shared
    ):
        raise ValueError("invalid resident publication")
    if "decode_f32_readback(&readback,expectation_count,readback_context," not in body(
        CUDA, "read_expectations"
    ):
        raise ValueError("unexpected CUDA expectation count")
    direct_output = ordered(
        body(CUDA, "read_expectations"),
        {
            "sync_client(&self.context,&[&output_handle])?;": "fence",
            ".read_one(output_handle.clone())": "result",
        },
    )
    shared_read = body("device_reduction.rs", "read_expectations")
    shared_output = ordered(
        shared_read,
        {
            "client.sync_buffers([&output])": "fence",
            ".read_one(output)": "result",
        },
    )
    if "ifbytes.len()!=count*size_of::<F>()" not in shared_read:
        raise ValueError("changed shared reduction byte count")
    (width,) = re.findall(
        r"expected_bytes=expected_len\*std::mem::size_of::<f(32|64)>",
        body(CUDA, "decode_f32_readback"),
    )
    (scalar,) = re.findall(
        r"Precision::F64=>device_reduction::evaluate::<f(32|64)>", body("gpu.rs", "evaluate")
    )
    detached = body("prepared.rs", "dispose_with")
    if not detached.endswith(
        "letbackend=self.backend.take();drop(self.host.take());matchbackend{Some(backend)=>release(backend),None=>Ok(()),}}"
    ):
        raise ValueError("dispose must detach both owners before release")
    release = body("prepared.rs", "dispose")
    if (
        "PreparedBackend::Gpu(state)=>state.synchronize()," not in release
        or "PreparedBackend::Cuda(state)=>state.close()," not in release
    ):
        raise ValueError("changed release target")
    if not body(CUDA, "close").endswith("{letresult=self.synchronize();drop(self);result}"):
        raise ValueError("CUDA close must synchronize before dropping the state")
    return f"""
def route : Precision → Bool → Path
{chr(10).join(routes)}

def finish : Path → Bool → List Event
  | .direct, false => [.fence, {direct_reads}]
  | .shared, false => [{shared_events}]
  | _, true => [.fence]

def output : Path → Nat → Prod (List Event) Nat
  | .direct, n => ([{direct_output}], n * {int(width) // 8})
  | .shared, n => ([{shared_output}], n * {int(scalar) // 8})

def release : Path → List Event
  | .direct | .shared => [.detach, .fence]
"""


def verify(code: str) -> None:
    """Elaborate with the same admission model used by the public routes."""
    proof = "\n".join(
        (
            (HERE.parent / "device-admission/Admission.lean").read_text(),
            (HERE / "Lifecycle.lean").read_text(),
            code,
            (HERE / "LifecycleCheck.lean").read_text(),
        )
    )
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin"],
        input=proof,
        text=True,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if "sorryAx" in result.stdout:
        raise ValueError("unproved CUDA statement")
    for line in result.stdout.splitlines():
        if line.startswith("'CudaLifecycle."):
            print(line)


def main() -> None:
    """Verify the checked-in source before exercising isolated mutants."""
    sources = {file: (SIM / file).read_text() for file in FILES}
    receipt = "".join(
        f"{sha256(text.encode()).hexdigest()}  {file}\n" for file, text in sources.items()
    )
    if receipt != (HERE / "lifecycle.sha256").read_text():
        raise ValueError("CUDA lifecycle sources changed, inspect paths before re-binding")
    try:
        verify(lower(sources))
    except subprocess.CalledProcessError as error:
        print(error.stdout)
        raise
    for path, old, new in (
        ("dispatch.rs", "super::gpu::Gpu::Cuda.run(", "cpu::run("),
        ("gpu.rs", "device_reduction::evaluate::<f64>", "device_reduction::evaluate::<f32>"),
        ("gpu.rs", "resident.synchronize()?;", ""),
        (
            "gpu.rs",
            "resident.read(&resident.re, real)?;\n            resident.read(&resident.im, imag)?;",
            "resident.read(&resident.im, imag)?;\n            resident.read(&resident.re, real)?;",
        ),
        ("gpu.rs", "fusion, PlanReadback::NoReadback", "fusion, PlanReadback::StateVector"),
        (CUDA, "self.execute_to_device(request)\n", "self.execute_to_device(request)?\n"),
        (CUDA, "let result = self.synchronize();", "let result = Ok(());"),
        (CUDA, ".read_one(buffers.imag.clone())", ".read_one(buffers.real.clone())"),
        (
            CUDA,
            "expected_len * std::mem::size_of::<f32>()",
            "expected_len * std::mem::size_of::<f64>()",
        ),
        ("prepared.rs", "drop(self.host.take());\n        match backend", "match backend"),
        ("device_reduction.rs", "client.sync_buffers([&output])", "client.sync()"),
    ):
        if sources[path].count(old) != 1:
            raise ValueError(f"ambiguous mutation: {old}")
        try:
            candidate = lower({**sources, path: sources[path].replace(old, new)})
        except ValueError:
            print("Rejected CUDA source mutation:", old.strip().splitlines()[0])
            continue
        try:
            verify(candidate)
        except subprocess.CalledProcessError as error:
            if (
                "is not definitionally equal" not in error.stdout
                or "CudaLifecycle.reduction' depends on axioms: [sorryAx]" not in error.stdout
            ):
                raise
            print("Rejected CUDA proof mutation:", old)
            continue
        raise ValueError(f"accepted CUDA mutation: {old}")


if __name__ == "__main__":
    main()
