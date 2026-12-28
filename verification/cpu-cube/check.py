"""Bind typed CubeCL gate launches and the shared pair operation to the current Rust source."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent / "gate-roundoff"))
sys.path.insert(0, str(HERE.parent / "noise-source"))
sys.path.insert(0, str(HERE.parent / "heterogeneous-plan-source"))
from cpu_run_source import matches_cpu_run  # noqa: E402
from lower_gpu_density import dynamic_cube, extract, squash  # noqa: E402
from lower_scalar_cpu import current  # noqa: E402

CPU = "simulator/cpu/kernels.rs"
HOST = "simulator/runtime/host.rs"
GPU = "simulator/gpu.rs"
DISPATCH = "simulator/dispatch.rs"
STATE = "statevector.rs"
RESOURCE = "simulator/metal/resource.rs"
METAL = "simulator/metal/dispatch.rs"
CUDA = "simulator/runtime/cuda/kernels.rs"
KERNELS = {
    gate: f"kernels/{module}.rs"
    for module in (
        "single_qubit",
        "two_qubit",
        "controlled",
        "swap",
        "multi_controlled",
        "pauli_rotation",
        "unitary",
    )
    for gate in (("cnot", "cz", "toffoli") if module == "controlled" else (module,))
}
PAIR = KERNELS["single_qubit"]
COEFFICIENTS = [f"m{rc}_{part}" for rc in ("00", "01", "10", "11") for part in ("re", "im")]
AMPLITUDES = ["a0_re", "a0_im", "a1_re", "a1_im"]
PLANES = ["re[i0]", "im[i0]", "re[i1]", "im[i1]"]


def _need(condition: bool, where: str) -> None:
    if not condition:
        raise ValueError(f"unexpected CubeCL source: {where}")


def _one(pattern: str, text: str) -> re.Match[str]:
    matches = list(re.finditer(pattern, text))
    _need(len(matches) == 1, pattern)
    return matches[0]


def _typed(sources: dict[str, str]) -> None:
    for gate, path in KERNELS.items():
        name = f"apply_{gate}_kernel"
        code = squash(extract(sources[path], name))
        _need(code.startswith(f"pubfn{name}<F:Float"), name)
        formals = code.partition("{")[0]
        planes = "input_re:&[F],input_im:&[F]" if gate == "unitary" else "re:&mut[F],im:&mut[F]"
        _need(planes in formals and not re.search("f32|f64", formals), name)
        prefix = squash(sources[path]).partition(f"pubfn{name}<")[0]
        prefix = prefix.removesuffix("#[allow(clippy::too_many_arguments)]")
        _need(prefix.endswith('#[cube(launch_unchecked,address_type="dynamic")]'), name)
    for host, scalar in ((METAL, "f32"), (CUDA, "f32"), (CPU, "F")):
        source = squash(sources[host])
        for gate in KERNELS:
            launch = f"apply_{gate}_kernel::launch_unchecked"
            total = source.count(launch)
            expected = (
                {"two_qubit": 0, "single_qubit": 3, "cnot": 2}.get(gate, 1) if host == CUDA else 1
            )
            _need(
                total == expected and source.count(f"{launch}::<{scalar}>(") == total,
                f"{host}/{gate}",
            )


def _gpu(source: str, metal: bool) -> tuple[str, str, list[int]]:
    code = squash(extract(source, "launch_single_qubit"))
    divisor = _one(r"letpair_count=len/(\d+);", code)[1]
    if metal:
        stride = "letstride=logical_qubit_mask(target)?;letstride_lanes=logical_lanes(stride);"
        args = ("client", "re_handle", "im_handle", "stride_lanes.low,stride_lanes.high")
    else:
        stride = "letstride=1usize<<target;let(stride_low,stride_high)=logical_lanes(stride);"
        args = ("context.client()", "buffers.real", "buffers.imag", "stride_low,stride_high")
    client, real, imag, lanes = args
    _need(stride in code and f"gate_grid({client},pair_count,address_type)" in code, "GPU grid")
    binding = _one(r"let\[([\w,]+)\]=matrix.kernel_entries\(\);", code)[1].split(",")
    prefix = (
        f"{client},cube_count,cube_dim,address_type,"
        f"BufferArg::from_raw_parts({real}.clone(),len),"
        f"BufferArg::from_raw_parts({imag}.clone(),len),{lanes},pair_count,"
    )
    call = _one(r"apply_single_qubit_kernel::launch_unchecked::<f(32|64)>\(([^;]*)\);", code)
    _need(call[2].startswith(prefix), "GPU pair operands")
    actual = call[2].removeprefix(prefix).rstrip(",").split(",")
    return call[1], divisor, [binding.index(arg) for arg in actual]


def _gpu_widths(source: str, dispatch: str, state: str) -> dict[str, str]:
    for operation in ("run", "prepare"):
        args = "(circuit,options,gate_fusion)"
        cuda = squash(extract(dispatch, f"{operation}_cuda"))
        vulkan = squash(extract(dispatch, f"{operation}_vulkan"))
        _need(
            f"matchoptions.precision{{Precision::F32=>{operation}_cuda_f32{args},"
            f"Precision::F64=>super::gpu::Gpu::Cuda.{operation}{args},}}"
            in cuda
            and f"super::gpu::Gpu::Vulkan.{operation}{args}" in vulkan
            and "self.execute(circuit,options,fusion," in squash(extract(source, operation)),
            "GPU dispatch",
        )
    execute = squash(extract(source, "execute"))
    _need(
        "letmutstate=plan.initial_state().materialize(len,options.precision)?;" in execute
        and "matchstate.parts_mut(){" in execute,
        "GPU state",
    )
    parts = _one(r"pubenumStateVectorPartsMut<'a>\{((?:F\d+\{[^{}]+\},)+)\}", squash(state))[1]
    widths = {}
    for width in ("32", "64"):
        _need(
            f"StateVectorPartsMut::F{width}{{re,im}}=>{{"
            "self.launch(client,limit,&plan,re,im,transfer)}" in execute,
            "GPU planes",
        )
        planes = _one(rf"F{width}\{{re:&'amut\[f(32|64)\],im:&'amut\[f(32|64)\],", parts)
        _need(planes[1] == planes[2], "GPU plane widths")
        widths[f"vulkan{width}"] = planes[1]
        if width == "64":
            widths["cuda64"] = planes[1]
    launch = squash(extract(source, "launch"))
    _need(
        "letmutre=runtime::host::upload(&client,real)?;"
        "letmutim=runtime::host::upload(&client,imag)?;"
        "launch_state::<F>(&client,&mutre,&mutim,real.len(),plan.circuit(),"
        "operations.as_deref(),)?;"
        "letresident=Resident{gpu:self,client,re,im,len:real.len(),"
        "precision:plan.options().precision,limit,};resident.synchronize()?;"
        "iftransfer{resident.read(&resident.re,real)?;resident.read(&resident.im,imag)?;}"
        "Ok(resident)}" in launch,
        "GPU transfer",
    )
    return widths


def _shared(source: str, gpu_widths: dict[str, str]) -> dict[str, tuple[str, str, list[int]]]:
    widths = gpu_widths.copy()
    for width in ("32", "64"):
        run = squash(extract(source, f"run_f{width}"))
        _need(f"StateVectorPartsMut::F{width}{{re,im}}=state.parts_mut()" in run, "CPU planes")
        call = _one(r"run::<f(32|64)>\(circuit,re,im,lowered_operations,?\)", run)
        widths[f"cpu{width}"] = call[1]
        for suffix, offset in (("", "0"), ("_with_offset", "target_offset")):
            name = f"launch_f{width}{suffix}"
            wrapper = squash(extract(source, name)).partition("{")[2]
            _need(wrapper == f"launch::<f{width}>(client,re,im,len,gate,{offset})}}", name)
    compact = squash(source)
    for width, fuse, value in (("32", "true", "valueasf32"), ("64", "false", "value")):
        _need(
            f"implAmplitudeforf{width}{{constFUSE_ROTATIONS:bool={fuse};"
            f"fncoefficient(value:f64)->Self{{{value}}}}}" in compact,
            f"CPU coefficient f{width}",
        )
    resident = squash(extract(source, "resident"))
    _need(
        resident.endswith(
            "{host::with_client(|client|{letmutreal=host::upload(client,re)?;"
            "letmutimag=host::upload(client,im)?;execute(client,&mutreal,&mutimag,re.len())?;"
            "host::read_into(client,real,re)?;host::read_into(client,imag,im)})}"
        ),
        "CPU readback",
    )
    _need(matches_cpu_run(source), "CPU run")
    shared = squash(extract(source, "launch_state"))
    for part in (
        "try_gates(circuit.gates(),&mut|gate|{launch::<F>(client,re,im,len,gate,0)})",
        "launch_diagonal::<F>(client,re,im,len,run.gates())?",
        "LoweredOperation::SingleQubitGate(gate)=>launch::<F>(client,re,im,len,gate,0)?",
        "launch_single::<F>(client,re,im,len,target_matrix.target,"
        "SingleQubitMatrixF64{re:matrix.re.map(f64::from),im:matrix.im.map(f64::from),}",
    ):
        _need(part in shared, "shared launch")
    launch = squash(extract(source, "launch"))
    _need(
        "ifletSome((target,matrix))=gate.single_qubit_matrix_f64(){"
        "returnlaunch_single::<F>(client,re,im,len,index(target)?,matrix);}" in launch,
        "CPU raw pair",
    )
    grid = squash(extract(source, "grid"))
    _need(
        grid.endswith(
            "{letaddress=ifhost::is_cpu(client)||work>(1<<30){AddressType::U64}"
            "else{AddressType::U32};gate_grid(client,work,address)"
            ".map_err(CoreError::BackendExecutionFailed)}"
        ),
        "logical grid",
    )
    host = squash(extract(source, "launch_single"))
    divisor = _one(r"letpair_count=len/(\d+);", host)[1]
    setup = (
        "letstride=logical_qubit_mask(target)?;"
        f"letpair_count=len/{divisor};"
        "let(count,dim,address)=grid(client,pair_count)?;"
        "letr=matrix.re.map(F::coefficient);leti=matrix.im.map(F::coefficient);"
    )
    prefix = (
        "client,count,dim,address,"
        "BufferArg::from_raw_parts(re.clone(),len),BufferArg::from_raw_parts(im.clone(),len),"
        "strideasu32,(stride>>32)asu32,pair_count,"
    )
    call = _one(r"apply_single_qubit_kernel::launch_unchecked::<F>\(([^;]+)\);", host)
    _need(host.partition("{")[2] == setup + "unsafe{" + call[0] + "}Ok(())}", "CPU pair setup")
    args = call[1]
    _need(args.startswith(prefix), "CPU pair operands")
    names = [f"{plane}[{slot}]" for slot in range(4) for plane in ("r", "i")]
    slots = [names.index(arg) for arg in args.removeprefix(prefix).rstrip(",").split(",")]
    return {key: (width, divisor, slots) for key, width in widths.items()}


def _kernel(source: str) -> tuple[str, list[str]]:
    body = squash(dynamic_cube(source, "apply_single_qubit_kernel"))
    signature = (
        "pubfnapply_single_qubit_kernel<F:Float+LaunchArg>(re:&mut[F],im:&mut[F],"
        "stride_low:u32,stride_high:u32,pair_count:usize,"
        + "".join(f"{name}:F," for name in COEFFICIENTS)
        + "){ifABSOLUTE_POS>=pair_count{terminate!();}"
        "letstride=restore_logical_index(stride_low,stride_high);letpair=ABSOLUTE_POS;"
    )
    _need(body.startswith(signature), "pair signature and guard")
    _need(
        squash(extract(source, "restore_logical_index")).endswith(
            "{((lowasu64)|((highasu64)<<32))asusize}"
        ),
        "pair stride",
    )
    statements = body.removeprefix(signature).removesuffix(";}").split(";")
    _need(len(statements) == 12, "pair body")
    address = []
    for name, stmt in zip(("block", "offset", "i0", "i1"), statements[:4], strict=True):
        equation = stmt.removeprefix(f"let{name}=")
        _need(equation != stmt and re.fullmatch(r"[\w%+*/()]+", equation) is not None, name)
        address.append(f"  let {name} := {equation}")
    for name, plane, stmt in zip(AMPLITUDES, PLANES, statements[4:8], strict=True):
        _need(stmt == f"let{name}={plane}", "pair input")
    expressions = []
    for plane, stmt in zip(PLANES, statements[8:], strict=True):
        _need(stmt.startswith(f"{plane}="), "pair write")
        rhs = stmt.removeprefix(f"{plane}=")
        # fma(x, y, -0) rounds each product before the ordered additions.
        rhs, products = re.subn(r"fma\((\w+),(\w+),F::new\(-0\.0f32\)\)", r"\1*\2", rhs)
        _need(products == 4, "rounded products")
        _need(re.fullmatch(r"[\w+*()\-]+", rhs) is not None, "pair write")
        expressions.append(rhs)
    return "\n".join(address), expressions


def _action(order: list[int], expressions: list[str]) -> str:
    operands = {name: f"(m {i})" for name, i in zip(COEFFICIENTS, order, strict=True)}
    operands.update({name: f"(a {i})" for i, name in enumerate(AMPLITUDES)})
    r0, i0, r1, i1 = [re.sub(r"\w+", lambda m: operands[m[0]], rhs) for rhs in expressions]
    return f"(({r0}, {i0}), ({r1}, {i1}))"


def _boundary(sources: dict[str, str]) -> None:
    for path, name, code in (
        (HOST, "is_cpu", "client.service_id().service==std::any::TypeId::of::<CpuServer>()"),
        (
            HOST,
            "upload",
            "letbytes=T::as_bytes(data);if!is_cpu(client){"
            "returnallocate(client,bytes.len(),||client.create_from_slice(bytes));}",
        ),
        (GPU, "read", "dst.copy_from_slice(F::from_bytes(&bytes))"),
        (HOST, "with_client", "cubecl::Device::Cpu(Default::default()).client()"),
        (HOST, "upload", "dst.copy_from_slice(bytes);Ok(handle)"),
        (HOST, "read_into", "dst.copy_from_slice(T::from_bytes(&bytes))"),
        (STATE, "logical_qubit_mask", "Ok(1u64<<qubit)"),
        (STATE, "from_u64", "Self{low:valueasu32,high:(value>>32)asu32,}"),
        (RESOURCE, "logical_lanes", "LogicalIndexLanes::from_u64(value)"),
        (CUDA, "logical_lanes", "logical_lanes_u64(valueasu64)"),
        (CUDA, "logical_lanes_u64", "(valueasu32,(value>>32)asu32)"),
    ):
        _need(code in squash(extract(sources[path], name)), name)


def _project(sources: dict[str, str]) -> str:
    _typed(sources)
    _boundary(sources)
    pack = squash(extract(sources["gate.rs"], "kernel_entries"))
    _need(
        pack.endswith(
            "{let[r00,r01,r10,r11]=self.re;let[i00,i01,i10,i11]=self.im;"
            "[r00,i00,r01,i01,r10,i10,r11,i11]}"
        ),
        "matrix upload",
    )
    address, expressions = _kernel(sources[PAIR])
    launches = {
        **_shared(sources[CPU], _gpu_widths(sources[GPU], sources[DISPATCH], sources[STATE])),
        "metal": _gpu(sources[METAL], True),
        "cuda": _gpu(sources[CUDA], False),
    }
    widths = []
    work = []
    actions = []
    for device, (width, divisor, slots) in launches.items():
        widths.append(f"  | .{device} => {width}")
        work.append(f"  | .{device} => len / {divisor}")
        actions.append(f"  | .{device} => {_action(slots, expressions)}")
    return f"""import PairGeometry

namespace CpuCube

inductive Device where
  | cpu32 | cpu64 | metal | cuda | cuda64 | vulkan32 | vulkan64

def precision : Device → Nat
{chr(10).join(widths)}

def work (device : Device) (len : Nat) : Nat :=
  match device with
{chr(10).join(work)}

def restore (v : Nat) : Nat :=
  v % 2^32 ||| (((v >>> 32) % 2^32) <<< 32)

def address (q pair : Nat) (member : Fin 2) : Nat :=
  let stride := restore (2^q)
{address}
  if member.val = 0 then i0 else i1

def action {{A : Type}} [Add A] [Sub A] [Mul A]
    (device : Device) (m a : Nat → A) : Prod (Prod A A) (Prod A A) :=
  match device with
{chr(10).join(actions)}

end CpuCube

""" + (HERE / "Pair.lean").read_text()


def _check(out: Path, sources: dict[str, str], rejection: str = "") -> None:
    projection = _project(sources)
    projection += current(sources["gate.rs"]) + "\n"
    projection += (HERE.parent / "gate-roundoff/SharedPair.lean").read_text()
    lean = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin", "CpuCube.lean"],
        cwd=out,
        env=os.environ | {"LEAN_PATH": str(out)},
        text=True,
        input=projection,
        capture_output=True,
        check=False,
    )
    log = lean.stdout + lean.stderr
    if rejection:
        if lean.returncode != 0 and any(
            f"'CpuCube.{rejection}'" in line and "sorryAx" in line for line in log.splitlines()
        ):
            return
        raise ValueError(f"expected Lean to reject {rejection}: {log}")
    if lean.returncode or "sorryAx" in log:
        raise ValueError(log)
    for theorem in (
        "typed",
        "active",
        "restore_exact",
        "slot",
        "in_range",
        "unique_writer",
        "complex_pair",
        "rounded_pair",
        "angles",
        "fixed_matrices",
    ):
        _need(f"'CpuCube.{theorem}'" in log, f"missing theorem {theorem}")
    print(log, end="")


def _mutants(out: Path, sources: dict[str, str]) -> None:
    state = sources[STATE]
    start = state.index("pub enum StateVectorPartsMut")
    end = state.index("\n}", start)
    narrowed = state[:start] + state[start:end].replace("[f64]", "[f32]") + state[end:]
    _check(out, sources | {STATE: narrowed}, "typed")
    print("rejected StateVectorPartsMut::F64 / typed")
    for path, name, pattern, replacement, theorem in (
        (GPU, "launch", "&mut re,", "&mut im,", "GPU transfer"),
        (GPU, "execute", "re, im, transfer", "im, re, transfer", "GPU planes"),
        (DISPATCH, "run_cuda", "Gpu::Cuda.run", "Gpu::Vulkan.run", "GPU dispatch"),
        (CPU, "run", "launch_state::<F>", "launch_state::<f32>", "CPU run"),
        (CPU, "grid", "AddressType::U64", "AddressType::U32", "logical grid"),
        (CPU, "launch_state", "launch::<F>", "launch::<f32>", "shared launch"),
        (CPU, "run_f64", "run::<f64>", "run::<f32>", "typed"),
        (CPU, "launch_single", r"len\s*/\s*2", "len / 3", "active"),
        (CPU, "launch_single", r"r\[0\],\s*i\[0\]", "i[0], r[0]", "complex_pair"),
        (METAL, "launch_single_qubit", r"r10,\s*i10,", "i10, r10,", "complex_pair"),
        (CUDA, "launch_single_qubit", r"r01,\s*i01,", "i01, r01,", "complex_pair"),
        (PAIR, "apply_single_qubit_kernel", r"i0\s*\+\s*stride", "i0 + stride + 1", "slot"),
        (PAIR, "apply_single_qubit_kernel", r"-\s*fma\(m00_im", "+ fma(m00_im", "complex_pair"),
        (PAIR, "apply_single_qubit_kernel", r"-0\.0f32", "0.0f32", "rounded products"),
        (PAIR, "apply_single_qubit_kernel", r"-0\.0f32", "1.0f32", "rounded products"),
        (PAIR, "apply_single_qubit_kernel", r"a0_re = re\[i0\]", "a0_re = re[i1]", "pair input"),
        (PAIR, "apply_single_qubit_kernel", r"im\[i1\] = fma", "re[i1] = fma", "pair write"),
        (
            PAIR,
            "apply_single_qubit_kernel",
            r"fma\(m00_re, a0_re, F::new\(-0\.0f32\)\)",
            "m00_re * a0_re",
            "rounded products",
        ),
        (
            PAIR,
            "apply_single_qubit_kernel",
            r"(fma\(m01_re, a1_re, [^;]*?\)\))\s*-\s*(fma\(m01_im, a1_im, [^;]*?\)\))",
            r"(\1 - \2)",
            "complex_pair",
        ),
        ("gate.rs", "phase_product", r"cos_a \* cos_b -", "cos_a * cos_b +", "angles"),
        (
            "gate.rs",
            "single_qubit_matrix_f64",
            r"im: \[0.0, -1.0,",
            "im: [0.0, 1.0,",
            "fixed_matrices",
        ),
        (HOST, "upload", "dst.copy_from_slice", "dst.swap_with_slice", "upload"),
        (CUDA, "logical_lanes_u64", r">>\s*32", ">> 31", "logical_lanes_u64"),
        (CPU, "launch_f64_with_offset", "gate, target_offset", "gate, 0", "launch_f64_with_offset"),
        (CPU, "resident", r"client,\s*real,\s*re", "client, imag, re", "CPU readback"),
        (CPU, "launch_single", r"re\.clone\(\)", "im.clone()", "CPU pair operands"),
        (METAL, "launch_cnot", "::<f32>", "::<f64>", f"{METAL}/cnot"),
    ):
        body = extract(sources[path], name)
        changed, matches = re.subn(pattern, replacement, body, count=1)
        _need(matches == 1 and body != changed, f"stale mutation {name}: {pattern}")
        mutated = sources | {path: sources[path].replace(body, changed)}
        if theorem in {"typed", "active", "complex_pair", "slot", "angles", "fixed_matrices"}:
            _check(out, mutated, theorem)
        else:
            try:
                _project(mutated)
            except ValueError as error:
                if str(error) != f"unexpected CubeCL source: {theorem}":
                    raise
            else:
                raise ValueError(f"accepted invalid binding {theorem}")
        print(f"rejected {path}:{name} / {theorem}")


def main(root: Path) -> None:
    """Check the live typed launches and reject targeted mutations of the same Rust sources."""
    version = subprocess.check_output(["lean", "--version"], text=True)
    _need(version.startswith("Lean (version 4.36.0,"), "Lean toolchain")
    sources = {
        path: (root / "crates/qulomb-core/src" / path).read_text()
        for path in {
            *KERNELS.values(),
            CPU,
            GPU,
            DISPATCH,
            METAL,
            CUDA,
            "gate.rs",
            HOST,
            STATE,
            RESOURCE,
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for path in ("pair-index/PairIndex.lean", "gpu-pair-source/PairGeometry.lean"):
            name = Path(path).name
            (out / name).write_bytes((HERE.parent / path).read_bytes())
            subprocess.run(
                ["lean", "-DwarningAsError=true", "-o", Path(name).with_suffix(".olean"), name],
                cwd=out,
                env=os.environ | {"LEAN_PATH": tmp},
                check=True,
            )
        _check(out, sources)
        _mutants(out, sources)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1])
