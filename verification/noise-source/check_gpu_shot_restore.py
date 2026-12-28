"""Project the f32 QSV producer and both calls to the shared shot-reset kernel."""

import ast
import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

from check_cuda_trajectory_occurrences import _compile_lean
from check_cuda_trajectory_occurrences import project as cuda_projection
from check_metal_trajectory_occurrences import _metal_projection, _ordered
from check_quri_trajectory_bridge import HERE, ROOT, SAMPLER, _projection
from lower_density_factory import _call, _fn, _initial_planes, _kwargs
from lower_gpu_density import dynamic_cube, extract, squash
from lower_gpu_density_host import kernel_call, require_body
from negative_gpu_density import replace_once
from trajectory_host_probe import check_host
from trajectory_terminal_probe import (
    BINDING_REQUEST,
    CELL,
    CUDA,
    METAL,
    SHARED,
    _seams,
    _seed_projection,
)

LAUNCH = "crates/qulomb-core/src/simulator/runtime/cuda/kernels.rs"
STATE = ROOT / "python/qulomb_quri/state.py"


def _producer(state: str) -> str:
    # The bridge receipt also fixes imports, the readonly view, native_args,
    # PyO3 argument positions, validation, selected device and result conversion.
    sampler = (ROOT / SAMPLER).read_text()
    factory = _fn(sampler, "create_stochastic_vector_state_sampler")
    convert = _fn(state, "_convert_state")
    helper = _fn(state, "_copy_initial_state")
    if (
        ast.unparse(_call(factory, "_convert_state")) != "_convert_state(state, precision)"
        or _kwargs(_call(factory, "_stochastic_trajectory_counts"))["initial_state"]
        != "initial_state"
        or ast.unparse(_call(convert, "_copy_initial_state"))
        != "_copy_initial_state(quri_state.vector, precision)"
        or ast.unparse(_call(helper, "Precision")) != "Precision(precision)"
        or ast.unparse(helper.body[-1])
        != "return np.array(vector, dtype=dtype, order='C', copy=True)"
        or ast.unparse(helper.body[-2])
        != "dtype = np.complex64 if normalized_precision is Precision.F32 else np.complex128"
    ):
        raise ValueError("changed QSV copy or state sampler operand")
    return _initial_planes((ROOT / BINDING_REQUEST).read_text())


def _copy(source: str, name: str, launcher: str, inputs: tuple[str, str]) -> str:
    # Parse the complete dynamic item. Both RHS slots are independent reads.
    # Never choose a verdict by matching a mutant, digest or test label.
    body = squash(dynamic_cube(source, name))
    stores = re.fullmatch(
        rf"pubfn{name}<F:Float>\(initial_re:&\[F\],initial_im:&\[F\],"
        r"state_re:&mut\[F\],state_im:&mut\[F\],len:usize,\)\{"
        r"letindex=ABSOLUTE_POS;ifindex>=len\{terminate!\(\);\}"
        r"state_re\[index\]=(initial_re|initial_im)\[index\];"
        r"state_im\[index\]=(initial_re|initial_im)\[index\];\}",
        body,
    )
    if not stores:
        raise ValueError(f"unsupported copy grammar in {name}")
    args = re.findall(r"BufferArg::from_raw_parts\(([\w.]+)\.clone\(\),len\)", launcher)
    metal = inputs[0] == "initial_re"
    outputs = ["state_re", "state_im"] if metal else ["state.real", "state.imag"]
    call = kernel_call(
        name,
        "client" if metal else "context.client()",
        tuple((f"{arg}.clone()", "len") for arg in args),
        ("len",),
    )
    if len(args) != 4 or args[2:] != outputs or launcher.count(call) != 1:
        raise ValueError(f"changed current output planes in {name}")
    fields = {inputs[0]: "x.1", inputs[1]: "x.2"}
    bindings = {"initial_re": fields[args[0]], "initial_im": fields[args[1]]}
    return "(" + ", ".join(bindings[rhs] for rhs in stores.groups()) + ")"


def project(cell: str) -> str:
    """Lower operands independently of the separate stock source receipts."""
    metal = (ROOT / METAL).read_text()
    cuda = (ROOT / CUDA).read_text()
    kernels = (ROOT / LAUNCH).read_text()
    shared = (ROOT / SHARED).read_text()
    for host, label in ((metal, "Metal"), (cuda, "CUDA")):
        require_body(
            extract(host, "initial_state_parts"),
            f'gpu_initial_state_parts(initial, len, "{label}")',
            f"{label} initial trajectory state",
        )
    _ordered(
        squash(extract(shared, "gpu_initial_state_parts")),
        "InitialState::F32StateVector{re,im}=>{real.copy_from_slice(re);"
        "imaginary.copy_from_slice(im);}",
        "Ok((real,imaginary))",
    )
    split = "let(initial_re,initial_im)=initial_state_parts(request.options.initial_state,len)?;"
    begin = "letmutrng=initialize_rng(request.seed)?;"
    loop = "for_in0..shots{"
    cursor = "letmutapplication_index=0usize;"
    _ordered(
        squash(extract(metal, "run_trajectory")),
        split,
        "letinitial_re_handle=create_buffer(&client,f32::as_bytes(&initial_re))?;",
        "letinitial_im_handle=create_buffer(&client,f32::as_bytes(&initial_im))?;",
        begin,
        loop + "launch_copy_state(&client,&initial_re_handle,&initial_im_handle,"
        "&mutstate_re,&mutstate_im,len,)?;" + cursor,
    )
    _ordered(
        squash(extract(cuda, "run_cuda_trajectory")),
        split,
        "resource::CudaStateBuffers::initialize_from_parts(&context,&initial_re,&initial_im)",
        "letchannels=upload_channels(&context,&request,&channel_layouts)?;",
        begin,
        loop + 'catch_stage("cuda",LifecycleStage::Launch,||{'
        "kernels::launch_restore_trajectory_state(&context,&initial,&state,len)})?;" + cursor,
        "apply_channel(&context,&mutstate,&mutscratch,",
        "kernels::execute_prepared_gate(&context,&mutstate,",
    )
    _ordered(
        squash(extract(cuda, "apply_channel")),
        "select_branch(probabilities,rng)?",
        "kernels::launch_normalize_trajectory_state(context,scratch,len,inverse_norm)",
        "std::mem::swap(state,scratch);",
    )
    resource = (ROOT / LAUNCH).with_name("resource.rs").read_text()
    _ordered(
        squash(extract(resource, "initialize_from_parts")),
        "letreal=upload_f32(context,real)?;",
        "letimag=upload_f32(context,imag)?;",
        "Ok(Self{real,imag})",
    )
    limits = (ROOT / METAL).with_name("resource.rs").read_text()
    require_body(
        extract(limits, "required_address_type"),
        "if array_len > u32::MAX as usize || lanes.iter().any(|lane| lane.high != 0)"
        "{ AddressType::U64 } else { AddressType::U32 }",
        "Metal reset width",
    )
    require_body(
        extract(kernels, "required_address_type"),
        "if len > u32::MAX as usize || indices.iter().any(|index| *index > u32::MAX as usize)"
        "{ AddressType::U64 } else { AddressType::U32 }",
        "CUDA reset width",
    )
    m = squash(extract(metal, "launch_copy_state"))
    c = squash(extract(kernels, "launch_restore_trajectory_state"))
    _ordered(
        m,
        "required_address_type(len,&[logical_usize_lanes(len.saturating_sub(1))]);",
        "validate_address_type(client,address_type)?;",
        "restore_trajectory_state_kernel::launch_unchecked::<f32>(client,cube_count,cube_dim,address_type,",
    )
    _ordered(
        c,
        "cuda_address_type(context,len,&[len.saturating_sub(1)])?;",
        "restore_trajectory_state_kernel::launch_unchecked::<f32>(context.client(),cube_count,"
        "cube_dim,address_type,",
    )
    metal_pair = _copy(cell, "restore_trajectory_state_kernel", m, ("initial_re", "initial_im"))
    cuda_pair = _copy(cell, "restore_trajectory_state_kernel", c, ("initial.real", "initial.imag"))
    return f"""import GpuTrajectorySeeded
namespace NativeShotRestore
open GpuTrajectorySeeded (Backend)
{_producer(STATE.read_text())}
def snapshot (v : Fin n → A \u00d7 A) : List (A \u00d7 A) :=
  let owned := List.ofFn v
  match (borrowInitial (.f32 (owned.map Prod.fst) (owned.map Prod.snd)) : InitialPlanes A A) with
  | .f32 re im => re.zip im
  | _ => []

def store (b : Backend) (len lane : Nat) (initial : List (A \u00d7 A)) : Option (A \u00d7 A) :=
  if lane ≥ len then none else
    initial[lane]?.map fun x => match b with
      | .metal => {metal_pair}
      | .cuda => {cuda_pair}

def width (b : Backend) (len : Nat) : Nat :=
  let high := match b with
    | .metal => decide ((len - 1) / 2^32 ≠ 0)
    | .cuda => decide (len - 1 ≥ 2^32)
  if decide (len ≥ 2^32) || high then 64 else 32
end NativeShotRestore
"""


def _lower(out: Path) -> None:
    """Keep the ordinary custody checks on the live checkout, including both callers."""
    check_host(ROOT)
    expected = (HERE / "trajectory_terminal_source.sha256").read_text().splitlines()
    if _seams(ROOT) != dict(line.split() for line in expected):
        raise ValueError("changed trajectory terminal source")
    _metal_projection((ROOT / METAL).read_text())
    cuda_projection((ROOT / CUDA).read_bytes())
    bridge = _projection() + (HERE / "QuriTrajectoryBridge.lean").read_text()
    (out / "QuriTrajectoryBridge.lean").write_text(bridge)
    _seed_projection(ROOT, out)


def _check(out: Path) -> None:
    stock = (ROOT / CELL).read_text()
    swapped = replace_once(
        stock,
        "state_re[index] = initial_re[index];\n    state_im[index] = initial_im[index];",
        "state_re[index] = initial_im[index];\n    state_im[index] = initial_re[index];",
    )
    (out / "swap.patch").write_text(
        "".join(difflib.unified_diff(stock.splitlines(True), swapped.splitlines(True), CELL, CELL))
    )
    for tag, cell in (("stock", stock), ("swap", swapped), ("restored", (ROOT / CELL).read_text())):
        projected = out / "NativeShotRestore.lean"
        projected.write_text(project(cell))
        (out / f"{tag}.projection.lean").write_bytes(projected.read_bytes())
        _compile_lean(projected, out)
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", str(HERE / "GpuShotRestore.lean")],
            cwd=out,
            text=True,
            capture_output=True,
            check=False,
        )
        log = result.stdout + result.stderr
        (out / f"{tag}.log").write_text(log)
        (out / f"{tag}.exit").write_text(f"{result.returncode}\n")
        if tag == "swap":
            # Lean can print the same product projections numerically or by field name.
            goals = re.findall(
                r"case (metal|cuda)\n(?:(?!\ncase ).)*?⊢ "
                r"\(\(v i\)\.(?:2|snd), \(v i\)\.(?:1|fst)\) = v i",
                log,
                re.DOTALL,
            )
            if result.returncode != 1 or sorted(goals) != ["cuda", "metal"]:
                raise ValueError(f"expected a typed lane mismatch on both backends:\n{log}")
        elif result.returncode or "sorryAx" in log:
            raise ValueError(log)
    if (out / "stock.projection.lean").read_bytes() != projected.read_bytes():
        raise ValueError("restored projection differs")
    print("QSV shot restore: stock / swapped shared source operands / restored (0/1/0)")


def main(out: Path) -> None:
    """Compile the shared proof interfaces once in a fresh private directory."""
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("expected Lean 4.36.0")
    out.mkdir(mode=0o700)
    os.environ["LEAN_NUM_THREADS"] = "1"
    os.environ["LEAN_PATH"] = os.pathsep.join((str(out), os.environ["LEAN_PATH"]))
    sys.path.append(str(HERE.parent / "pair-index"))
    _lower(out)
    for name in (
        "MeasurementSeed",
        "ConditionalPath",
        "Kraus",
        "TrajectoryTerminal",
        "CpuShotController",
        "ActualGpuTrajectorySeed",
        "GpuTrajectorySeeded",
        "GpuDensityExecution",
        "QuriTrajectoryBridge",
    ):
        source = out / f"{name}.lean"
        if not source.exists():
            base = HERE.parent / "pair-index" if name == "MeasurementSeed" else HERE
            source.write_bytes((base / source.name).read_bytes())
        _compile_lean(source, out)
    _check(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
