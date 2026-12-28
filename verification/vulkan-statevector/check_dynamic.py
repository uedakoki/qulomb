"""Bind Vulkan launch sizes and kernel guards to the checked shared grid."""

import re
import runpy
import subprocess
from pathlib import Path

from lower_gpu_density import extract, squash

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "crates/qulomb-core/src"
RAW = HERE.parent / "raw-gpu-geometry"
geometry = runpy.run_path(str(RAW / "check.py"))


def launch_args(host: str, name: str) -> tuple[str, list[str]]:
    """Recover the actual call prefix and arguments, including nested BufferArg calls."""
    prefix, marker, rest = host.partition(f"{name}::launch_unchecked::<")
    if not marker or marker in rest:
        raise ValueError(f"ambiguous launch: {name}")
    call = rest.split(">(", 1)[1]
    depth = 1
    for i, ch in enumerate(call):
        depth += (ch == "(") - (ch == ")")
        if not depth:
            return prefix, geometry["_args"](call[:i])
    raise ValueError(f"unclosed launch: {name}")


def check_launch(host: str, kernel: str, name: str, work: str, guard: str, arg: str) -> None:
    """Match the host work, emitted bound slot and leading kernel predicate."""
    prefix, args = launch_args(squash(host), name)
    declaration = extract(kernel, name)
    annotations = squash(kernel[: kernel.index(declaration)]).removesuffix("pub(crate)")
    if not re.search(
        r'#\[cube\(launch_unchecked,address_type="dynamic"\)\](?:#\[allow\([^]]+\)\])?$',
        annotations,
    ):
        raise ValueError(f"{name}: missing CubeCL dynamic launch")
    shader = squash(declaration)
    sig, body = shader.split("){", 1)
    params = [a.split(":")[0] for a in geometry["_args"](sig.split("(", 1)[1])]
    if len(args) != 4 + len(params) or args[4 + params.index(guard)] != arg:
        raise ValueError(f"{name}: guard argument")
    if work.startswith("fold:"):
        size = work.removeprefix("fold:")
        grid = f"letdim=CubeDim::new(client,{size});"
        if name == "first":
            if "first::launch_unchecked::<" not in squash(extract(host, "evaluate_batch")):
                raise ValueError("first: outside evaluate_batch")
            grid = "letmutdim=CubeDim::new(client,self.pitch);dim.y=dim.y.min(2);"
        grid += f"letgrid=calculate_cube_count_elemwise(client,{size},dim);"
        if not re.search(
            re.escape(grid) + r'backend\.launch\("[^"]+",\|\|unsafe\{$', prefix
        ) or args[1:3] != ["grid", "dim"]:
            raise ValueError(f"{name}: fold grid")
    elif work == "count":
        if (
            "let(grid,dim,width)=super::runtime::gate_grid(client,count,address)" not in prefix
            or args[1:4] != ["grid", "dim", "width"]
        ):
            raise ValueError(f"{name}: probability grid")
    else:
        grids = re.findall(r"let\((count,\w+,\w+)\)=((?:self\.)?grid\(.*?\))\?;", prefix)
        if not grids or grids[-1] != (",".join(args[1:4]), work):
            raise ValueError(f"{name}: grid argument")
    if name == "initialize":
        expected = (
            "leti=ABSOLUTE_POS;ifi<len{initialize_amplitude::<F>(re,im,i,stride);}"
            "ifi<entries{records[i]=0u32;}}"
        )
        if body != expected or args[-2:] != ["len", "entries"]:
            raise ValueError("shot initialization")
        return
    if name in {"leaves", "level", "gpu_marginal_kernel"}:
        pos = "outcome" if name == "gpu_marginal_kernel" else "i"
        if not body.startswith(f"let{pos}=ABSOLUTE_POS;if{pos}<{guard}{{"):
            raise ValueError(f"{name}: live lane")
        return
    bound = "len*len" if work == "grid(client,self.cells)" and guard == "len" else guard
    body = body.replace("letmatrix_len=len*len;ifindex>=matrix_len{", "ifindex>=len*len{")
    match = re.match(
        r"(?:let(\w+)=ABSOLUTE_POS;)?if(\w+)>=(\w+(?:\*\w+)?)\{terminate!\(\);\}", body
    )
    if not match or (match[1] or "ABSOLUTE_POS") != match[2] or match[3] != bound:
        raise ValueError(f"{name}: padded lane")


def check_grid(kind: str, host: str) -> None:
    """Check the entire binding, including address selection and any local rebinding."""
    failure = ".map_err(CoreError::BackendExecutionFailed)"
    if kind in {"gates", "density"}:
        wide = "||work>(1<<30)" if kind == "gates" else ""
        expected = (
            "fngrid(client:&Client,work:usize)->Result<(CubeCount,CubeDim,AddressType),CoreError>{"
            f"letaddress=ifhost::is_cpu(client){wide}{{AddressType::U64}}else{{AddressType::U32}};"
            f"gate_grid(client,work,address){failure}}}"
        )
        valid = squash(extract(host, "grid")) == expected
    elif kind == "state":
        expected = (
            "fngrid(&self)->Result<(CubeCount,CubeDim,AddressType),CoreError>{"
            f"gate_grid(self.client,self.tree.len,AddressType::U32){failure}}}"
        )
        valid = squash(extract(host, "grid")) == expected
    elif kind == "probability":
        body = squash(extract(host, "probabilities"))
        valid = (
            body.count("letcount=") == 1
            and "letcount=matchsubset{Some(qs)=>super::cpu::marginal_output_len(qs.len())?,"
            "None=>len,};"
            in body
            and "letaddress=iflen>u32::MAXasusize{AddressType::U64}else{AddressType::U32};"
            "let(grid,dim,width)=super::runtime::gate_grid(client,count,address)"
            in body
        )
    else:
        body = squash(host)
        expected = {
            "shots": f"letgrid=|size|{{gate_grid(client,size,AddressType::U32){failure}}};",
            "tree": f"letgrid=|n|gate_grid(client,n,AddressType::U32){failure};",
        }[kind]
        valid = body.count("letgrid=") == 1 and expected in body
    if not valid:
        raise ValueError(f"{kind}: grid forwarding")


def check_forwarding(kind: str, host: str, old: str, new: str) -> None:
    """Reject a shorter work extent even when the final gate_grid call is unchanged."""
    check_grid(kind, host)
    if host.count(old) != 1:
        raise ValueError(f"{kind}: ambiguous grid mutation")
    try:
        check_grid(kind, host.replace(old, new))
    except ValueError as error:
        if str(error) != f"{kind}: grid forwarding":
            raise
        print(f"Rejected {kind} grid truncation")
    else:
        raise ValueError(f"{kind}: accepted grid truncation")


def routes() -> None:
    """Audit the active shared GPU grids separately from the fixed offline recipe."""

    def read(name: str) -> str:
        return (CORE / f"{name}.rs").read_text()

    gates = read("simulator/cpu/kernels")
    density = read("simulator/density/cube")
    shots = read("simulator/gpu/shots")
    trajectory = read("simulator/trajectory/gpu")
    reduction = read("simulator/device_reduction")
    folded = read("simulator/runtime/folded")
    for kind, host in (("gates", gates), ("density", density)):
        call = "gate_grid(client, work, address)"
        check_forwarding(kind, host, call, "let work = work.div_ceil(2); " + call)
    check_forwarding("shots", shots, "|size| {", "|size| { let size = size.div_ceil(2);")
    check_forwarding(
        "tree", trajectory, "|n| gate_grid(client, n,", "|n| gate_grid(client, n.div_ceil(2),"
    )
    check_forwarding(
        "state",
        trajectory,
        "gate_grid(self.client, self.tree.len,",
        "gate_grid(self.client, self.tree.len.div_ceil(2),",
    )
    check_forwarding(
        "probability",
        reduction,
        "let (grid, dim, width)",
        "let count = count.div_ceil(2); let (grid, dim, width)",
    )
    for host, term, n in (
        (gates, "letpair_count=len/2;", 1),
        (read("simulator/density"), "letmatrix_elements=len.checked_mul(len).ok_or(", 1),
        (density, "letcells=estimate.matrix_elements;", 1),
        (density, "host::read_into(client,output,&mutvalue)?;", 1),
        (trajectory, "host::read_into(client,self.outcome.clone(),&mutoutput)?;", 1),
        (read("simulator/runtime/host"), "sync(client,&[&handle])?;catch_stage(", 1),
        (trajectory, "letlen=self.tree.len;", 3),
        (reduction, "Gpu::Vulkan=>true,", 2),
        (folded, "letcount=m*width;", 1),
        (folded, "CubeCount::Static(widthasu32,1,1),CubeDim::new_1d(1),", 1),
        (
            read("simulator/gpu"),
            "cubecl::future::block_on(self.client.sync()).map_err(|e|e.to_string())",
            1,
        ),
    ):
        if squash(host).count(term) != n:
            raise ValueError(f"changed launch input: {term}")
    failure = ".map_err(|e|CoreError::BackendExecutionFailed(e.to_string()))?;"
    for host, sync, handle, byte_count in (
        (shots, "sync()", "records", "entries*size_of::<u32>()"),
        (reduction, "sync_buffers([&output])", "output", "count*size_of::<F>()"),
    ):
        source = squash(host)
        wait = f"cubecl::future::block_on(client.{sync}){failure}"
        copy = f"letbytes=client.read_one({handle}){failure}"
        length = f"ifbytes.len()!={byte_count}{{returnErr("
        if not source.index(wait) < source.index(copy) < source.index(length):
            raise ValueError("readback before synchronization")
    for kind in (
        "single_qubit",
        "two_qubit",
        "diagonal_run",
        "unitary",
        "cnot",
        "cz",
        "swap",
        "toffoli",
        "multi_controlled",
        "pauli_rotation",
    ):
        file = "controlled" if kind in {"cnot", "cz", "toffoli"} else kind.removesuffix("_run")
        arg = "pair_count" if kind == "single_qubit" else "len"
        check_launch(
            gates, read(f"kernels/{file}"), f"apply_{kind}_kernel", f"grid(client,{arg})", arg, arg
        )
    for kind in (
        "initialize_density",
        "pure_state_density",
        "conjugate_density_imaginary",
        "kraus_density",
        "density_diagonal",
        "density_pauli_contributions",
    ):
        cells = kind not in {"density_diagonal", "density_pauli_contributions"}
        arg = (
            "self.cells"
            if kind == "conjugate_density_imaginary"
            else "self.len"
            if cells
            else "len"
        )
        check_launch(
            density,
            read("kernels/density"),
            kind + "_kernel",
            "grid(client,self.cells)" if cells else "grid(client,len)",
            "matrix_len" if arg == "self.cells" else "len",
            arg,
        )
    check_launch(shots, shots, "measure", "grid(n)", "rows", "n")
    check_launch(shots, shots, "initialize", "grid(len.max(entries))", "len", "len")
    for kind in (
        "restore_trajectory_state",
        "apply_kraus_statevector",
        "normalize_trajectory_state",
    ):
        check_launch(
            trajectory, read("kernels/trajectory"), kind + "_kernel", "self.grid()", "len", "len"
        )
    check_launch(trajectory, trajectory, "leaves", "grid(len)", "len", "len")
    check_launch(trajectory, trajectory, "level", "grid(width)", "width", "width")
    probability = read("kernels/probability")
    check_launch(reduction, probability, "probabilities_kernel", "count", "len", "len")
    check_launch(reduction, probability, "gpu_marginal_kernel", "count", "outcomes", "count")
    for kind, arg in (("first", "self.pitch"), ("next", "count"), ("inner_product", "pitch")):
        check_launch(
            folded,
            read("kernels/pauli_expectation/folded"),
            kind,
            "fold:" + arg,
            arg.removeprefix("self."),
            arg,
        )


def mutations() -> None:
    """Ensure a short launch, missing tail guard or truncated extent cannot pass."""
    shaders = (CORE / "kernels/single_qubit.rs").read_text()
    source = (CORE / "simulator/cpu/kernels.rs").read_text()
    for old, new, reason in (
        ("grid(client, pair_count)?", "grid(client, pair_count - 1)?", "grid argument"),
        ("ABSOLUTE_POS >= pair_count", "ABSOLUTE_POS > pair_count", "padded lane"),
        ("pair_count,\n            r[0]", "len,\n            r[0]", "guard argument"),
    ):
        if source.count(old) + shaders.count(old) != 1:
            raise ValueError(f"ambiguous mutation: {old}")
        try:
            check_launch(
                source.replace(old, new),
                shaders.replace(old, new),
                "apply_single_qubit_kernel",
                "grid(client,pair_count)",
                "pair_count",
                "pair_count",
            )
        except ValueError as error:
            if str(error) != f"apply_single_qubit_kernel: {reason}":
                raise
            print(f"Rejected {reason}")
        else:
            raise ValueError(f"accepted {reason}")

    folded = (CORE / "simulator/runtime/folded.rs").read_text()
    kernel = (CORE / "kernels/pauli_expectation/folded.rs").read_text()
    cap = "dim.y = dim.y.min(2);"
    grid = "let grid = calculate_cube_count_elemwise(client, self.pitch, dim);"
    launch = (
        "first::launch_unchecked::<F>(\n                client,\n"
        "                grid,\n                dim,"
    )
    for old, new in (
        ("dim.y.min(2)", "dim.y.min(0)"),
        (grid, grid.replace("self.pitch", "self.pitch - 1")),
        (f"{cap}\n        {grid}", f"{grid}\n        {cap}"),
        (grid, grid.replace(", dim)", ", CubeDim::new(client, self.pitch))")),
        (launch, launch.replace("dim,", "CubeDim::new(client, self.pitch),")),
    ):
        if folded.count(old) != 1:
            raise ValueError(f"ambiguous first mutation: {old}")
        try:
            check_launch(
                folded.replace(old, new), kernel, "first", "fold:self.pitch", "pitch", "self.pitch"
            )
        except ValueError as error:
            if str(error) != "first: fold grid":
                raise
            print(f"Rejected first: {new}")
        else:
            raise ValueError(f"accepted first: {new}")


if __name__ == "__main__":
    routes()
    mutations()
    _, families, _ = geometry["_host"]()
    raw = geometry["_model"](families)
    proof = (RAW / "Geometry.lean").read_text().removeprefix("import NativeRawGrid")
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin"],
        text=True,
        input=raw + proof + (HERE / "Dynamic.lean").read_text(),
        capture_output=True,
    )
    print(result.stdout, end="")
    if (
        result.returncode
        or "sorryAx" in result.stdout
        or any(
            f"'VulkanGrid.{name}'" not in result.stdout
            for name in ("dynamic_launch", "spread_cover", "folded_owners", "capped_first_owners")
        )
    ):
        raise ValueError(result.stderr or "failed dynamic dispatch proof")
