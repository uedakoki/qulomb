"""Project admitted reset operands, checked row writes and native seed allocation."""

import ast
import re
from pathlib import Path

from check_gpu_shot_restore import CELL, ROOT, SAMPLER, project
from check_metal_trajectory_occurrences import _ordered
from lower_cpu_trajectory import check_callback_roles
from lower_cpu_trajectory import lower as cpu_trajectory
from lower_gpu_density import extract, squash
from lower_trajectory_commit import ROOT as SIM


def _seed(sim: Path) -> str:
    sampling = (sim / "cpu/sampling.rs").read_text()
    body = squash(extract(sampling, "initialize_rng")).split("{", 1)[1]
    match = re.fullmatch(
        r"ifletSome\(seed\)=seed\{returnOk\((seed|0)\);\}"
        r"letelapsed=SystemTime::now\(\).duration_since\(UNIX_EPOCH\).map_err\(\|_\|\{"
        r'CoreError::BackendExecutionFailed\("systemclockisbeforetheUNIXepoch".to_owned\(\)\)\}\)\?;'
        r"letnanos=elapsed.as_nanos\(\);letfolded_time=nanosasu64\^\(nanos>>u64::BITS\)asu64;"
        r"letnonce=RNG_NONCE.fetch_add\((0x[0-9a-f_]+),Ordering::Relaxed\);"
        r"Ok\(folded_time\^nonce.rotate_left\((\d+)\)\^u64::from\(std::process::id\(\)\)\)\}",
        body,
    )
    if not match or "static RNG_NONCE: AtomicU64 = AtomicU64::new(0);" not in sampling:
        raise ValueError("changed clock/nonce path")
    supplied, delta, rotation = match.groups()
    return f"""def nonceIncrement : Nat := {int(delta, 16)}
def allocateSeed {{E : Type}} (clock : Except E (BitVec 128)) (pid : BitVec 32)
    (nonce : BitVec 64) : Option (BitVec 64) → Except E (BitVec 64) \u00d7 BitVec 64
  | some seed => (.ok {supplied}, nonce)
  | none => match clock with
    | .error e => (.error e, nonce)
    | .ok ns => (.ok ((ns.setWidth 64 ^^^ (ns >>> 64).setWidth 64) ^^^
        nonce.rotateLeft {rotation} ^^^ pid.setWidth 64), nonce + BitVec.ofNat 64 nonceIncrement)"""


def _factory() -> None:
    tree = ast.parse((ROOT / SAMPLER).read_text())
    for name in ("create_stochastic_vector_sampler", "create_stochastic_vector_state_sampler"):
        (factory,) = (f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name)
        defaults = dict(
            zip((arg.arg for arg in factory.args.kwonlyargs), factory.args.kw_defaults, strict=True)
        )
        if ast.unparse(defaults["seed"]) != "None":
            raise ValueError("omitted seed must request NumPy entropy")
        _, init, inner, returned = factory.body
        if not isinstance(inner, ast.FunctionDef) or not isinstance(returned, ast.Return):
            raise ValueError(name)
        if ast.unparse(init) != "rng = np.random.default_rng(seed)" or ast.unparse(returned) != (
            f"return {inner.name}"
        ):
            raise ValueError("generator must belong to the closure")
        uses = [x for x in ast.walk(inner) if isinstance(x, ast.Name) and x.id == "rng"]
        if len(uses) != 1 or "rng=rng" not in ast.unparse(inner.body[-1]):
            raise ValueError("expected retained generator on positive calls")


def _rows(body: str, cpu: bool) -> tuple[str, str]:
    # Normalize the two local names for the position returned by binary_search_by_key.
    body = body.replace("position", "index")
    (delta,) = re.findall(r"counts\[index\]\.1=counts\[index\]\.1.checked_add\((\d+)\)", body)
    (first,) = re.findall(r"counts.insert\(index,\(outcome,(\d+)\)\)", body)
    if (
        "matchcounts.binary_search_by_key(&outcome,|(index,_)|*index){Ok(index)=>{counts["
        not in body
        or ")?;}Err(index)=>" not in body
        or body.count("counts.insert(") != 1
        or body.count("counts.") != (4 if cpu else 2)
        or body.count("checked_add(") != (2 if cpu else 1)
        or body.count("counts[") != 2
        or ("counts.try_reserve_exact(1).map_err(" in body) != cpu
        or (cpu and not body.endswith("?;counts.insert(index,(outcome," + first + "));}}Ok(())}"))
    ):
        raise ValueError("changed checked histogram update")
    return delta, first


def lower(sim: Path = SIM) -> str:
    """Read all three hosts, including CPU precision arms and both GPU uploads."""
    _factory()
    lines = ["import NativeCommit", "namespace NativeController", "open NativeCommit", _seed(sim)]
    rows = []
    pairs = []
    for backend, path, entry in (
        ("cpu", "trajectory.rs", "run_cpu"),
        ("metal", "metal/trajectory.rs", "run_trajectory"),
        ("cuda", "runtime/cuda/trajectory.rs", "run_cuda_trajectory"),
    ):
        source = (sim / path).read_text()
        caller = squash(extract(source, entry))
        if backend == "cpu":
            cpu_source = (sim / "trajectory/cpu.rs").read_text()
            caller += squash(extract(cpu_source, "run"))
        before, loop = caller.split("for_in0..shots{")
        if (
            before.count("letmutrng=initialize_rng(request.seed)?;") != 1
            or "initialize_rng(" in loop
            or "rng=" in loop
            or before.count("initialize_rng(") != 1
            or before.index("ifrequest.shots==0{") > before.index("initialize_rng(")
            or loop.count("increment_count(&mutcounts,") != 1
        ):
            raise ValueError(f"changed {backend} seed or count owner")
        cpu = backend == "cpu"
        counter = squash(extract(source, "increment_count"))
        if not cpu:
            if counter.count("increment_gpu_count(counts,outcome,||") != 1:
                raise ValueError("changed GPU histogram forwarding")
            counter = squash(extract((sim / "trajectory.rs").read_text(), "increment_gpu_count"))
        delta, first = _rows(counter, cpu)
        arm = ".cpu32 | .cpu64" if cpu else "." + backend
        rows.append(f"  | {arm} => ({delta}, {first}, {str(cpu).lower()})")
        if not cpu:
            channel = squash(extract(source, "apply_channel"))
            metal = backend == "metal"
            _ordered(
                loop,
                "letmutapplication_index=0usize;forboundaryin0..=request.circuit.gates().len(){"
                "whileletSome(application)=request.applications.get(application_index){"
                "ifapplication.after_gate()!=boundary{break;}",
                "letchannel=channels.get(application_index).ok_or_else(",
                "apply_channel(&client,&mutstate_re,&mutstate_im,"
                if metal
                else "apply_channel(&context,&mutstate,",
                "&mutrng,)?;application_index+=1;}"
                "ifletSome(gate)=request.circuit.gates().get(boundary){",
                "launch_gate(&client,&mutstate_re,&mutstate_im,"
                if metal
                else "kernels::execute_prepared_gate(&context,&mutstate,",
                "&mutunitary_scratch,)?;}}letthreshold=next_random(&mutrng)asf32;",
                "increment_count(&mutcounts,selected)?;}Ok(StochasticResult::from_counts(counts))}",
            )
            preview, commit = channel.split(
                "letthreshold=next_random(rng)*total;"
                if metal
                else "letselected=select_branch(probabilities,rng)?;"
            )
            _ordered(preview, "launch_kraus(", "device_norm(")
            _ordered(
                commit,
                "operators.get(selected).ok_or_else(",
                "launch_kraus(",
                "launch_normalize" if metal else "launch_normalize_trajectory_state",
            )
            if loop.count("&mutrng") != 2 or channel.count("rng") != 2:
                raise ValueError("unexpected GPU draw")
            label = "Metal" if metal else "CUDA"
            if not squash(extract(source, "initial_state_parts")).endswith(
                f'{{gpu_initial_state_parts(initial,len,"{label}")}}'
            ):
                raise ValueError("changed GPU initial-state forwarding")
            upload = squash(extract((sim / "trajectory.rs").read_text(), "gpu_initial_state_parts"))
            zero = (
                "real.resize(len,0.0);imaginary.resize(len,0.0);"
                "matchinitial{InitialState::Zero=>real[0]=1.0,"
            )
            if zero not in upload:
                raise ValueError("changed uploaded zero basis")
            continue
        cpu_trajectory(source, sim / "trajectory/cpu.rs")
        check_callback_roles(source, (SIM.parent / "statevector.rs").read_text())
        restore = squash(extract(source, "initialize_state"))
        for bits in (32, 64):
            (pair,) = re.findall(
                rf"StateVectorPartsMut::F{bits}{{re,im}}=>{{re.fill\(0.0\);im.fill\(0.0\);"
                r"matchinitial\{InitialState::Zero=>re\[0\]=1.0,"
                r"InitialState::Basis\(index\)=>re\[index\]=1.0,"
                rf"InitialState::F{bits}StateVector{{re:source_re,im:source_im,}}=>{{"
                r"re.copy_from_slice\(source_(re|im)\);im.copy_from_slice\(source_(re|im)\);\}",
                restore,
            )
            a, b = (1 if field == "re" else 2 for field in pair)
            pairs.append(f"  | .cpu{bits} => (x.{a}, x.{b})")
    return "\n".join(
        [
            *lines,
            "def writes : Backend → Nat \u00d7 Nat \u00d7 Bool",
            *rows,
            "def cpuLane {A : Type} (b : Backend) (x : A \u00d7 A) := match b with",
            *pairs,
            "  | _ => x",
            "end NativeController",
        ]
    )


if __name__ == "__main__":
    Path("NativeShotRestore.lean").write_text(project((ROOT / CELL).read_text()))
    Path("NativeController.lean").write_text(lower())
