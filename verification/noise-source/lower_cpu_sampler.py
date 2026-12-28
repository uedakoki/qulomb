"""Project the current-buffer selection and CPU real diagonal into Lean."""

import ast
import re
import sys
from fractions import Fraction
from pathlib import Path

from check_cpu_trace_source import projection
from lower_density_factory import _call, _fn, _kwargs
from lower_density_observable import _digest, _function_digest
from lower_gpu_density import extract, squash
from negative_gpu_density import replace_once

SWAP = "                std::mem::swap(&mut state, destination);\n"


def _host(root: Path) -> str:
    # Source custody for the inputs shared by all four sampler routes.
    protocols = root.parent / "qulomb/_protocols.py"
    enum = _function_digest(str(protocols), "Precision", protocols.read_text())
    admission = Path("verification/device-admission/admission_source.sha256")
    if f"{enum}  {protocols}:Precision" not in admission.read_text().splitlines():
        raise ValueError("sampler Precision source changed")
    errors = root / "errors.py"
    bridge = Path("verification/noise-source/quri_trajectory_bridge_source.sha256")
    if f"{_digest(errors.read_bytes())}  {errors}" not in bridge.read_text().splitlines():
        raise ValueError("sampler shot validation source changed")

    adapter = _fn((root / "density.py").read_text(), "_validated_probabilities")
    call = _call(adapter, "_sampling_backend.validated_probability_vector")
    if _kwargs(call) != {"circuit": "circuit", "precision": "precision"}:
        raise ValueError("density validation must use requested precision")
    validate = _fn((root / "_sampling_backend.py").read_text(), "validated_probability_vector")
    total, precision, _guard, copy, divide, result = validate.body[-6:]
    if (
        ast.unparse(total) != "total = float(np.sum(probabilities, dtype=np.float64))"
        or not isinstance(precision, ast.If)
        or ast.unparse(precision.test) != "precision is None"
        or ast.unparse(_call(validate, "np.isclose"))
        != "np.isclose(total, 1.0, rtol=tolerance, atol=tolerance)"
        or ast.unparse(copy) != "normalized = probabilities.astype(np.float64, copy=True)"
        or ast.unparse(divide) != "normalized /= total"
        or ast.unparse(result) != "return normalized"
    ):
        raise ValueError("host denominator")
    (assign,) = precision.orelse
    if not isinstance(assign, ast.Assign) or not isinstance(assign.value, ast.IfExp):
        raise ValueError("precision tolerance")
    choice = assign.value
    if ast.unparse(choice.test) != "Precision(precision) is Precision.F32":
        raise ValueError("requested precision dispatch")
    f32, f64 = (Fraction(ast.unparse(x)) for x in (choice.body, choice.orelse))
    return f"def tolerance : Precision → Rat\n  | .f32 => {f32}\n  | .f64 => {f64}"


def project(source: str, host: str) -> str:
    """Read both precision routes and preserve stale-buffer mutants per width."""
    base = Path("crates/qulomb-core/src")
    parent = squash(extract((base / "simulator/density.rs").read_text(), "run_cpu"))
    if (
        "validate_density_request(&request)?;validate_cpu_density_support(&request)?;"
        "letlen=state_len(request.circuit.n_qubits())?;letestimate=estimate_resources(&request,len)?;"
        not in parent
        or not parent.endswith("cube::execute(&request,len,estimate)}")
    ):
        raise ValueError("CPU validation order")
    dispatch = squash(extract(source, "execute"))
    run = squash(extract(source, "run"))
    if (
        "state.initialize::<F>(client,request.options.initial_state)?;" not in run
        or "try_schedule(request.circuit.gates(),request.channel_applications,|a|a.after_gate(),"
        not in run
        or not run.endswith("drop(spare);state.result::<F>(client,request)}")
    ):
        raise ValueError("CPU schedule")
    call = "state.apply_channel(client,application.channel(),destination,cast)?;"
    (between,) = re.findall(re.escape(call) + r"(.*?)Ok\(\(\)\)\}Scheduled::Gate", run)
    lines = ["import DensityFactory", "namespace ActualSampler", "open DensityFactory", host]
    selections = []
    result = squash(extract(source, "result"))
    for width in (32, 64):
        p = f"f{width}"
        cast = "|x|xasf32" if width == 32 else "|x|x"
        if (
            f"Precision::F{width}=>run::<{p}>(client,request,len,estimate,launch_{p}_with_offset,{cast},)"
            not in dispatch
        ):
            raise ValueError(f"CPU route {p}")
        choices = {squash(SWAP): "_destination"}
        for size in (4, 8):
            choices[squash(_stale(size))] = "_current" if width == 8 * size else "_destination"
        selections.append(f"  | .{p} => {choices[between]}")
        eps = "f64::from(f32::EPSILON)" if width == 32 else "f64::EPSILON"
        if f"Precision::F{width}=>{width}.0*{eps}," not in result:
            raise ValueError("CPU tolerance")
    lines += ["def commit {M : Type} (p : Precision) (_current _destination : M) := match p with"]
    lines += selections
    cells = (base / "kernels/density.rs").read_text()
    diagonal = extract(cells, "density_diagonal_kernel")
    (address,) = re.findall(r"diagonal\[index\] = rho_re\[(index \* len \+ index)\];", diagonal)
    lines.append(f"def offset (len basis : Nat) := {address.replace('index', 'basis')}")
    if (
        "BufferArg::from_raw_parts(self.re.clone(),self.cells),BufferArg::from_raw_parts(row.clone(),len),len,);"
        not in result
        or "host::read_into(client,row.clone(),&mutvalues)?;"
        'lettrace=finite_runtime_value(sum(&values),"densitytrace")?;'
        "ifletSome(output)=&mutprobabilities{"
        not in result
        or "for&entryin&values{letvalue:f64=entry.into();if!value.is_finite()||value<-tolerance"
        not in result
        or "output.push(value.max(0.0));" not in result
    ):
        raise ValueError("CPU trace and diagonal clamp")
    return "\n".join([*lines, "end ActualSampler", ""])


def _stale(size: int) -> str:
    return f"if size_of::<F>() != {size} {{ {SWAP.strip()} }}\n"


def channel_source(source: str, root: Path) -> str:
    """Read the bit deposit order separately from the estimator's slot model."""
    run = squash(extract(source, "apply_channel"))
    (order,) = re.findall(
        r"for&targetinchannel.targets\(\)(\.iter\(\)\.rev\(\))?\{indices.push\(u32::try_from\(target\)",
        run,
    )
    if (
        "host::upload(client,&indices)?" not in run
        or "BufferArg::from_raw_parts(targets.clone(),arity)," not in run
    ):
        raise ValueError("changed CPU target upload")
    targets = "qs.reverse" if order else "qs"
    return (
        projection(root)
        + f"""
namespace DensityCpuSource
def targets (qs : List Nat) := {targets}
end DensityCpuSource
"""
    )


def save(target: Path, source: str, host: str) -> None:
    """Preserve the exact source paired with each projection."""
    target.mkdir()
    (target / "density.rs").write_text(source)
    (target / "ActualSampler.lean").write_text(project(source, host))


if __name__ == "__main__":
    rust, out = map(Path, sys.argv[1:3])
    host = _host(Path("python/qulomb_quri"))
    original = rust.read_text()
    save(out / "stock", original, host)
    for width in (32, 64):
        save(out / f"stale{width}", replace_once(original, SWAP, _stale(width // 8)), host)
    save(out / "restored", rust.read_text(), host)
    if "--channel" in sys.argv:
        reversed_source = replace_once(
            original,
            "for &target in channel.targets() {",
            "for &target in channel.targets().iter().rev() {",
        )
        (out / "wrong-target").mkdir()
        for folder, source in ((out, original), (out / "wrong-target", reversed_source)):
            (folder / "DensityCpuSource.lean").write_text(channel_source(source, Path.cwd()))
