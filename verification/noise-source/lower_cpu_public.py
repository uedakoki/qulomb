"""Project the admitted CPU reset operands and reuse the checked source actors."""

import ast
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

import check_noise_admission as admission
import check_quri_trajectory_bridge as bridge
from check_gpu_shot_restore import STATE, _producer
from lower_cpu_trajectory import check_callback_roles, lower
from lower_density_factory import _call, _fn, _kwargs
from lower_gpu_density import extract, squash
from lower_seeded_trace import cpu_rng_source

ROOT = bridge.ROOT
HERE = bridge.HERE
CORE = ROOT / "crates/qulomb-core/src"


def setup_order(trajectory: str) -> list[str]:
    """Group leaf checks only within one call, preserving caller order."""

    def order(body: str, sites: dict[str, str]) -> list[str]:
        if any(body.count(site) != 1 for site in sites.values()):
            raise ValueError("unrecognized setup stage")
        return sorted(sites, key=lambda key: body.index(sites[key]))

    facade = _fn((ROOT / admission.BRIDGE).read_text(), "_run_trajectory")
    native = extract((ROOT / bridge.PY_NATIVE).read_text(), "run_trajectory")
    return (
        order(
            ast.unparse(facade),
            {
                "circuit": "native_circuit =",
                "shots": "normalized_shots =",
                "seed": "normalized_seed =",
                "state": "initial_state_spec =",
                "applications": "native_applications =",
                "abi": "self._native.run_trajectory(",
            },
        )
        + order(
            native,
            {
                "owner": "request_bridge::prepare_initial_state(",
                "channels": "trajectory_bridge::prepare_channels(",
                "reserve": "trajectory_bridge::try_reserve(",
                "pair": "channels.get(",
            },
        )
        + order(
            extract(trajectory, "run_cpu"),
            {
                "width": "usize::try_from(request.shots)",
                "validate": "validate_request(&request, PlanBackendKind::CpuDirect)?",
                "stateBytes": "let state_bytes =",
                "probabilityBytes": "let probability_bytes =",
                "resultBytes": "let result_bytes =",
                "peak": '"trajectory peak bytes"',
                "readback": "let mut state =",
                "weights": "let mut branch_probabilities =",
            },
        )
        + order(
            extract((CORE / "simulator/trajectory/cpu.rs").read_text(), "run"),
            {
                "snapshot": "let initial = Planes {",
                "live": "state: Planes::empty(client, bytes)?",
                "scratch": "scratch: Planes::empty(client, bytes)?",
                "operators": "let mut prepared = try_reserve_vec(",
                "rng": "let mut rng = initialize_rng(request.seed)?",
            },
        )
    )


def reset_source(trajectory: str) -> str:
    """Follow both borrowed planes to their mutable destinations."""
    definitions = ["import Std", "namespace CpuOwner", _producer(STATE.read_text())]
    conversion = (ROOT / "python/qulomb_quri/convert.py").read_text()
    direct = _fn(conversion, "_convert_direct_gate")
    permutation, omitted = direct.body[:2]
    if (
        not isinstance(permutation, ast.If)
        or ast.unparse(permutation.test) != "name == 'Permutation'"
        or not isinstance(omitted, ast.If)
        or ast.unparse(omitted.test) != "spec.builder_method == 'identity'"
        or ast.unparse(omitted.body[-1]) != "return builder"
        or "for circuit_gate_index, gate in enumerate(gates):"
        not in ast.unparse(_fn(conversion, "_convert_circuit"))
    ):
        raise ValueError("unrecognized conversion loop or identity omission")
    catalog = (ROOT / "python/qulomb_quri/_generated_gate_compatibility.py").read_text()
    (identity,) = re.findall(
        r'"(\w+)": QuriGateSpec\(\s*"\w+", CompatibilityClass.DIRECT_CONCRETE, "identity",',
        catalog,
    )
    definitions.append(f'def omitted := "{identity}"')
    definitions.append(f"def setup : List String := {json.dumps(setup_order(trajectory))}")
    init = squash(extract(trajectory, "initialize_state"))
    for bits in (32, 64):
        (pair,) = re.findall(
            rf"StateVectorPartsMut::F{bits}\{{re,im\}}=>\{{re.fill\(0.0\);im.fill\(0.0\);"
            r"matchinitial\{InitialState::Zero=>re\[0\]=1.0,"
            r"InitialState::Basis\(index\)=>re\[index\]=1.0,"
            rf"InitialState::F{bits}StateVector\{{re:source_re,im:source_im,\}}=>\{{"
            r"re.copy_from_slice\(source_(re|im)\);im.copy_from_slice\(source_(re|im)\);",
            init,
        )
        definitions.append(
            f"def reset{bits} {{V : Type}} (xs : List (Prod V V)) :=\n"
            f"  match borrowInitial (B := V) (A := V) (.f{bits} "
            "(xs.map Prod.fst) (xs.map Prod.snd)) with\n"
            f"  | .f{bits} re im => List.zip {pair[0]} {pair[1]}\n"
            "  | _ => []"
        )
    return "\n".join([*definitions, "end CpuOwner", ""])


def factory_operands() -> None:
    """Bind both closures to their own circuit, precision and retained generator."""
    text = (ROOT / bridge.SAMPLER).read_text()
    for suffix, circuit in (("", "circuit"), ("_state", "cast(CircuitLike, state.circuit)")):
        factory = _fn(text, f"create_stochastic_vector{suffix}_sampler")
        launch = _call(factory, "_stochastic_trajectory_counts")
        kwargs = {"device": "device", "precision": "precision", "rng": "rng"}
        if suffix:
            kwargs["initial_state"] = "initial_state"
        if (
            [ast.unparse(a) for a in launch.args]
            != ["noise_model", circuit, "native_circuit", "normalized_shots"]
            or _kwargs(launch) != kwargs
            or ast.unparse(_call(factory, "np.random.default_rng")) != "np.random.default_rng(seed)"
        ):
            raise ValueError("unrecognized stochastic factory operands")
    if "Device::Cpu=>run_cpu(request)," not in squash(
        extract((ROOT / bridge.CORE_BRIDGE).read_text(), "run_trajectory")
    ):
        raise ValueError("missing CPU request dispatch")


def project(out: Path) -> None:
    """Emit shared inputs once and project each actual materialization expression."""
    factory_operands()
    trajectory = (CORE / "simulator/trajectory.rs").read_text()
    check_callback_roles(trajectory, (CORE / "statevector.rs").read_text())
    (out / "CpuOwner.lean").write_text(reset_source(trajectory))
    (out / "NativeCpuTrajectory.lean").write_text(lower(trajectory))
    _, rng = cpu_rng_source("source")
    sampling = (CORE / "simulator/cpu/sampling.rs").read_text()
    if "{ifletSome(seed)=seed{returnOk(seed);}" not in squash(extract(sampling, "initialize_rng")):
        raise ValueError("changed explicit seed")
    (out / "NativeCpuSeed.lean").write_text(
        "import Std\nnamespace NativeCpuSeed\ndef explicit (s : BitVec 64) := s\n"
        + rng
        + "end NativeCpuSeed\n"
    )
    source = (ROOT / bridge.ADAPTER).read_bytes()
    (out / "NoiseAdmission.lean").write_text(
        admission._projection(ROOT, source.decode()) + (HERE / "NoiseAdmission.lean").read_text()
    )
    for case, data in (
        ("stock", source),
        ("mutant", source.replace(bridge.CURRENT, bridge.FIRST, 1)),
        ("restored", (ROOT / bridge.ADAPTER).read_bytes()),
    ):
        folder = out / case
        folder.mkdir()
        (folder / "_density_noise.py").write_bytes(data)
        projection = bridge._projection(data)
        (folder / "QuriTrajectoryBridge.lean").write_text(
            projection + (HERE / "QuriTrajectoryBridge.lean").read_text()
        )
        print(case, sha256(data).hexdigest(), sha256(projection.encode()).hexdigest())


if __name__ == "__main__":
    project(Path(sys.argv[1]))
