"""Bind a native shot schedule to audited Rust control flow and real fence outputs.

The pins are a fail-closed custody check, not a Rust interpreter. The
fence arguments and device status writes are lowered; touching other
covered glue calls for reviewing the enqueue/row/status interpretation.
"""

import ast
import hashlib
import re
import sys
import tomllib
from pathlib import Path

CORE = Path("crates/qulomb-core/src")
METAL = CORE / "simulator/metal"
CUDA = CORE / "simulator/runtime/cuda"
SHOTS = CORE / "simulator/runtime/shots.rs"
CPU = CORE / "simulator/cpu"
BRIDGE = Path("crates/qulomb-python/src")
# Project launch/read glue; device/driver ordering is a separately stated premise.
PINS = {
    CORE / "simulator/dispatch.rs": {
        "run_cuda_shots": "510f2892fa3806e669a0428f3a60756afb5aa0f9dae15d9a4a1495d37d053df2",
        "run_vulkan_shots": "552c9a02114bf13e59403651cbbd5892d7caf0a9d7cef91b138e6aabbbf7c02c",
    },
    CORE / "simulator/gpu/shots.rs": {
        "shots": "6d61e6a6fac870545d1d96d1d33d21369e2920118bd411e55c304cd586b84a26",
        "initialize": "78da624e77809ffe83d775126631e44e5a9475fda7edf92974183d638f08ddba",
        "measure": "f621f5b509f59ea1b0b331ac99f62231f2020aa66e764c8ab8a2a026ca0f09a4",
        "execute": "5bc3e80b96540f9eb831e50289f73809c448dc5fae25a811fe665191d7b6eab3",
    },
    CORE / "simulator/runtime.rs": {
        "run_cuda_shots": "4b6d2f685e7e45611881e0989dffbc6ba04a7cb81c263d79e30380faee8765e1",
    },
    BRIDGE / "simulator/core.rs": {
        "run_shots": "e6c08755f36be00143e8bc485b723ec0c8c287b60a103926ec722ba31e4c9b32",
    },
    BRIDGE / "simulator.rs": {
        "run_shots": "908691ff988160cd1e845fdbd8836a29c96d4ae383944b0449b9fb1e34e7f384",
    },
    BRIDGE / "error.rs": {
        "to_py_err": "de297fc1f38991529c2ff348f74db4320c3a6fdc954ed3e93e0b9bbe37d99f89",
    },
    CPU / "measurement.rs": {
        "new": "96f97f8e1a07072dc38635cb739e0e41793ed3d6b416ff64fd97d9ff40df3df0",
        "initialize": "b003839792b881f4437975b77a7610d47dac985754ff6eedd7b0eaab26690266",
        "apply": "91ea42adb7b8dcc44c82a99ac31564b2381637b8f03f98cd9dd00fec501aaee9",
        "sample": "16021c80c9d0c2f2da0ccc100d7ed4f70c33d53fbd3b1a3d29e322b9efde1d81",
        "collapse": "8fa0374e55c7d959d61ba11d2f2eb51cc2febacfdd2fa65dfff38ede202a637c",
        "collapse_scale_f64": "89a4c97ac6aea077b5876c52f5eb581ae1102858c97142557cb8f682fbdbd71e",
    },
    CPU / "reduction.rs": {
        "marginal_into": "964c26631bf7cf528052f7825b4907b523d83feffb20ef87fc2d73a46bf54f49",
    },
    CORE / "kernels/pauli_expectation.rs": {
        "compensated_add": "b2c8851850b4506930624b1e0a78aa5d1720a818d4e2e923892f4c21752b4199",
    },
    CORE / "kernels/probability.rs": {
        "cpu_marginal_probabilities_kernel": (
            "4726fe848dcb4c16285283405c487c70e77a24750e986102de87902ddd4c26b5"
        ),
        "marginal_probability": "846eb773fef88c8c0dcfd4b51beeb97a5014f43daedbfc89d67548f2440a1513",
    },
    CORE / "simulator/runtime/host.rs": {
        "with_client": "6dd49b8c86f6948b0edab2364249f2bde4b75d0aad2ff7a99848c29e3e543647",
        "sync": "92b20e6583dedea440a166bc76bc20af0ef18cac4d22612e5b3e1508e6ef7145",
        "read_into": "f3820ef49e2953abe226983ed24ab5ac1729d328f99ae7c8c5d6901abe328ea8",
    },
    CPU / "sampling.rs": {
        "run_shots": "a2ef27141146efe4543a86d1bc5d3aec31ad94365bc856e96aae24ea1a284de6",
    },
    METAL / "readback.rs": {
        "decode_shot_metadata": (
            "925481cf1b046d37361ce5e1250747e618c327ec817e571c0d07f26339656ce4"
        ),
    },
    CORE / "kernels/sampler.rs": {
        "aggregate_sparse_counts_kernel": (
            "7c3c302c60e666a640da74791106dce8e4c354b0daf766e9c773beab4dd3b819"
        ),
    },
    CORE / "kernels/measurement.rs": {
        "initialize_amplitude": "992648d95bb4c0b72b7d15932ef7bc255ac0bc39a72e50b87947a17db369a502",
        "cpu_initialize_shot_kernel": (
            "011421ed183f4037bf22c7ca6e592fc3382f3f4ce337a033b75910bc8a377541"
        ),
        "projected_outcome": "65acc66658d17e9e3ebdad5b5ce971cb4ddceed3fdff8756639b3e908149954e",
        "amplitude_weight": "0726eaa9e3f7625904cf159f4eab4778e55106c925218ee47de91fa6764dd320",
        "cpu_measurement_norm_kernel": (
            "7f10b8872655e7ae7299c6eb94af152c6f3d7484a9b2220fd3bbbb44da40e02e"
        ),
        "collapsed_component": "123d5444f446776097223ba0630f53f82e656fa6e8dc6c24648f60105286584a",
        "cpu_measurement_collapse_kernel": (
            "631a48cf2c40f4964e01e821bf03cd244f5b61cabe57294c6088ec5813e7d3c4"
        ),
        "measurement_mix": "41236b273abc4796622058b7d816a7300afac3692189e52af71bb0d71ff216d8",
        "measurement_hash": "a7256f38120f4f1b717bc4a93d3c886c0cff7b5cc2eec05fc83f64d972c272c9",
        "initialize_shots_kernel": (
            "552fcbca251703287136b83d79d57007323ed497da3f9de1006d719805612369"
        ),
    },
    METAL / "sampling.rs": {
        "run_shots_with_metrics": (
            "cba01e13b9e3666da756c76e4e64572afc1e9541fb089c1989a614e6a9ce415e"
        ),
        "gate": "1698cb632cdce7db6525fc1adf690f40aa543ca8a74edb58eecab1a8b548a639",
        "run_shots": "10a29b206e9b4329d7138b5ee4c646a0ac47158e26b22d8cee1c061d2b7a4102",
        "launch_sparse_aggregation": (
            "d484bc269a10e2821cc4702fc4ffd692a4c69ec29e257b0536612bd039205f19"
        ),
    },
    SHOTS: {
        "run": "57970d8b1ed35c3e877b79009d76bef7658a249492e878c3e8938a91e41ac642",
        "execute_batch": "7a3f3fa622f0cd3d14f74a2a25c2113d2172dcd2440bcb0c00b5011f8a02d270",
        "merge_counts": "e2d44f2ba6877f19a9cb63ac41e44c9f07a4eeaca4d79b5e71d09d06daf4fe1e",
        "launch_initialize_shots": (
            "fbeea2e8a616be3e818ada75f1b480fc7fcd0ab68e22e6e9a29780a7e82fefcc"
        ),
        "launch_measurement_probabilities": (
            "e6741cc4cd7c1114c4a86817c409ceec75ef7590d5c08235f19a7992f7328167"
        ),
        "launch_measurement_sample_write": (
            "9829b6f7f7ee46fda6cc36225b1b58135d504ad7e027779c1e51dcccc6b9ee88"
        ),
        "launch_measurement_collapse": (
            "f2dcba7b3dec297bdbac15e8579dcb6cc8169f16da76865d2ada7f56246e2a05"
        ),
    },
    METAL / "device.rs": {
        "sync_client": "79bf724e6047e3802ec475b68b74ed9cf42340be4ba96e462f6bb9b1a70f31fe"
    },
    METAL / "resource.rs": {
        "read_buffer": "84fcb0d4bd61c2571c88f6ca278be69ce3caff97ba24182a4a0e0f3182941d5f",
    },
    METAL / "dispatch.rs": {
        "launch_unitary_with_offset": (
            "2aec58ab5ec51d89516ea0d9b1b3981e01351f20364b37439b94ead5163acf88"
        ),
    },
    CUDA / "execution.rs": {
        "run_cuda_shots": "9ffd298d0c481382e1376888f4055e4ab9aa0de33f20e1521ea6c3af96616b7d",
        "gate": "9fa838dd527d139f64a42d0a6b0df03966ce7ce915d1f41f4f8d95aed84f5ea0",
        "decode_cuda_shot_counts": (
            "98e6334ca4c023dfd0bdb440fc148f86a188a363470871ad50183e007269d419"
        ),
        "run_shots": "9a9e80856f249d12ae82f6ef76176f1507b0e9b770c5c3d2bed890bd357eed15",
        "sync_client": "ec8a2484682f101839373c0c08724b152e1baae61012885344b9b5e17b02f07c",
        "read_u32_buffer": "f0f9f8a7696cc8f43776383edc1a657e143dd257d99f1ff09582d187802631c7",
        "upload_measurements": "568ba632700100ba62905c6f04e79a2cd3e31cfb5ff74fe4ddf58675d4ed3688",
    },
    CUDA / "kernels.rs": {
        "checked_wide_static_grid": (
            "d803da687d60f1da2df0c65677ebe1fdf5ebaa0cfe6f9865bb755f83023ef18d"
        ),
        "wide_geometry": "c722762a413c0c1a2e731dbc22be25bd162fbdb076f2f7a072b371258e349c21",
        "launch_unitary": "361f8423d2991d4165e45334cd4d4dfe75673c633c23cba36f920b5801f415a9",
    },
}


# The checked conclusions rely on these exact enqueue/fence contracts.
CUBECL_0_11_4 = {
    "cubecl-cpu": "a5622ec8466f1b1373c5b0e2e420f30a9b49ad06b1919232daaefb748d77941a",
    "cubecl-cuda": "1d55b98f35f8e9fe6ec8a9b870100fb841a995b866ea3ca1a750d05c96fafc06",
    "cubecl-metal": "888e4a690a66a484e8fec9e61598b0af1c44a6af20fed64d7c8fd4e628843d64",
    "cubecl-runtime": "cc18c95e3b851f50f807c40056e02b70d46773ca478b97ae4e93516d97cf9933",
    "cubecl-server": "c8494d0b834cd9319ea0b0a6c756f7b163ad94a096d964cb91b9d1e0757b3295",
}


def _function(root: Path, path: Path, name: str) -> str:
    # All pinned functions (also upload_measurements, within an impl) keep
    # their closing brace at the indentation where the signature starts.
    source = (root / path).read_text(encoding="utf-8")
    matches = re.findall(
        rf"^(?P<indent> *)(?P<fun>[^\n]*\bfn {name}(?:<[^\n]+?>)?\([\s\S]+?^\1\}})",
        source,
        re.MULTILINE,
    )
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one {name} function")
    return matches[0][1]


def _pin(path: Path, name: str, source: str, expected: str) -> None:
    if hashlib.sha256(source.encode()).hexdigest() != expected:
        raise ValueError(f"{path}: unreviewed shot schedule glue: {name}")


def _status_latches(root: Path) -> str:
    source = _function(root, CORE / "kernels/measurement.rs", "measurement_sample_write_kernel")
    guarded_write = r"&& status\[shot\] == (\d+)u32\s*\{\s*status\[shot\] = (\d+)u32;\s*\}"
    rules = re.findall(guarded_write, source)
    # The only remaining occurrence may be the argument declaration. In
    # particular, no unconditional reset or indirect write can follow a latch.
    remaining = re.findall(r"\bstatus\b", re.sub(guarded_write, "", source))
    if len(rules) != 4 or remaining != ["status"]:
        raise ValueError("unreviewed measurement status write")
    return repr([(int(when), int(error)) for when, error in rules])


def _schedule(
    root: Path, path: Path, name: str, client: str, handles: tuple[str, ...], pin: str
) -> str:
    body = _function(root, path, name)
    # Shot::finish returns host::sync directly. GPU adapters consume the
    # Result with ? before reading back their classical outputs.
    cpu = path == CPU / "measurement.rs"
    call = "host::sync" if cpu else "sync_client"
    pattern = rf"{call}\(\s*{re.escape(client)},\s*&\[([^\]]+)\],?\s*\)"
    if not cpu:
        pattern += r"\?"
    matches = list(re.finditer(pattern, body))
    if len(matches) != 1:
        raise ValueError(f"{path}: expected a fallible final buffer fence using the shot client")
    match = matches[0]
    slots = []
    for item in match[1].split(","):
        name_token = item.strip()
        if not name_token:
            continue
        if name_token not in handles:
            raise ValueError(f"{path}: unreviewed shot fence handle: {name_token}")
        slots.append(handles.index(name_token))
    _pin(path, name, body[: match.start(1)] + "AUDITED_FENCE_OUTPUTS" + body[match.end(1) :], pin)
    return repr(slots)


def _python_handoff(root: Path) -> None:
    # QURI's call into Simulator is already bound in lower_mid_measurement.
    # Here bind the facade and error translator that consume the Rust result.
    for file, cls, name, digest in (
        (
            "python/qulomb/simulator.py",
            "Simulator",
            "__init__",
            "c8ffb14d494662f6a026f3e7954379f30adb3ea2ff9e2478bdc8b720ed9136b8",
        ),
        (
            "python/qulomb/simulator.py",
            "Simulator",
            "run_shots",
            "2067041da9cf8e8f7c91adc70e2ad4209034b15191fab97f31f5f8b09e7e7a5c",
        ),
        (
            "python/qulomb/_error_translation.py",
            "",
            "raise_public_native_error",
            "30da0fe994a06d19d32cb6225ad9ff6139f1dfc7844734c6259140a66226c565",
        ),
    ):
        nodes = ast.parse((root / file).read_text(encoding="utf-8")).body
        if cls:
            nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
        fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
        _pin(Path(file), name, ast.dump(fn), digest)


def _lower(root: Path) -> str:
    _python_handoff(root)
    packages = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))["package"]
    expected = {(name, "0.11.4", digest) for name, digest in CUBECL_0_11_4.items()}
    actual = {
        (pkg["name"], pkg["version"], pkg.get("checksum"))
        for pkg in packages
        if pkg["name"] in CUBECL_0_11_4
    }
    if actual != expected:
        raise ValueError("recheck CubeCL shot claim and synchronization contracts")
    for path, functions in PINS.items():
        for name, digest in functions.items():
            _pin(path, name, _function(root, path, name), digest)
    # Both precisions bind the same launch sequence. A failed collapse or
    # final fence aborts before the next action or count publication.
    cpu_sampling = CPU / "sampling.rs"
    cpu_drivers = re.findall(
        r"^macro_rules! execute_shot_gates \{[\s\S]+?^\}",
        (root / cpu_sampling).read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if len(cpu_drivers) != 1:
        raise ValueError(f"{cpu_sampling}: unreviewed shot schedule glue: execute_shot_gates")
    _pin(
        cpu_sampling,
        "execute_shot_gates",
        cpu_drivers[0],
        "55919cd5da2bc2cbe7ad7e8d8899794b05f0fea8403d5e28b12763fceffa98dd",
    )
    # New launch tree is part of the wide selection callback, not the
    # archived narrow three-kernel proof. Bind all shared setup and effect
    # sources, including the depth/stride and actual stage wiring.
    for path, digest in (
        (
            CORE / "simulator/wide_measurement.rs",
            "1296eb7812a784b79d96ff338f7676bcb98d5a2bcc9767b09068205307ade3e6",
        ),
        (
            CORE / "kernels/measurement_wide.rs",
            "ec343ec3288b853d313145098241aa424af89fb25d6e994cc0746131aff6da02",
        ),
    ):
        _pin(path, "wide measurement producer", (root / path).read_text(), digest)
    cpu = _schedule(
        root,
        CPU / "measurement.rs",
        "finish",
        "self.client",
        ("&self.re", "&self.im"),
        "402cdb1a3059d7f8e4b76b93894316ae80280bd0610b6e850870d6c87fbab9f1",
    )
    metal = _schedule(
        root,
        METAL / "sampling.rs",
        "finish",
        "client",
        ("&metadata", "&rows", "&state.real", "&state.imag"),
        "65b59fa316cc94a05a1341be7b944801b27a0079fe14e62023a27226d914b366",
    )
    cuda = _schedule(
        root,
        CUDA / "execution.rs",
        "finish",
        "self.context",
        ("status", "classical", "&state.real", "&state.imag"),
        "bd15fbb19a25973e8fd6c3d21a7acee7835f124c4ebca24357957af4e8cd09a8",
    )
    return f"""namespace ShotSchedule
def sourceCpuFence : List Nat := {cpu}
def sourceMetalFence : List Nat := {metal}
def sourceCudaFence : List Nat := {cuda}
def sourceSampleLatches : List (Prod Nat Nat) := {_status_latches(root)}
end ShotSchedule
"""


if __name__ == "__main__":
    try:
        print(_lower(Path(sys.argv[1])))
    except (IndexError, OSError, StopIteration, ValueError) as error:
        raise SystemExit(str(error)) from None
