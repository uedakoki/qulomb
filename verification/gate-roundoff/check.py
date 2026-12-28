"""Bind the finite-roundoff models to existing source and compiler receipts."""

import argparse
import ast
import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import fused_msl
import msl
import ptx
import ptx_wide
from check_host import check_pair_launch, fused_metadata
from lower_gpu_density import extract

HERE = Path(__file__).resolve().parent
PYTHON = "python/qulomb/simulator.py"
ROUTE_NAMES = ("run", "_run_unfused", "_run_with_gate_fusion")
CORE = "crates/qulomb-core/src"
PYO3 = "crates/qulomb-python/src"
RUST = {
    f"{CORE}/gate.rs": (
        "single_qubit_matrix",
        "single_qubit_matrix_f64",
        "sin_cos_to_f32",
        "kernel_entries",
    ),
    f"{CORE}/simulator/cpu/execution.rs": ("run_with_options_and_fusion_and_extra", "execute_plan"),
    f"{CORE}/simulator/cpu/kernels.rs": (
        "run_f32",
        "run_f64",
        "run",
        "resident",
        "launch_state",
        "launch",
        "launch_single",
        "launch_diagonal",
    ),
    f"{CORE}/simulator/fusion/assembly.rs": (
        "lower_operations",
        "assemble_single_qubit_run",
        "multiply_single_qubit_matrices",
    ),
    f"{CORE}/simulator/fusion/assembly/order.rs": ("compose_target",),
    f"{CORE}/simulator/metal/dispatch.rs": (
        "build_diagonal_payload",
        "launch_diagonal_run",
        "launch_single_qubit",
        "launch_cost_bounded_single_qubit_run",
        "launch_fused_single_qubit_chunk",
    ),
    f"{CORE}/simulator/metal/execution.rs": (
        "execute_plan_to_device_with_lifecycle_and_allocation",
    ),
    f"{CORE}/simulator/plan.rs": ("lower_cuda_fused_operations",),
    f"{CORE}/simulator/runtime/cuda/execution.rs": ("run_f32", "execute_to_device"),
    f"{CORE}/simulator/runtime/cuda/kernels.rs": (
        "execute_prepared_gate_with_offset",
        "launch_gate",
        "launch_single_qubit",
    ),
    f"{CORE}/kernels/diagonal.rs": (
        "encode_diagonal_gate",
        "masked_parity",
        "apply_diagonal_run_kernel",
    ),
    f"{CORE}/kernels/single_qubit.rs": (
        "restore_logical_index",
        "apply_single_qubit_kernel",
        "apply_fused_single_qubit_run_kernel",
    ),
    f"{PYO3}/simulator.rs": ("run", "run_unfused"),
    f"{PYO3}/simulator/core.rs": ("run_statevector",),
    f"{PYO3}/statevector.rs": ("to_numpy",),
}


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def bindings(root: Path) -> str:
    """Hash the raw named bodies; whitespace in a string is never discarded."""
    entries = []
    for path, functions in RUST.items():
        original = (root / path).read_text()
        for function in functions:
            entries.append(f"{_digest(extract(original, function))}  {path}:{function}")
    cpu = f"{CORE}/simulator/cpu/kernels.rs"
    casts = (root / cpu).read_text()
    for precision in ("f32", "f64"):
        (impl,) = re.findall(rf"impl Amplitude for {precision} \{{.*?^\}}", casts, re.M | re.S)
        entries.append(f"{_digest(impl)}  {cpu}:Amplitude::{precision}")
    for method in _routes((root / PYTHON).read_text()):
        entries.append(f"{_digest(ast.dump(method))}  {PYTHON}:{method.name}")
    return "\n".join(entries) + "\n"


def _routes(source: str) -> list[ast.FunctionDef]:
    (owner,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "Simulator"
    )
    declarations = {node.name: node for node in owner.body if isinstance(node, ast.FunctionDef)}
    return [declarations[name] for name in ROUTE_NAMES]


def _native_routes(source: str) -> tuple[object, object]:
    """Execute the actual facade/selector with distinct typed-call sentinels."""
    methods = _routes(source)
    wrapper = ast.parse("from __future__ import annotations\nclass Probe: pass")
    owner = wrapper.body[1]
    if not isinstance(owner, ast.ClassDef):
        raise TypeError("missing probe class")
    owner.body = methods
    native_circuit, initial, wrapper_tag = object(), object(), object()
    calls = []

    def track(name: str) -> Callable[..., str]:
        def native(*args: object) -> str:
            if args != (native_circuit, initial):
                raise ValueError("facade supplied incorrect native arguments")
            calls.append(name)
            return name

        return native

    scope = {
        "_native_circuit": lambda _: native_circuit,
        "StateVector": lambda raw: (wrapper_tag, raw),
    }
    exec(compile(ast.fix_missing_locations(wrapper), PYTHON, "exec"), scope)
    facade = scope["Probe"]()
    facade._native = SimpleNamespace(run=track("fused"), run_unfused=track("serial"))
    facade._prepare_initial_state = lambda *_: SimpleNamespace(native_args=lambda: (initial,))
    results = (
        facade.run(object(), initial),
        facade._run_unfused(object(), initial),
    )
    if results != ((wrapper_tag, "fused"), (wrapper_tag, "serial")) or calls != ["fused", "serial"]:
        raise ValueError("public fused and serial calls do not reach distinct native entries")
    return results


def _route_negative(root: Path) -> None:
    original = (root / PYTHON).read_text()
    _native_routes(original)
    exact = "else self._native.run_unfused"
    if original.count(exact) != 1:
        raise ValueError("missing native selector negative control")
    try:
        _native_routes(original.replace(exact, "else self._native.run"))
    except ValueError as error:
        if "do not reach distinct native entries" not in str(error):
            raise
    else:
        raise ValueError("same-grammar Python serial-to-fused mutation passed")
    print("Actual Python resolver sends fused/serial to distinct native entries; alias rejected")


def _checked(path: Path, lists: tuple[Path, ...]) -> str:
    pins = {}
    for receipt in lists:
        for line in receipt.read_text().splitlines():
            expected, filename = line.split()
            pins[filename] = expected
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pins[path.name]:
        raise ValueError(f"unreviewed artifact bytes: {path.name}")
    return raw.decode()


def _factor(expr: ptx.Expr) -> tuple[str, int]:
    if isinstance(expr, str) and re.fullmatch(r"[ac]\d", expr):
        return expr, 1
    match expr:
        case ("fneg", str(leaf)) if re.fullmatch(r"[ac]\d", leaf):
            return leaf, -1
    raise ValueError(f"unreviewed coefficient or amplitude leaf: {expr!r}")


def _ordered_products(expr: ptx.Expr) -> list[tuple[str, str, int]]:
    """Describe the *live* rounding DAG, not the count of dead instructions."""
    terms = []
    while isinstance(expr, tuple) and expr[0] == "fma":
        _, x, y, expr = expr
        terms.append((_factor(x), _factor(y), 1))
    sign = 1
    if isinstance(expr, tuple) and expr[0] == "fneg":
        _, expr = expr
        sign = -1
    match expr:
        case ("fmul", x, y):
            terms.append((_factor(x), _factor(y), sign))
        case _:
            raise ValueError("not one rounded product and an FMA chain")
    products = []
    for (x, a), (y, b), c in reversed(terms):
        coef, amplitude = sorted((x, y), reverse=True)
        if not (coef.startswith("c") and amplitude.startswith("a")):
            raise ValueError("wrong live pair sources")
        products.append((coef, amplitude, a * b * c))
    return products


def pair_rounds(rows: list[ptx.Expr]) -> None:
    """Each bound applies to the correct four uniquely signed products."""
    if len(rows) != 4:
        raise ValueError("wrong output row count")
    names = [("a0", "a1"), ("a2", "a3")]
    for i, raw in enumerate(rows):
        row, imag = divmod(i, 2)
        products = []
        for col, (re_, im) in enumerate(names):
            c = 4 * row + 2 * col
            if imag:
                products.extend(((f"c{c}", im, 1), (f"c{c + 1}", re_, 1)))
            else:
                products.extend(((f"c{c}", re_, 1), (f"c{c + 1}", im, -1)))
        if sorted(_ordered_products(raw)) != sorted(products):
            raise ValueError(f"wrong four signed terms at output row {i}")


def _fused(text: str, n: int, lanes: int) -> None:
    # atlas already walks every output and requires exactly (2^n)-1 live
    # additions, ending at a contribution with the checked complex products.
    fused_msl.atlas(text, n, lanes)


def phase_rounds(text: str) -> None:
    """The audited diagonal MSL commits a two-term product twice per stage."""
    lines = """
        float const v168 = *v167;
        float const v173 = *v172;
        float const v174 = *v227;
        float const v176 = *v228;
        float const v177 = v176 * v173;
        float const v283 = -v177;
        float const v284 = fma(v174, v168, v283);
        float const v182 = v176 * v168;
        float const v285 = fma(v174, v173, v182);
        *v227 = v284;
        *v228 = v285;
        float const v191 = *v190;
        float const v196 = *v195;
        float const v197 = *v227;
        float const v199 = *v228;
        float const v200 = v199 * v196;
        float const v286 = -v200;
        float const v287 = fma(v197, v191, v286);
        *v190 = v287;
        float const v209 = v199 * v191;
        float const v288 = fma(v197, v196, v209);
        *v195 = v288;
    """
    start = 0
    for step in lines.splitlines():
        step = step.strip()
        if not step:
            continue
        cursor = text.find(step, start)
        if cursor < 0 or text.count(step) != 1:
            raise ValueError(f"wrong diagonal phase operand or store: {step}")
        start = cursor + len(step)


def _gpu(args: argparse.Namespace) -> None:
    original = HERE.parent / "gpu-pair-source"
    one = args.pair / "cuda-single-pair.ptx"
    exact = _checked(one, (original / "capture.sha256",))
    pair_rounds(ptx.effects(exact))
    named = args.pair / "named-single-pair.msl"
    pair_rounds(msl.effects(_checked(named, (original / "capture.sha256",))))
    for lane, file in ((32, "pair-U64-p1.ptx"), (256, "pair-U64-p8.ptx")):
        wider = _checked(args.cuda_wide / file, (original / "offline_u64.sha256",))
        pair_rounds(ptx_wide.effects(wider, lane))
        metal = _checked(args.cuda_wide / file.replace(".ptx", ".msl"), (HERE / "emitted.sha256",))
        pair_rounds(msl.effects(metal, lane))
    two = args.fused / "named-fused-pair-run.msl"
    _fused(_checked(two, (original / "fused_capture.sha256",)), 2, 32)
    for wide in sorted(args.metal_wide.glob("fused-*.msl")):
        meta = wide.with_suffix(".metadata.txt")
        _checked(meta, (original / "fused_wide_capture.sha256",))
        n, lanes = fused_metadata(meta)
        _fused(_checked(wide, (original / "fused_wide_capture.sha256",)), n, lanes)
    if len(list(args.metal_wide.glob("fused-*.msl"))) != 4:
        raise ValueError("missing audited wide Metal capture")
    for width in (32, 64):
        diagonal = _checked(args.diagonal / f"diagonal-U{width}.msl", (HERE / "emitted.sha256",))
        phase_rounds(diagonal)
    diagonal_bad = diagonal.replace("fma(v197, v196, v209)", "fma(v197, v191, v209)")
    try:
        phase_rounds(diagonal_bad)
    except ValueError as err:
        if "wrong diagonal phase operand" not in str(err):
            raise
    else:
        raise ValueError("same-grammar diagonal phase mutation passed")
    # Same-type and instruction-shape negative: one FMA's state input
    # changes to the other component but keeps all rounded operation counts.
    mutant, count = re.subn(r"(fma\.rn\.f32\s+%r35, %r18, )%r29(, %r34;)", r"\g<1>%r30\2", exact)
    if count != 1:
        raise ValueError("missing audited CUDA mutation")
    try:
        pair_rounds(ptx.effects(mutant))
    except ValueError as err:
        if "wrong four signed terms" not in str(err):
            raise
    else:
        raise ValueError("same-grammar rounded DAG mutation passed")
    print("CUDA U32/U64, Metal U32 pair and four Metal 3/4-target plus 2-target captures checked")


def main() -> None:
    """Require the checked source and, optionally, authenticated GPU receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--fused", type=Path)
    parser.add_argument("--cuda-wide", type=Path)
    parser.add_argument("--metal-wide", type=Path)
    parser.add_argument("--diagonal", type=Path)
    args = parser.parse_args()
    if bindings(args.root) != (HERE / "source.sha256").read_text():
        raise ValueError("unreviewed source body on named-gate roundoff route")
    check_pair_launch(args.root / CORE)
    _route_negative(args.root)
    paths = [args.pair, args.fused, args.cuda_wide, args.metal_wide, args.diagonal]
    if any(paths):
        if not all(paths):
            parser.error("all pair/fused/wide/diagonal directories are required")
        _gpu(args)
    print("Actual named-gate routes, coefficient casts and readback checked")


if __name__ == "__main__":
    main()
