"""Check the actual density estimator wiring and lower three GPU leaf operations."""

import ast
import hashlib
import re
import sys
from functools import lru_cache
from pathlib import Path

from lower_density_capture import lower
from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src/"
BINDING = "crates/qulomb-python/src/simulator/"

# Guard only the inspected functions, not whole runtime files. The hashes are
# upkeep/identity checks for plumbing, not theorems about Rust or Python.
SEAMS = {
    CORE + "kernels/density.rs": "density_pauli_contributions_kernel",
    CORE + "kernels/pauli_expectation.rs": "pairwise_sum_kernel copy_expectation_scalar_kernel",
    CORE + "simulator/density.rs": "from_parts into_parts run_cuda channel_shapes output_parts",
    CORE + "statevector.rs": "state_len logical_qubit_mask",
    CORE + "simulator/metal/density.rs": (
        "run_density launch_pauli_contributions reduce_pairwise launch_copy_scalar"
    ),
    CORE + "simulator/metal/reduction.rs": "launch_pairwise_sum",
    CORE + "simulator/metal/device.rs": "metal_client sync_client",
    CORE + "simulator/metal/resource.rs": "read_buffer required_address_type validate_address_type",
    CORE + "simulator/metal/readback.rs": "checked_readback",
    CORE + "simulator/runtime.rs": "run_cuda_density",
    CORE + "simulator/runtime/pauli.rs": "pauli_masks",
    CORE + "simulator/runtime/cuda.rs": "new ordinal",
    CORE + "simulator/runtime/cuda/device.rs": "initialize_client open_client",
    CORE + "simulator/runtime/cuda/density.rs": (
        "run_density run_cuda_density launch_pauli_reduction read_f32_as_f64"
    ),
    CORE + "simulator/runtime/cuda/kernels.rs": (
        "launch_density_pauli_contributions launch_pairwise_sum launch_copy_expectation_scalar "
        "required_address_type cuda_address_type"
    ),
    CORE + "simulator/runtime/cuda/execution.rs": "sync_client",
    BINDING + "density.rs": "new run preflight validate_pauli_metadata",
    BINDING + "request.rs": "parse_pauli_terms",
    "crates/qulomb-python/src/error.rs": "to_py_err",
    "python/qulomb/_error_translation.py": "raise_public_native_error",
    "python/qulomb/simulator.py": "_preflight_density_matrix _run_density_matrix",
    "python/qulomb_quri/density.py": "_density_request create_density_matrix_estimator",
    "python/qulomb_quri/operator.py": (
        "PauliOperator _normalize_coefficient _convert_label _validate_term_indices_within_state "
        "convert_operator"
    ),
}
PHYSICAL_PTX = {
    "pauli": "25235d5aee66c58245ca64560cfb3f9abc6687c2af9dbb5052a7415278f26c65",
    "pairwise": "c24f550abc2030e25d5eba55b7342f48789c432914df274dac499d1baee28a0a",
    "scalar": "6a8a8b5abfd48e1dcccf74b2edcd1cb906233d40a97cd75016ab1ce2bdf4df33",
}


def _digest(text: str | bytes) -> str:
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


@lru_cache(maxsize=1)
def _definitions(source: str) -> tuple[ast.FunctionDef | ast.ClassDef, ...]:
    """Reuse one syntax tree across checks of the same source text."""
    return tuple(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    )


def _function_digest(path: str, name: str, source: str) -> str:
    if path.endswith(".py"):
        (node,) = (node for node in _definitions(source) if node.name == name)
        return _digest(ast.dump(node))
    item = extract(source, name)
    if path.startswith(CORE + "kernels/"):
        # Match the actual attribute immediately before the kernel's doc comment.
        # Normalizing whitespace here would also change the address-type literal.
        prefix = source[: source.index(item)]
        if not re.search(
            r'^#\[cube\(launch_unchecked, address_type = "dynamic"\)\]\n(?:///[^\n]*\n)*\Z',
            prefix,
            re.MULTILINE,
        ):
            raise ValueError(f"changed density source seam: {path}:{name}")
    # Keep the entire extracted Rust item, including any whitespace in literals.
    return _digest(item)


def _source_custody(root: Path) -> dict[str, str]:
    return {
        f"{path}:{name}": _function_digest(path, name, (root / path).read_bytes().decode("utf-8"))
        for path, names in SEAMS.items()
        for name in names.split()
    }


def _check_source(root: Path) -> None:
    expected = dict(
        line.split()
        for line in (HERE / "density_observable_source.sha256").read_text().splitlines()
    )
    got = _source_custody(root)
    if expected.keys() != got.keys():
        raise ValueError("density observable seam inventory changed")

    def check(path: str, name: str, actual: str) -> None:
        key = f"{path}:{name}"
        if actual != expected[key]:
            raise ValueError(f"changed density source seam: {key}")

    for key, actual in got.items():
        check(*key.split(":"), actual)
    # The Python match names metal::run_density, which is a re-export.
    metal = (root / CORE / "simulator/metal.rs").read_bytes()
    reexport = b"pub use density::{estimate_density_peak_bytes, run_density};"
    if not metal.startswith(b"mod density;\n") or metal.splitlines().count(reexport) != 1:
        raise ValueError("changed Metal density module or re-export")
    # All edits are same-grammar and are made to the current production source.
    for path, name, old, new in (
        (
            BINDING + "density.rs",
            "new",
            "device: device.to_owned()",
            'device: "cpu".to_owned()',
        ),
        (
            BINDING + "density.rs",
            "run",
            '"cuda" => qulomb_core::simulator::density::run_cuda(density_request)',
            '" cuda" => qulomb_core::simulator::density::run_cuda(density_request)',
        ),
        (
            BINDING + "density.rs",
            "run",
            "qulomb_core::simulator::metal::run_density(density_request)",
            "run_cpu(density_request)",
        ),
        (
            CORE + "simulator/density.rs",
            "run_cuda",
            "super::runtime::run_cuda_density(request)",
            "run_cpu(request)",
        ),
        (
            CORE + "simulator/runtime.rs",
            "run_cuda_density",
            "cuda::CudaDispatch::new(0).run_density(request)",
            "crate::simulator::density::run_cpu(request)",
        ),
        (
            CORE + "kernels/density.rs",
            "density_pauli_contributions_kernel",
            '"dynamic")]\n/// Compute one real contribution',
            '" dynamic")]\n/// Compute one real contribution',
        ),
        (
            CORE + "kernels/density.rs",
            "density_pauli_contributions_kernel",
            "index * len + column",
            "column * len + index",
        ),
        (
            CORE + "simulator/metal/density.rs",
            "run_density",
            "index + 1,\n                expectation_buffer_len",
            "index,\n                expectation_buffer_len",
        ),
        (
            CORE + "simulator/runtime/cuda/density.rs",
            "run_cuda_density",
            "execution::sync_client(&context, &[&scalar_output])?;",
            "let _ignored = execution::sync_client(&context, &[&scalar_output]);",
        ),
        (
            "python/qulomb_quri/density.py",
            "create_density_matrix_estimator",
            "complex(trace)",
            "complex(1)",
        ),
    ):
        original = (root / path).read_bytes().decode("utf-8")
        mutant = replace_once(original, old, new)
        detail = f"changed density source seam: {path}:{name}"
        try:
            check(path, name, _function_digest(path, name, mutant))
        except ValueError as error:
            if str(error) != detail:
                raise
            print(f"Rejected: {detail}")
        else:
            raise ValueError(f"mutation accepted: {detail}")


def _msl_identity(source: str) -> str:
    # CubeCL enumerates the three explicitly attributed builtins in a variable
    # order and numbers their SSA names accordingly. Keep their uses bound to
    # the role named by their attribute, and keep every other token and binding.
    roles = ("threadgroups_per_grid", "threadgroup_position_in_grid", "thread_index_in_threadgroup")
    for role in roles:
        (name,) = re.findall(rf"(\b{role}_v\d+) \[\[{role}]]", source)
        source = re.sub(rf"\b{name}\b", role, source)
    # The five component projections are numbered by the same enumeration.
    # Rename a declaration *and its uses* by the builtin and axis it reads.
    projected = re.findall(
        r"uint32_t const (v\d+) = (threadgroups_per_grid|threadgroup_position_in_grid)\[([012])];",
        source,
    )
    slots = {(role, axis) for _, role, axis in projected}
    required = {(roles[0], x) for x in "01"} | {(roles[1], x) for x in "012"}
    if len(projected) != 5 or slots != required:
        raise ValueError("changed MSL geometry component bindings")
    rename = {name: f"{role}_axis_{axis}" for name, role, axis in projected}
    if len(rename) != 5:
        raise ValueError("duplicate MSL geometry component variable")
    source = re.sub(r"\bv\d+\b", lambda m: rename.get(m[0], m[0]), source)
    params = re.compile(
        r"(?:, (?:uint3|uint32_t) const (?:"
        + "|".join(roles)
        + r") \[\[(?:"
        + "|".join(roles)
        + r")]]){3}"
    )
    (region,) = params.finditer(source)
    canonical = ", ".join(sorted(region.group().split(", ")))
    return source[: region.start()] + canonical + source[region.end() :]


def _emissions(directory: Path, historical: bool) -> dict[str, str]:
    names = ("pauli", "pairwise", "scalar")
    if historical:
        files = {f"{key}-physical": directory / f"density-{key}-physical.ptx" for key in names}
        expected = {f"{key}-physical": value for key, value in PHYSICAL_PTX.items()}
    else:
        files = {
            f"{key}-{ext}{width}": directory / f"density-{key}-U{width}.{ext}"
            for key in names
            for ext in ("msl", "ptx")
            for width in (32, 64)
        }
        expected = dict(
            line.split()
            for line in (HERE / "density_observable_emitted.sha256").read_text().splitlines()
        )
    if expected.keys() != files.keys():
        raise ValueError("density observable compiler inventory changed")
    result = {}
    for key, path in files.items():
        raw = path.read_bytes()
        src = raw.decode("ascii")
        checked = _msl_identity(src) if path.suffix == ".msl" else raw
        if _digest(checked) != expected[key]:
            raise ValueError(f"changed density emitted leaf: {key}")
        result[key] = src
    if not historical:
        program = result["pauli-msl32"]
        # Reuse the batch X factor in place of the group ID's Z component.
        # All the declared projections and types stay the same.
        (z,) = re.findall(
            r"uint32_t const (v\d+) = threadgroup_position_in_grid_v\d+\[2];", program
        )
        (x,) = re.findall(r"uint32_t const (v\d+) = threadgroups_per_grid_v\d+\[0];", program)
        mutant = replace_once(program, f"v126 = uint32_t({z});", f"v126 = uint32_t({x});")
        if _digest(_msl_identity(mutant)) == expected["pauli-msl32"]:
            raise ValueError("MSL cross-coordinate wiring mutation was accepted")
        print("Rejected: live MSL cross-coordinate wiring")
    return result


def _msl_expression(program: str, expression: str, stores: str, inputs: dict[str, str]) -> str:
    lines = [line.strip() for line in program.splitlines()]
    (written,) = re.findall(stores, program, re.MULTILINE)
    selected = [i for i, line in enumerate(lines, 1) if re.fullmatch(expression, line)]
    lower(lines, selected, inputs, fp=True)
    return inputs[written]


def _ptx_expression(program: str, expression: str, inputs: dict[str, str]) -> str:
    # Only the final branch join to global store is interpreted. The entire
    # original PTX was checked above, including pointers, branches and guards.
    lines = program.splitlines()
    (written,) = re.findall(r"st.global.b32\s+\[%rd\d+], (%r\d+);", program)
    stop = program[: program.index("st.global.b32")].count("\n")
    start = max((i for i, line in enumerate(lines[:stop]) if line.startswith("$L")), default=-1)
    selected = [
        i
        for i, line in enumerate(lines[:stop], 1)
        if i > start + 1 and re.fullmatch(expression, line.strip())
    ]
    lower(lines, selected, inputs, fp=True)
    return inputs[written]


def _values(key: str, program: str) -> str:
    pauli = key.startswith("pauli")
    if "-msl" in key:
        if pauli:
            return _msl_expression(
                program,
                r"float const (v103|v150|v151) = .*;",
                r"^\*v108 = (v\d+);$",
                dict(zip(("v95", "v102", "v94", "v101"), ("p.1", "p.2", "re", "im"), strict=True)),
            )
        return _msl_expression(
            program,
            r"float const v25 = .*;",
            r"^\*v18 = (v\d+);$",
            {"v19": "l", "v24": "r"},
        )
    if pauli:
        regs = (
            ("%r35", "%r34", "%r29", "%r30")
            if key.endswith("64")
            else ("%r37", "%r36", "%r31", "%r32")
        )
        return _ptx_expression(
            program,
            r"(neg|mul\.rn|fma\.rn)\.f32\s+.*;",
            dict(zip(regs, ("p.1", "p.2", "re", "im"), strict=True)),
        )
    regs = ("%r7", "%r8") if key.endswith("64") else ("%r14", "%r15")
    return _ptx_expression(program, r"add\.f32\s+.*;", dict(zip(regs, ("l", "r"), strict=True)))


def _binary(op: str, x: str, y: str) -> str:
    return f"({x} {op} {y})"


def _bind(names: str, body: str) -> str:
    # A live mutant may stop using an input; it should fail its theorem,
    # not the unused-variable linter.
    return " ".join(
        name if re.search(rf"\b{name}\b", body) else "_" + name for name in names.split()
    )


def _msl_wires(key: str, program: str) -> list[str]:
    if key.startswith("pauli"):
        bases = {"v1": "a", "v5": "b", "v9": "c"}
        values = {"v147": "i", "v117": "d", "v86": "mask"}
        required = {"v87", "v88", "v89"}
    elif key.startswith("pairwise"):
        bases = {"v1": "a"}
        values = {"v60": "i", "v34": "d"}
        required = {"v12"}
    else:
        bases = {"v1": "a", "v5": "b"}
        values = {"v3": "0", "v28": "i"}
        required = set()
    for dst, lhs, op, rhs in re.findall(
        r"uint(?:32|64)_t const (v\d+) = (v\d+) ([+*^]) (v\d+);", program
    ):
        if dst in required:
            values[dst] = _binary("^^^" if op == "^" else op, values[lhs], values[rhs])
    pointers = {
        ptr: _binary("+", bases[plane], values[index])
        for ptr, plane, index in re.findall(
            r"device float [^&;]* (v\d+) = &(v\d+)\[(v\d+)\];", program
        )
    }
    loaded = re.findall(r"^float const v\d+ = \*(v\d+);$", program, re.MULTILINE)
    # The first two pointer reads (or single scalar read) are global, not
    # private phase temporaries. The last store is the global output pointer.
    readbacks = [pointers[p] for p in loaded if p in pointers]
    writes = re.findall(r"^\*(v\d+) = v\d+;$", program, re.MULTILINE)
    (store,) = [pointers[p] for p in writes if p in pointers]
    return [*readbacks, store]


def _ptx_wires(key: str, program: str) -> list[str]:
    wide = key.endswith("64")
    if key.startswith("pauli"):
        seed = (
            "%rd2:i %rd3:d %rd19:mask %rd4:a %rd5:b %rd6:c"
            if wide
            else "%r1:i %r3:d %r2:mask %rd1:i %rd2:a %rd3:b %rd4:c"
        )
        selected = (
            "%rd20 %rd21 %rd22 %rd23 %rd24 %rd25 %rd26"
            if wide
            else ("%r29 %r30 %rd5 %rd6 %rd7 %rd8 %rd9")
        )
    elif key.startswith("pairwise"):
        seed = "%rd1:i %rd2:d %rd5:a" if wide else "%r1:i %r2:d %rd3:a"
        selected = "%rd15 %rd16 %rd17 %rd3 %rd4" if wide else "%r13 %rd4 %rd5 %rd1 %rd2"
    else:
        seed = "%rd12:i %rd1:a %rd2:b" if wide else "%r11:i %rd1:a %rd2:b"
        selected = "%rd13 %rd14" if wide else "%rd3 %rd4"
    values = dict(token.split(":") for token in seed.split())
    active = program[: program.index("st.global.b32")]
    if key.startswith("pauli"):
        active = active[active.rindex("\n$L") :]
    else:
        active = active[active.index(" bra ") + 1 :]
    for mnemonic, dst, args in re.findall(
        r"^\s*([a-z.0-9]+)\s+(%rd?\d+), ([^;\n]+);$", active, re.MULTILINE
    ):
        if dst not in selected.split():
            continue
        if mnemonic.startswith(("ld.", "st.")):
            continue
        operands = args.split(", ")
        parts = [x if x.isdecimal() else values[x] for x in operands]
        match mnemonic.split(".")[0]:
            case "xor" | "add" | "mul" as op:
                values[dst] = _binary({"xor": "^^^", "add": "+", "mul": "*"}[op], *parts)
            case "mad":
                values[dst] = _binary("+", _binary("*", *parts[:2]), parts[2])
            case "shl":
                values[dst] = _binary("*", parts[0], f"(2^{parts[1]})")
            case _:
                raise ValueError(f"unexpected integer operation in {key}: {mnemonic}")
    loads = re.findall(r"ld\.global(?:\.nc)?\.b32\s+%r\d+, \[(%rd\d+)\];", active)
    (store,) = re.findall(r"st\.global\.b32\s+\[(%rd\d+)\]", program)
    return [values[p] for p in (*loads, store)]


def _wire_model(key: str, program: str) -> list[str]:
    msl = "-msl" in key
    actual = _msl_wires(key, program) if msl else _ptx_wires(key, program)
    size = 1 if msl else 4
    name = key.replace("-", "_")
    if key.startswith("pauli"):
        args = "d i mask a b c"
        cell = "(i*d+(i ^^^ mask))"
        expected = [f"a + {size}*{cell}", f"b + {size}*{cell}", f"c + {size}*i"]
    elif key.startswith("pairwise"):
        args = "d i a"
        expected = [f"a + {size}*i", f"a + {size}*(i+d)", f"a + {size}*i"]
    else:
        args = "i a b"
        expected = ["a", f"b + {size}*i"]
    return [
        f"def {name}_wire ({_bind(args, ' '.join(actual))} : Nat) := ({', '.join(actual)})",
        f"theorem {name}_addresses ({args} : Nat) :",
        f"  {name}_wire {args} = ({', '.join(expected)}) := by",
        f"  grind [{name}_wire, Nat.xor_comm, Nat.mul_comm]",
    ]


def _write_models(programs: dict[str, str], output: Path, *, composition: bool) -> None:
    lines = [
        "import GpuDensityObservable",
        "namespace DensityObservableCapture",
        "open GpuDensityObservable",
        "structure Arithmetic where",
        "  neg : Rat → Rat",
        "  mul : Rat → Rat → Rat",
        "  rn : Rat → Rat → Rat",
        "  fma : Rat → Rat → Rat → Rat",
        "  add : Rat → Rat → Rat",
        "def exact : Arithmetic := ⟨(-·), (·*·), (·*·), (fun a b c => a*b+c), (·+·)⟩",
    ]
    for key, program in sorted(programs.items()):
        lines += _wire_model(key, program)
        if key.startswith("scalar"):
            continue
        name = key.replace("-", "_")
        # Compile the actual effect; the exact embedding does not identify
        # the two rounded CUDA operations with a product-plus-add at runtime.
        expr = _values(key, program)
        if key.startswith("pauli"):
            size = 1 if "-msl" in key else 4
            lines += [
                f"def {name} (f : Arithmetic) (p : C) ({_bind('re im', expr)} : Rat) := {expr}",
                f"theorem {name}_exact (p : C) (re im : Rat) :",
                f"  {name} exact p re im = realProduct p (re, im) := by",
                f"  unfold {name} exact realProduct; ring",
            ]
            if composition:
                lines += [
                    f"theorem {name}_trace (n mask : Nat) (rho : Nat → Nat → C)",
                    "    (phase : Nat → C) (re im : Nat → Rat)",
                    "    (valid : ∀ i < 2^n, i ^^^ mask < 2^n)",
                    "    (wire : ∀ i < 2^n,",
                    f"      (re ({size}*(i*(2^n)+(i ^^^ mask))), "
                    f"im ({size}*(i*(2^n)+(i ^^^ mask)))) =",
                    "        rho i (i ^^^ mask)) :",
                    "    exactReduce n (fun i =>",
                    f"      let p := {name}_wire (2^n) i mask 0 0 0",
                    f"      {name} exact (phase i) (re p.1) (im p.2.1)) =",
                    "        rawTrace (2^n) rho (fun i => i ^^^ mask) phase := by",
                    "  apply linked_trace _ _ _ _ _ valid",
                    "  intro i hi",
                    f"  simp only [{name}_addresses, Nat.zero_add, {name}_exact, wire i hi]",
                    f"#print axioms {name}_trace",
                ]
        else:
            lines += [
                f"def {name} (f : Arithmetic) ({_bind('l r', expr)} : Rat) := {expr}",
                f"theorem {name}_exact (l r : Rat) : {name} exact l r = l+r := by",
                f"  unfold {name} exact; ring",
            ]
    lines.append("end DensityObservableCapture")
    output.write_text("\n".join(lines) + "\n")


def _capture_mutants(programs: dict[str, str], output: Path) -> int:
    replacements = {
        "pauli-msl32": [("fma(v95, v94, v150)", "fma(v95, v94, v103)")],
        "pauli-msl64": [
            ("v88 = v147 * v117;", "v88 = v87 * v117;"),
            ("v89 = v88 + v87;", "v89 = v88 + v147;"),
        ],
        "pairwise-msl32": [("v25 = v19 + v24;", "v25 = v19 + v19;")],
        "pauli-ptx64": [("%r35, %r29, %r32;", "%r35, %r30, %r32;")],
        "pairwise-ptx32": [("%r15, [%rd1];", "%r15, [%rd2];")],
        "pairwise-physical": [("%r16, %r14, %r15;", "%r16, %r14, %r14;")],
        "scalar-ptx32": [("st.global.b32 \t[%rd4]", "st.global.b32 \t[%rd2]")],
    }
    chosen = {}
    for key, edits in replacements.items():
        if key in programs:
            program = programs[key]
            for old, new in edits:
                program = replace_once(program, old, new)
            chosen[key] = program
    _write_models(chosen, output, composition=False)
    return len(chosen)


if __name__ == "__main__":
    root, emitted, out = map(Path, sys.argv[1:4])
    _check_source(root)
    kernels = _emissions(emitted, historical=False)
    if len(sys.argv) == 5:
        kernels |= _emissions(Path(sys.argv[4]), historical=True)
    _write_models(kernels, out / "DensityObservableCapture.lean", composition=True)
    print(_capture_mutants(kernels, out / "WrongDensityObservableCapture.lean"))
