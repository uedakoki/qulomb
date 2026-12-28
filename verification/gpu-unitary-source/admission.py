"""Bind the reviewed complex-matrix admission and compile the readback witnesses."""

import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

from check_host import _shared_host
from lower_gpu_density import extract, squash
from negative_gpu_density import replace_once
from quri_pauli import pauli_ids

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src/"
PY = "crates/qulomb-python/src/"
GATE = CORE + "gate.rs"
CUDA_MODULE = CORE + "simulator/runtime/cuda.rs"
CU = CORE + "simulator/runtime/cuda/execution.rs"
CUDA_KERNELS = CORE + "simulator/runtime/cuda/kernels.rs"
CUDA_RESOURCE = CORE + "simulator/runtime/cuda/resource.rs"
METAL = CORE + "simulator/metal/dispatch.rs"
RUNTIME = CORE + "simulator/runtime.rs"
SEAMS = {
    "python/qulomb/circuit.py": "unitary_matrix _matrix_precision _normalize_targets _append build",
    "python/qulomb_quri/convert.py": (
        "convert_circuit _convert_circuit _gate_name _append_concrete_gate "
        "_convert_direct_gate _read_and_validate_controls"
    ),
    GATE: (
        "ValidatedUnitary.new ValidatedUnitary.new_f64 validate_unitary_shape_and_targets "
        "checked_unitary_coefficient narrow_unitary_plane ValidatedUnitary.f64_parts "
        "ValidatedUnitary.validate_f32_execution_coefficients ValidatedUnitary.f32_execution_parts "
        "unitary_matrix unitary_matrix_f64 Gate.single_qubit_matrix "
        "ValidatedUnitary.one_qubit_matrix "
        "ValidatedUnitary.one_qubit_matrix_f64 ValidatedUnitary.two_qubit_matrix "
        "ValidatedUnitary.two_qubit_matrix_f64 Gate.two_qubit_matrix Gate.two_qubit_matrix_f64"
    ),
    CORE + "circuit.rs": "push validate_gate",
    CORE + "simulator/cpu/kernels.rs": "launch launch_two launch_unitary",
    CORE + "kernels/two_qubit.rs": "restore_logical_index apply_two_qubit_kernel",
    CORE + "simulator/dispatch.rs": "run_cuda run_cuda_f32",
    CORE + "simulator/metal/execution.rs": "run_with_options_and_metrics_inner",
    CORE + "statevector.rs": "try_from_validated_f32_parts",
    PY + "circuit.rs": "unitary_matrix unitary_matrix_f64 split_unitary_buffer",
    PY + "simulator/core.rs": "run_statevector",
    PY + "simulator/request.rs": "parse_device",
    "python/qulomb/simulator.py": "run _run_unfused _run_with_gate_fusion",
    PY + "error.rs": "to_py_err",
    CU: (
        "preflight_gate readback_state readback_statevector validate_normalized "
        "validate_components cuda_f32_norm_accepted within_amplitude_tolerance"
    ),
    CUDA_KERNELS: "execute_prepared_gate_with_offset launch_gate launch_unitary",
    CUDA_RESOURCE: "upload upload_f32 f32_bytes",
    METAL: "launch_unitary_with_offset",
    RUNTIME: "run_cuda_f32 catch_stage stage_error",
}
# Only these operands are lowered. The rest of each live Rust loop, including
# row/column stride, bounds, comparisons and distinct tolerances, is pinned.
GRAM_RE = r"acc_re \+= re\[lhs\] \* re\[rhs\] ([+-]) im\[lhs\] \* im\[rhs\];"
GRAM_IM = r"acc_im \+= re\[lhs\] \* im\[rhs\] ([+-]) im\[lhs\] \* re\[rhs\];"


def _named(source: str, path: str, name: str) -> str:
    if path.endswith(".py"):
        (node,) = (
            n
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        return ast.dump(node)
    if name.startswith("ValidatedUnitary."):
        source = source.split("impl ValidatedUnitary {", 1)[1].split("fn strict_diagonal_parts", 1)[
            0
        ]
        name = name.split(".")[1]
    if name.startswith("Gate."):
        source = source.split("impl Gate {", 1)[1]
        name = name.split(".")[1]
    return extract(source, name)


def _read(root: Path, path: str) -> str:
    return (root / path).read_bytes().decode("utf-8")


def _gram(root: Path, *, wrong_sign: bool) -> tuple[str, str, list[str]]:
    rust = _read(root, GATE)
    definitions: list[str] = []
    reviewed: list[str] = []
    actual = [extract(rust, f"validate_unitary_{precision}") for precision in ("f32", "f64")]
    if wrong_sign:
        actual[0] = replace_once(
            actual[0],
            "re[lhs] * im[rhs] - im[lhs] * re[rhs]",
            "re[lhs] * im[rhs] + im[lhs] * re[rhs]",
        )
    for bits, body in zip((32, 64), actual, strict=True):
        for role, expression, operands in (
            ("Re", GRAM_RE, ("a*x", "b*y")),
            ("Im", GRAM_IM, ("a*y", "b*x")),
        ):
            (sign,) = re.findall(expression, body)
            body, count = re.subn(expression, f"AUDITED_{role}", body)
            if count != 1:
                raise ValueError("missing live complex Gram update")
            definitions.append(
                f"def unitaryGram{role}{bits} (a b x y : Rat) : Rat := "
                f"{operands[0]} {sign} {operands[1]}"
            )
        compare = "tolerance" if bits == 32 else "ATOL + RTOL * expected"
        if f"if (acc_re - expected).abs() > {compare} || acc_im.abs() > ATOL {{" not in body:
            raise ValueError("changed finite Gram residual comparison")
        reviewed.append(body)
    return "\n".join(actual), "\n".join(definitions) + "\n", reviewed


def _generic_representation(root: Path) -> str:
    # Admit only the already pinned generic kernels and cast entry shapes.
    _shared_host(root)
    for path, name, fragments in (
        (
            GATE,
            "checked_unitary_coefficient",
            ("letnarrowed=valueasf32;if!narrowed.is_finite(){returnErr(", "}Ok(narrowed)"),
        ),
        (
            GATE,
            "narrow_unitary_plane",
            ("for&valueinvalues{narrowed.push(checked_unitary_coefficient(value)?);}Ok(narrowed)",),
        ),
        (
            GATE,
            "validate_f32_execution_coefficients",
            (
                "ifletSome((re,im))=self.f64_parts(){"
                "for&valueinre.iter().chain(im){checked_unitary_coefficient(value)?;}}Ok(())",
            ),
        ),
        (
            GATE,
            "f32_execution_parts",
            (
                "ValidatedUnitaryMatrix::F32{re,im}=>Ok((Cow::Borrowed(re),Cow::Borrowed(im)))",
                "ValidatedUnitaryMatrix::F64{re,im}=>Ok((Cow::Owned(narrow_unitary_plane(re)?),"
                "Cow::Owned(narrow_unitary_plane(im)?),))",
            ),
        ),
        (
            CU,
            "preflight_gate",
            (
                "validate_distinct_targets(n_qubits,targets)?;"
                "returnunitary.validate_f32_execution_coefficients();",
            ),
        ),
        (
            CUDA_KERNELS,
            "execute_prepared_gate_with_offset",
            (
                "let(matrix_re,matrix_im)=unitary.f32_execution_parts()?;"
                "Some(catch_resource_stage(unitary_resource_bytes(unitary.targets().len())?,"
                "||CudaUnitaryResources::upload(context,targets,&matrix_re,&matrix_im),)?)",
            ),
        ),
        (
            CUDA_RESOURCE,
            "upload",
            (
                "letmatrix_re=upload_f32(context,matrix_re)?;"
                "letmatrix_im=upload_f32(context,matrix_im)?;",
            ),
        ),
        (
            CUDA_KERNELS,
            "launch_unitary",
            (
                "BufferArg::from_raw_parts(resources.matrix_re.clone(),resources.matrix_elements),"
                "BufferArg::from_raw_parts(resources.matrix_im.clone(),resources.matrix_elements),",
            ),
        ),
        (
            METAL,
            "launch_unitary_with_offset",
            (
                "let(matrix_re,matrix_im)=unitary.f32_execution_parts()?;",
                "letmatrix_re_handle=create_buffer(client,f32::as_bytes(&matrix_re))?;"
                "letmatrix_im_handle=create_buffer(client,f32::as_bytes(&matrix_im))?;",
                "BufferArg::from_raw_parts(matrix_re_handle,matrix_re.len()),"
                "BufferArg::from_raw_parts(matrix_im_handle,matrix_im.len()),",
            ),
        ),
    ):
        body = squash(extract(_read(root, path), name))
        if any(body.count(fragment) != 1 for fragment in fragments):
            raise ValueError(f"changed ordered generic coefficient handoff: {path}:{name}")
    return """
def unitaryGramReject (real realLimit imaginary imaginaryLimit : Rat) : Prop :=
  Or (real > realLimit) (imaginary > imaginaryLimit)
inductive UnitaryBackend where | cpu32 | cpu64 | metal32 | cuda32
inductive UnitaryRepresentation where | same | widen | narrow
def unitaryGenericRepresentation (backend : UnitaryBackend) (f64 : Bool) :
    Option UnitaryRepresentation :=
  match backend, f64 with
  | .cpu32, false | .cpu64, true | .metal32, false | .cuda32, false => some .same
  | .cpu64, false => some .widen
  | .cpu32, true | .metal32, true | .cuda32, true => some .narrow
"""


def _two_target_slots(root: Path) -> str:
    """Both CPU precisions launch the same CubeCL quartet kernel."""
    body = extract(_read(root, CORE + "kernels/two_qubit.rs"), "apply_two_qubit_kernel")
    slots = re.findall(r"let i([0-3]) = (base(?: \| mask[01])*);", body)
    if [index for index, _ in slots] != list("0123"):
        raise ValueError("unexpected shared two-target index table")
    terms = [
        expr.replace("mask0", "(1 <<< a)").replace("mask1", "(1 <<< b)").replace(" | ", " ||| ")
        for _, expr in slots
    ]
    return "".join(
        f"def unitaryTwoSlots{bits} (base a b : Nat) : List Nat := [{', '.join(terms)}]\n"
        for bits in (32, 64)
    )


def _cuda_norm_constants(root: Path) -> list[tuple[str, str]]:
    declarations = [
        (match[1], match[0])
        for match in re.finditer(
            r"^const (BASELINE_[AR]TOL): f32 = [^;]+;", _read(root, CUDA_MODULE), re.M
        )
    ]
    if sorted(name for name, _ in declarations) != ["BASELINE_ATOL", "BASELINE_RTOL"]:
        raise ValueError("expected both actual CUDA norm tolerance declarations")
    return declarations


def _bindings(root: Path, gram: list[str]) -> str:
    pauli_ids(_read(root, "python/qulomb_quri/convert.py"))
    source = [
        (f"{path}:{name}", _named(_read(root, path), path, name))
        for path, names in SEAMS.items()
        for name in names.split()
    ]
    source.extend(
        (f"{GATE}:validate_unitary_f{i}", text) for i, text in zip((32, 64), gram, strict=True)
    )
    source.extend((f"{CUDA_MODULE}:{name}", text) for name, text in _cuda_norm_constants(root))
    return "".join(
        f"{hashlib.sha256(body.encode()).hexdigest()}  {name}\n" for name, body in source
    )


def _compile(root: Path, out: Path, gram: str, *, wrong_sign: bool) -> None:
    cuda = _read(root, CU)
    runtime = _read(root, RUNTIME)
    start = runtime.index("pub(crate) enum LifecycleStage")
    end = runtime.index("fn stage_error", start)
    # Keep the original enum/label definitions and their derive, excluding only cfg.
    stages = "\n".join(
        line
        for line in runtime[runtime.rindex("#[derive", 0, start) : end].splitlines()[:-1]
        if not line.startswith("#[cfg")
    )
    stages += "\n" + "\n".join(extract(runtime, n) for n in ("stage_error", "catch_stage"))
    constants = [declaration for _, declaration in _cuda_norm_constants(root)]
    norm = "\n".join(
        constants
        + [
            extract(cuda, n)
            for n in ("validate_components", "cuda_f32_norm_accepted", "within_amplitude_tolerance")
        ]
    )
    (invalid_input_display,) = re.findall(
        r"""(?m)^    #\[error\("([^"\n]*)"\)\]\n    InvalidInput\(&'static str\),$""",
        _read(root, CORE + "error.rs"),
    )
    template = replace_once(
        (HERE / "admission_probe.rs.in").read_text(),
        "@INVALID_INPUT_DISPLAY@",
        invalid_input_display,
    )
    for tag, body in (
        ("GRAM", extract(_read(root, GATE), "validate_unitary_shape_and_targets") + "\n" + gram),
        ("STAGES", stages),
        ("CUDA_NORM", norm),
        ("STATE_CHECK", extract(cuda, "validate_normalized")),
        ("READBACK", extract(cuda, "readback_state")),
    ):
        template = replace_once(template, f"@{tag}@", body)
    rust = out / ("wrong-gram.rs" if wrong_sign else "unitary-admission.rs")
    # Preserve the pub(super) scope of the extracted catch_stage.
    rust.write_text("mod probe {\n" + template + "\n}\n")
    binary = rust.with_suffix("")
    subprocess.run(
        ["rustc", "--edition", "2024", "--test", str(rust), "-o", str(binary)], check=True
    )
    run = subprocess.run([str(binary)], text=True, capture_output=True, check=False)
    rust.with_suffix(".log").write_text(run.stdout + run.stderr)
    if wrong_sign:
        if (
            run.returncode != 101
            or "complex_gram_and_validation_order ... FAILED" not in run.stdout
        ):
            raise ValueError("reversal accepted or rejected outside the actual complex Gram test")
    else:
        run.check_returncode()


def main(root: Path, out: Path) -> None:
    """Check the frozen source bindings and run real numeric/error leaves."""
    for wrong_sign in (False, True):
        rust, lean, reviewed = _gram(root, wrong_sign=wrong_sign)
        expected = (HERE / "admission-source.sha256").read_text()
        if _bindings(root, reviewed) != expected:
            raise ValueError("changed unitary admission/readback source")
        (out / ("WrongUnitaryGram.lean" if wrong_sign else "NativeUnitaryGram.lean")).write_text(
            "import Std\n" + lean + _two_target_slots(root) + _generic_representation(root)
        )
        _compile(root, out, rust, wrong_sign=wrong_sign)
    print("Actual Gram and CUDA host readback leaves passed; same-grammar sign negative failed")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
