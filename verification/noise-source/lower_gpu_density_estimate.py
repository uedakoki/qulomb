# ruff: noqa: RUF001  # Lean product types use the multiplication symbol.
"""Project the accepted estimator, scalar writes and readback roles before custody."""

import ast
import re
import sys
from pathlib import Path

from check_cpu_trace_source import check_estimator_result
from lower_density_factory import NATIVE, PY, REQUEST, _fn
from lower_density_observable import CORE, _check_source
from lower_gpu_density import extract, squash


def ordered(source: str, *parts: str) -> None:
    """Require each statement in order within the selected function."""
    body = squash(source)
    for part in parts:
        _, found, body = body.partition(squash(part))
        if not found:
            raise ValueError(f"missing estimator operation: {part}")


def check_pauli_action(root: Path) -> None:
    """Match the shared mask builder and contribution kernel on distinct targets."""
    sim = root / CORE / "simulator"
    ordered(
        extract((sim / "runtime/pauli.rs").read_text(), "pauli_masks"),
        "let mut flip_mask=0u64;let mut parity_mask=0u64;let mut y_count=0usize;",
        "for &(pauli,qubit) in term {",
        "let bit=logical_qubit_mask(qubit)?;",
        "match pauli {Pauli::X=>flip_mask|=bit,Pauli::Y=>{flip_mask|=bit;"
        "parity_mask|=bit;y_count+=1;}Pauli::Z=>parity_mask|=bit,}}"
        "Ok((flip_mask,parity_mask,y_count%4))",
    )
    ordered(
        extract(
            (root / CORE / "kernels/density.rs").read_text(), "density_pauli_contributions_kernel"
        ),
        "let y_phase=y_count_mod_four%4usize;",
        "if y_phase==0usize{phase_re=sign;}else if y_phase==1usize{phase_im=sign;}"
        "else if y_phase==2usize{phase_re=-sign;}else{phase_im=-sign;}",
        "let column=index^flip_mask;let matrix_index=index*len+column;"
        "contributions[index]=phase_re*rho_re[matrix_index]-phase_im*rho_im[matrix_index];",
    )


def project(root: Path) -> str:
    """Lower only this AST and these two f32 host grammars."""
    estimator = _fn((root / PY).read_text(), "estimator")
    ordered(
        ast.unparse(estimator),
        "terms = tuple((tuple(((pauli, qubit) for pauli, qubit in term if pauli != 'I')) "
        "for term, _ in converted_operator.terms if any((pauli != 'I' for pauli, _ in term))))",
        "_, expectations, trace, _ = _density_request(",
        "probabilities=False, pauli_terms=terms)",
        "expectation_iter = iter(expectations)",
        "value = sum((coefficient * (complex(trace) if all((pauli == 'I' for pauli, _ in term)) "
        "else complex(next(expectation_iter))) for term, coefficient in converted_operator.terms), "
        "start=0.0 + 0j)",
        "return ExactEstimate(value=complex(value), error=0.0)",
    )
    ordered(
        extract((root / REQUEST).read_text(), "parse_pauli_terms"),
        "terms.into_iter().map(|term| { term.into_iter().map(|(pauli, qubit)|",
        '"X" => Pauli::X, "Y" => Pauli::Y, "Z" => Pauli::Z,',
        "Ok((pauli, qubit))",
    )
    ordered(
        extract((root / NATIVE).read_text(), "run"),
        "let terms = request::parse_pauli_terms(pauli_terms).map_err(to_py_err)?;",
        "else { DensityOutputRequest::PauliExpectations(&terms) };",
        "let (trace, output_probabilities, expectations) = result.into_parts();",
        "expectations, trace, ))",
    )
    sim = root / CORE / "simulator"
    metal = (sim / "metal/density.rs").read_text()
    cuda = (sim / "runtime/cuda/density.rs").read_text()
    check_pauli_action(root)
    ordered(
        extract((sim / "density.rs").read_text(), "output_parts"),
        "DensityOutputRequest::PauliExpectations(terms) => (false, Some(terms)),",
    )
    for host in (metal, cuda):
        if "runtime::pauli::pauli_masks," not in host or "fn pauli_masks(" in host:
            raise ValueError("expected the shared GPU Pauli mask builder")
    m = extract(metal, "run_density")
    c = extract(cuda, "run_cuda_density")
    for run in (m, c):
        ordered(
            run,
            "let (want_probabilities, expectation_terms) = output_parts(request.output);",
            "let expectation_count = expectation_terms.map_or(0, <[Vec<(Pauli, usize)>]>::len);",
            "apply_density_operations(",
            "request.channel_applications,",
            "for (index, term) in terms.iter().enumerate() {",
            "let (flip_mask, parity_mask, y_count_mod_four) = "
            "pauli_masks(request.circuit.n_qubits(), term)?;",
            "sync_client(",
        )
    planes = "launch_pauli_contributions(&client,&state_re,&state_im,&contribution_buffer,len,"
    copy = (
        "reduce_pairwise(&client,&contribution_buffer,len)?;launch_copy_scalar(&client,"
        "&contribution_buffer,&scalar_output,"
    )
    ordered(
        m,
        "let expectation_buffer_len = expectation_count.checked_add(1)",
        "&mut state_re, &mut state_im,",
        planes + "0,0,0,0,0,)?;",
        copy + "0,expectation_buffer_len,)?;",
        planes + "flip_mask as u32,",
        copy + "index+1,expectation_buffer_len,)?;",
        "sync_client(&client,&[&scalar_output])?;",
        "let scalar_bytes=read_buffer(&client,scalar_output)?;",
        "let scalar_values=checked_readback::<f32>(&scalar_bytes,expectation_buffer_len,",
        "let trace=f64::from(scalar_values[0]);",
        "for &value in &scalar_values[1..] { host_expectations.push(f64::from(value)); }",
        "DensityResult::from_parts(trace,probabilities,host_expectations,)",
    )
    ordered(
        extract(metal, "launch_copy_scalar"),
        "input.clone(),1",
        "output.clone(),output_len",
        "output_index,",
    )
    reduction = (
        "launch_pauli_reduction(&context,&state,&contribution,len,matrix_len,&scalar_output,"
    )
    ordered(
        c,
        "apply_density_operations(&context,&mut state,",
        "let scalar_count = expectation_count.checked_add(1)",
        reduction + "0,0,0,0,)?;",
        reduction + "index+1,flip_mask,parity_mask,y_count_mod_four,)?;",
        "execution::sync_client(&context,&[&scalar_output])?;",
        "let mut scalar_values=read_f32_as_f64(&context,&scalar_output,scalar_count,",
        "let trace=scalar_values.remove(",
        "if !trace.is_finite() { return Err(CoreError::BackendExecutionFailed(",
        "if scalar_values.iter().any(|value| !value.is_finite()) { return Err(",
        "DensityResult::from_parts(trace,probabilities,scalar_values,)",
    )
    ordered(
        extract(cuda, "launch_pauli_reduction"),
        "&state.real,&state.imag,contribution,",
        "launch_pairwise_sum(context,contribution,stride,len)",
        "launch_copy_expectation_scalar(context,contribution,scalar_output,output_index)",
    )
    (role,) = re.findall(r"lettrace=scalar_values\.remove\((0|expectation_count)\);", squash(c))
    index = {"0": "0", "expectation_count": "_count"}[role]
    return f"""import DensityFactory
namespace ActualGpuEstimate
inductive Lane where
  | metal | cuda
def device : Lane → DensityFactory.Device
  | .metal => .metal
  | .cuda => .cuda
def writes (terms : List T) : List (Option T × Nat) :=
  (none, 0) :: terms.zipIdx.map (fun (term,j) => (some term, j+1))
def split (lane : Lane) (_count : Nat) (xs : List A) : Option (A × List A) :=
  match lane with
  | .metal => xs[0]?.map (·, xs.drop 1)
  | .cuda => xs[{index}]?.map (·, xs.eraseIdx {index})
def guards : Lane → Bool
  | .metal => false
  | .cuda => true
end ActualGpuEstimate"""


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["--custody"]:
        check_estimator_result(root)
        _check_source(root)
    else:
        print(project(root))
