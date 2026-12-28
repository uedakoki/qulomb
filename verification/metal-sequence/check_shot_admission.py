"""Check the typed gate boundary against Qulomb-owned shot launch sites."""

import re
import sys
from pathlib import Path

from lower_entry import CORE, METAL, SIM, named, ordered
from lower_gpu_density import extract, squash


def dispatch(text: str, cuda: bool) -> None:
    """Check each call in its own arm, including the CUDA controlled selector."""
    fn = "launch_gate" if cuda else "launch_gate_with_offset"
    body = squash(extract(text, fn))
    for kind, args in (
        ("Cnot", ["control", "target"]),
        ("Cz", ["control", "target"]),
        ("Swap", ["target1", "target2"]),
        ("Toffoli", ["control1", "control2", "target"]),
    ):
        arm = body.split(f"Gate::{kind}{{", 1)[1].split("Gate::", 1)[0]
        name = kind.lower()
        flag = ""
        if cuda and kind in ("Cnot", "Cz"):
            name = "controlled"
            flag = "true," if kind == "Cz" else "false,"
        prefix = "context,buffers," if cuda else "client,re_handle,im_handle,"
        pins = "".join(f"offset_qubit(*{q},target_offset)?," for q in args)
        ordered(arm, f"=>launch_{name}({prefix}len,{pins}{flag})")
    ordered(body, "gate.single_qubit_matrix()", "offset_qubit(target,target_offset)?,matrix,")
    ordered(
        body,
        "Gate::Pauli{",
        "targets.iter().zip(paulis)",
        "offset_qubit(target,target_offset)?,matrix,",
    )
    ordered(body, "Gate::PauliRotation{", "targets,paulis,*angle,target_offset,")
    if cuda:
        ordered(
            body,
            "gate.single_qubit_matrix()",
            "Gate::UnitaryMatrix(unitary)",
            "targets.len()<2",
            "resources.arity!=targets.len()",
            "resources.dim.checked_mul(resources.dim)!=Some(resources.matrix_elements)",
            "launch_unitary(context,buffers,len,scratch,resources)",
            "Gate::GlobalPhase",
            "launch_pauli_pair(context,buffers,len,0,",
        )
        ordered(
            extract(text, "multi_controlled_geometry"),
            "for &control in controls",
            "mask|=logical_qubit_mask(offset_qubit(control,offset)?)",
            "Ok((mask,offset_qubit(target,offset)?))",
        )
        ordered(
            body,
            "multi_controlled_geometry(controls,*target,target_offset)?",
            "launch_multi_controlled(context,buffers,len,controls_mask,target,*matrix)",
        )
    else:
        ordered(
            body,
            "Gate::GlobalPhase",
            "launch_single_qubit(client,re_handle,im_handle,len,0,",
            "Gate::MultiControlled",
            "controls_mask|=logical_qubit_mask(offset_qubit(control,target_offset)?)?",
            "controls_mask,offset_qubit(*target,target_offset)?,*matrix,",
        )


def check_unitary_width(kernels: str, metal: str) -> None:
    """Bind address selection to both the state and the coefficient planes."""
    ordered(
        extract(kernels, "launch_unitary"),
        "len.max(resources.matrix_elements)",
        "&resources.target_masks",
        "gate_grid(context.client(),len,address_type)",
    )
    ordered(
        extract(metal, "launch_unitary_with_offset"),
        "for &target in targets",
        "masks_low.push(mask as u32)",
        "masks_high.push((mask>>32)as u32)",
        "required_address_type(len.max(matrix_re.len()),&lanes)",
    )


def check(stock: Path) -> None:
    """Match the admission and call arguments to the checked gate inventory."""
    gate = (CORE / "gate.rs").read_text()
    circuit = (CORE / "circuit.rs").read_text()
    cuda = SIM / "runtime/cuda"
    execution = (cuda / "execution.rs").read_text()
    kernels = (cuda / "kernels.rs").read_text()
    metal = (METAL / "dispatch.rs").read_text()
    projected = named(gate, (SIM / "fusion/planner.rs").read_text())
    if not (stock / "NativeMetalEntry.lean").read_text().startswith(projected):
        raise ValueError("named gate types or coefficients differ from MetalEntry")
    names = set(re.findall(r"^  \| (\w+)", projected, re.M)) - {"_"}
    valid = squash(extract(circuit, "validate_gate"))
    extra = {
        "GlobalPhase",
        "Pauli",
        "PauliRotation",
        "MultiControlled",
        "Cnot",
        "Cz",
        "Swap",
        "Toffoli",
        "UnitaryMatrix",
        "Measurement",
    }
    if set(re.findall(r"Gate::(\w+)", valid)) != names | extra:
        raise ValueError("circuit gate inventory")
    ordered(
        valid,
        "controls.is_empty()",
        "controls[..index].contains(control)",
        "*control==*target",
        "validate_qubit(*control)?",
        "validate_qubit(*target)?",
        "validate_multi_controlled_matrix(matrix)",
        "if control==target",
        "if control==target",
        "if target1==target2",
        "if control1==control2||control1==target||control2==target",
        "for target in unitary.targets()",
        "validate_qubit(*target)?",
    )
    ordered(
        extract(circuit, "validate_pauli_targets"),
        "targets.is_empty()",
        "targets.len()!=paulis.len()",
        "targets[..index].contains(target)",
        "*target>=n_qubits",
    )
    ordered(
        extract(gate, "validate_unitary_shape_and_targets"),
        "targets.is_empty()",
        "targets[..index].contains(target)",
        "checked_shl(targets.len()as u32)",
        "dim.checked_mul(dim)",
        "re.len()!=expected_len||im.len()!=expected_len",
    )
    ordered(
        extract(gate, "validate_f32_execution_coefficients"),
        "self.f64_parts()",
        "re.iter().chain(im)",
        "checked_unitary_coefficient(value)?",
    )
    ordered(extract(gate, "checked_unitary_coefficient"), "value as f32", "!narrowed.is_finite()")
    ordered(
        extract((SIM / "plan.rs").read_text(), "validate_gate_capabilities"),
        "PlanBackendKind::MetalShots",
        "Gate::UnitaryMatrix(unitary)",
        "unitary.validate_f32_execution_coefficients()?",
    )
    ordered(
        extract(execution, "preflight_gate"),
        "validate_gate_parameters(gate)?",
        "Gate::UnitaryMatrix(unitary)",
        "validate_distinct_targets(n_qubits,targets)?",
        "unitary.validate_f32_execution_coefficients()",
        "gate.single_qubit_matrix()",
        "validate_target(n_qubits,target)?",
        "Gate::GlobalPhase{..}=>Ok(())",
        "targets.iter().try_for_each",
        "&[*control,*target]",
        "&[*control,*target]",
        "&[*target1,*target2]",
        "&[*control1,*control2,*target]",
        "for &control in controls",
        "validate_target(n_qubits,*target)",
    )
    ordered(
        extract(kernels, "execute_prepared_gate_with_offset"),
        "unitary.targets().len()<2",
        "unwrap_or_else(||unitary.targets())",
        "unitary.f32_execution_parts()?",
        "CudaUnitaryResources::upload(context,targets,&matrix_re,&matrix_im)",
    )
    check_unitary_width(kernels, metal)
    dispatch(metal, False)
    dispatch(kernels, True)
    # A different valid kernel call with the wrong controlled operation.
    bad = kernels.replace(
        "offset_qubit(*target, target_offset)?,\n            false,",
        "offset_qubit(*target, target_offset)?,\n            true,",
        1,
    )
    try:
        dispatch(bad, True)
    except ValueError as err:
        if "false," not in str(err):
            raise
    else:
        raise ValueError("accepted CZ in place of CNOT")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
