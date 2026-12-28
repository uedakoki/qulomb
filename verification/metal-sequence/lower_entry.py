"""Project named matrices and check the Qulomb Metal statevector call sites."""

import argparse
import json
import re
from pathlib import Path

from lower_gpu_density import extract, squash

CORE = Path(__file__).resolve().parents[2] / "crates/qulomb-core/src"
SIM = CORE / "simulator"
METAL = SIM / "metal"


def ordered(source: str, *pieces: str) -> None:
    """Require the operands and their lexical order in one extracted function."""
    rest = squash(source)
    for piece in pieces:
        _, sep, rest = rest.partition(squash(piece))
        if not sep:
            raise ValueError(f"missing or reordered Metal expression {piece}")


def scalar(term: str) -> str:
    """Translate one gate coefficient including the binary64 product."""
    if "*" in term:
        a, b = term.split("*")
        return f"r ({scalar(a)} * {scalar(b)})"
    if term.startswith("-"):
        return f"(-{scalar(term[1:])})"
    if term in {"0.0", "1.0", "0.5"}:
        return {"0.0": "0", "1.0": "1", "0.5": "(1/2)"}[term]
    if not re.fullmatch("[a-z][a-z_0-9]*", term):
        raise ValueError(term)
    return term


def plane(expr: str) -> list[str]:
    """Read the complete four-entry plane, including repeat syntax."""
    cells = ["0.0"] * 4 if expr == "0.0;4" else expr.rstrip(",").split(",")
    if len(cells) != 4:
        raise ValueError(expr)
    return [scalar(x) for x in cells]


def named(gate: str, planner: str) -> str:
    """Keep the Rust argument, angle and coefficient order in generated Lean."""
    code = squash(extract(gate, "single_qubit_matrix_f64"))
    ordered(code, "let h=std::f64::consts::FRAC_1_SQRT_2;", "match self{")
    ordered(extract(gate, "phase_product"), "(sin_a*cos_b+cos_a*sin_b,cos_a*cos_b-sin_a*sin_b)")
    ordered(
        extract(gate, "single_qubit_matrix"),
        "unitary.one_qubit_matrix()",
        "self.single_qubit_matrix_f64().map",
        "matrix.re.map(|value|value as f32)",
        "matrix.im.map(|value|value as f32)",
    )
    cases = re.findall(
        r"Self::(\w+)\{target,?([^}]*)\}=>\{?(.*?)Some\(\(\*target,SingleQubitMatrixF64\{re:\[([^]]+)\],im:\[([^]]+)\],\},\)\)",
        code,
    )
    if len(cases) != 18 or code.count("SingleQubitMatrixF64{") != len(cases):
        raise ValueError("changed named matrix inventory")
    eligible = squash(extract(planner, "diagonal_classification")).split(
        "=>DiagonalClassification::Eligible,", 1
    )[0]
    diagonals = set(re.findall(r"Gate::(\w+)\{", eligible))
    if diagonals != {"Z", "S", "Sdag", "T", "Tdag", "Rz", "U1", "GlobalPhase", "Cz"}:
        raise ValueError("changed diagonal gate inventory")
    types, rows, diag = [], [], []
    for name, args, pre, reals, imags in cases:
        args = args.rstrip(",").replace(",", " ")
        types.append(f"  | {name}" + (f" ({args} : Rat)" if args else ""))
        rows.append(f"  | .{name} {args} =>")
        if name in diagonals:
            diag.append(f"  | .{name} " + "_ " * len(args.split()) + "=> true")
        for let in pre.split(";"):
            if not let:
                continue
            if let == "lethalf=*angle*0.5":
                rows.append("    let half := r (angle / 2)")
            elif let == "let(sum_s,sum_c)=phase_product((phi_s,phi_c),(lambda_s,lambda_c))":
                rows.extend(
                    [
                        "    let sum_s := r (r (phi_s * lambda_c) + r (phi_c * lambda_s))",
                        "    let sum_c := r (r (phi_c * lambda_c) - r (phi_s * lambda_s))",
                    ]
                )
            else:
                match = re.fullmatch(r"let\((\w+),(\w+)\)=(.+)\.sin_cos\(\)", let)
                if not match:
                    raise ValueError(let)
                s, c, arg = match.groups()
                arg = {"(*angle*0.5)": "(r (angle / 2))", "(*theta*0.5)": "(r (theta / 2))"}.get(
                    arg, arg
                )
                rows.append(f"    let ({s},{c}) := trig {arg}")
        cells = [f"({a},{b})" for a, b in zip(plane(reals), plane(imags), strict=True)]
        rows.append("    cells " + " ".join(cells))
    return "\n".join(
        [
            "import MetalExecution",
            "namespace MetalEntry",
            "open FusedMetal",
            "inductive Named where",
            *types,
            "def eligible : Named → Bool",
            *diag,
            "  | _ => false",
            "def cells (a b c d : C) : Matrix := fun i j =>",
            "  if i then (if j then d else c) else (if j then b else a)",
            "def coefficients (r : Rat → Rat) (trig : Rat → C) (h : Rat) : Named → Matrix",
            *rows,
            "end MetalEntry",
            "",
        ]
    )


def check_gates(gate: str, planner: str, dispatch: str) -> None:
    """Check dispatch precedence and the storage used for diagonal selection."""
    test = "row==column||(re[row*dim+column]==T::default()&&im[row*dim+column]==T::default())"
    ordered(extract(planner, "strict_diagonal"), test)
    ordered(extract(gate, "strict_diagonal_parts"), test)
    ordered(
        extract(planner, "diagonal_classification"),
        "paulis.iter().all(|pauli|*pauli==Pauli::Z)",
        "strict_diagonal(&matrix.re,&matrix.im,2)",
        "unitary.is_strict_diagonal()",
        "unitary.targets().len()<=2",
        "DiagonalClassification::InventoryUnsupported",
    )
    ordered(
        extract(planner, "plan_next"),
        "match diagonal_classification(&gates",
        "capability.supports_diagonal_gate(&gates[start])",
        "PlannedOperation::DiagonalRun",
        "gates[start].single_qubit_matrix().is_none()",
        "order::span(",
        "gate.single_qubit_matrix().is_some()",
        "order::remember(&mut target_order,target)",
    )
    for width, name in enumerate(("one_qubit_matrix", "two_qubit_matrix"), 1):
        ordered(
            extract(gate.split("impl Gate {", 1)[0], name),
            f"self.payload.targets.len()!={width}",
            "ValidatedUnitaryMatrix::F32",
            "ValidatedUnitaryMatrix::F64",
            "re.as_slice()",
            ".map(|value|value as f32)",
            "im.as_slice()",
            ".map(|value|value as f32)",
        )
    ordered(
        extract(gate, "f32_execution_parts"),
        "Cow::Borrowed(re),Cow::Borrowed(im)",
        "narrow_unitary_plane(re)?",
        "narrow_unitary_plane(im)?",
    )
    ordered(extract(dispatch, "launch_gate"), "len,gate,0,unitary_scratch)")
    ordered(
        extract(dispatch, "launch_gate_with_offset"),
        "gate.single_qubit_matrix()",
        "offset_qubit(target,target_offset)?,matrix,",
        "gate.two_qubit_matrix()",
        "offset_qubit(targets[0],target_offset)?",
        "offset_qubit(targets[1],target_offset)?",
        "len,targets,matrix)",
        "Gate::Cnot",
        "launch_cnot(",
        "Gate::Cz",
        "launch_cz(",
        "Gate::Swap",
        "launch_swap(",
        "Gate::Toffoli",
        "launch_toffoli(",
        "Gate::GlobalPhase",
        "sin_cos_to_f32(*phi)",
        "len,0,SingleQubitMatrix{re:[cosine,0.0,0.0,cosine],im:[sine,0.0,0.0,sine],",
        "Gate::Pauli{",
        "targets.iter().zip(paulis)",
        "offset_qubit(target,target_offset)?,matrix,",
        "Gate::MultiControlled",
        "controls_mask|=logical_qubit_mask(offset_qubit(control,target_offset)?)?",
        "controls_mask,offset_qubit(*target,target_offset)?,*matrix,",
        "Gate::PauliRotation",
        "len,targets,paulis,*angle,target_offset,",
        "Gate::UnitaryMatrix(unitary)=>launch_unitary_with_offset(",
    )
    ordered(
        extract(dispatch, "launch_unitary_with_offset"),
        "unitary.f32_execution_parts()?",
        "try_reserve_vec::<u32>(arity)?",
        "try_reserve_vec::<u32>(arity)?",
        "try_reserve_vec::<LogicalIndexLanes>(arity)?",
        "for &target in targets",
        "masks_low.push(mask as u32)",
        "masks_high.push((mask>>32)as u32)",
        "preflight_allocation(matrix_bytes,limits)?",
        "preflight_allocation(target_bytes,limits)?",
        "f32::as_bytes(&matrix_re)",
        "f32::as_bytes(&matrix_im)",
        "u32::as_bytes(&masks_low)",
        "u32::as_bytes(&masks_high)",
        "required_address_type(len.max(matrix_re.len()),&lanes)",
        "validate_address_type(",
        "gate_grid(client,len,address_type)",
    )


def check_largest_unitary(plan: str) -> None:
    """Check the arity threshold and the precision tie-break for scratch allocation."""
    ordered(
        extract(plan, "largest_unitary"),
        "circuit.gates().iter().filter_map(",
        "Gate::UnitaryMatrix(unitary) if unitary.targets().len() >= generic_arity => Some((",
        "unitary.targets().len(),",
        "unitary.precision() == MatrixPrecision::F64,",
        "_ => None,",
        ".max()",
    )


def check_plan(plan: str, execution: str, resource: str) -> None:
    """The public path has no additional device allocations."""
    check_largest_unitary(plan)
    ordered(
        extract(plan, "build"),
        "MetalF32DiagonalCapability",
        "diagonal_gate_count",
        "checked_mul(7)",
        "checked_mul(4)",
        "run.target_matrices().len()>=2",
        "PlanBackend::MetalDirect|PlanBackend::MetalFused(_)=>3",
        "let largest = largest_unitary(&circuit, generic_arity);",
        "if let Some((arity, convert)) = largest {",
        "unitary_plane_bytes(arity)?",
        "checked_mul(size_of::<u32>())",
    )
    ordered(
        extract(plan, "new_with_readback_and_output_phase_and_fusion"),
        "circuit.validate()?",
        "state_len(circuit.n_qubits())?",
        "ValidatedInitialState::validate(options,backend,len)?",
        "validate_gate_capabilities(circuit,backend)?",
        "circuit.host_plan(host_key)?",
        "UnitaryScratchReal(state_bytes)",
        "UnitaryScratchImaginary(state_bytes)",
        "UnitaryMatrixReal(unitary_matrix_bytes)",
        "UnitaryMatrixImaginary(unitary_matrix_bytes)",
        "UnitaryTargetMasksLow(unitary_target_bytes)",
        "UnitaryTargetMasksHigh(unitary_target_bytes)",
        "StateReal(state_bytes)",
        "StateImaginary(state_bytes)",
        "if fused_scratch_bytes!=0",
        "FusedScratchReal(fused_scratch_bytes,",
        "FusedScratchImaginary(fused_scratch_bytes,",
        "device_allocations.extend(unitary_device_allocations)",
        "if diagonal_gate_count!=0",
        "DiagonalDescriptors(diagonal_descriptor_bytes,",
        "DiagonalPhaseReal(diagonal_phase_bytes,",
        "DiagonalPhaseImaginary(diagonal_phase_bytes,",
    )
    ordered(
        extract(execution, "execute_to_device_with_fusion_and_extra"),
        "ExecutionPlan::new_with_readback(circuit,options,"
        "if gate_fusion{PlanBackendKind::MetalFused}else{PlanBackendKind::MetalDirect}",
        "extra_allocations,readback,",
        "execute_plan_to_device(&plan)",
    )
    ordered(
        extract(execution, "execute_plan_to_device_with_lifecycle_and_allocation"),
        "state_len(circuit.n_qubits())?",
        "metal_client()?",
        "required_address_type(len,&[logical_usize_lanes(len-1)])",
        "validate_address_type(&client,state_address_type)?",
        "resource_limits(&client)?",
        "preflight_execution_buffers(plan,len,limits)?",
        "plan.initial_state().materialize(len,options.precision)?",
        "let StateVectorParts::F32{re:state_re,im:state_im,}=state.parts()",
        "let mut re_handle=create_buffer(&client,f32::as_bytes(state_re))?;",
        "let mut im_handle=create_buffer(&client,f32::as_bytes(state_im))?;",
        "FusedScratchReal",
        "FusedScratchImaginary",
        "create_empty_buffer(&client,re_bytes)?",
        "create_empty_buffer(&client,im_bytes)?",
        "UnitaryScratchReal",
        "UnitaryScratchImaginary",
        "create_empty_buffer(&client,re_bytes)?",
        "create_empty_buffer(&client,im_bytes)?",
        "build_diagonal_payload(&client,operations)?",
        "let mut remaining = operations.as_slice();",
        "while let Some((operation, tail)) = remaining.split_first()",
        "if let Some(run) = rotation_run(remaining, len)",
        "launch_rotation_run(&client, &re_handle, &im_handle, len, &run)?;",
        "remaining = &remaining[run.count..];",
        "continue;",
        "remaining = tail;",
        "match operation",
        "launch_cost_bounded_single_qubit_run(",
        "launch_diagonal_run(",
        "diagonal_gate_offset",
        "PlanBackend::MetalDirect",
        "for gate in circuit.gates()",
        "launch_gate(",
    )
    ordered(
        extract(resource, "preflight_execution_buffers"),
        "for member in plan.device_allocations(){preflight_allocation(member.bytes(),limits)?;}",
    )
    ordered(
        extract(resource, "preflight_allocation"),
        "limits.alignment_bytes==0",
        "checked_aligned_bytes(",
        "aligned_bytes>limits.max_allocation_bytes",
        "requested_bytes:aligned_bytes,limit_bytes:limits.max_allocation_bytes",
    )
    ordered(
        extract(resource, "checked_aligned_bytes"),
        "alignment<=1",
        "bytes%alignment",
        "remainder==0",
        "checked_add(alignment-remainder)",
    )
    ordered(
        extract(resource, "required_address_type"),
        "array_len>u32::MAX as usize||lanes.iter().any(|lane|lane.high!=0)",
        "AddressType::U64",
        "AddressType::U32",
    )


def check_read(execution: str) -> None:
    """Keep the two fetches before either validation and both copies after them."""
    fence = "sync_client(&execution.client,&[&execution.re_handle,&execution.im_handle],)?;"
    ordered(
        extract(execution, "run_no_readback_with_options"),
        "PlanReadback::NoReadback)?;",
        fence,
        "Ok(())",
    )
    ordered(
        extract(execution, "run_with_options_and_metrics_inner"),
        "PlanReadback::StateVector)?;",
        fence,
        "let re=read_buffer(&execution.client,execution.re_handle)?;",
        "let im=read_buffer(&execution.client,execution.im_handle)?;",
        'let re=checked_readback::<f32>(&re,execution.len,"statevector real")?;',
        'let im=checked_readback::<f32>(&im,execution.len,"statevector imaginary")?;',
        "let mut state=execution.state;",
        "let StateVectorPartsMut::F32{re:state_re,im:state_im,}=state.parts_mut()",
        "state_re.copy_from_slice(re);state_im.copy_from_slice(im);Ok(MetalRunResult{state,",
    )
    ordered(
        extract((METAL / "readback.rs").read_text(), "checked_readback"),
        "expected_elements.checked_mul(std::mem::size_of::<T>())",
        "bytes.len()!=expected_bytes",
        "(bytes.as_ptr() as usize)%std::mem::align_of::<T>()!=0",
        "T::from_bytes(bytes)",
        "values.len()!=expected_elements",
        "Ok(values)",
    )
    ordered(
        extract((METAL / "device.rs").read_text(), "sync_client"),
        "client.sync_buffers(outputs.iter().copied())",
    )
    ordered(extract((METAL / "resource.rs").read_text(), "read_buffer"), "client.read_one(handle)")


def launch_errors(dispatch: str) -> str:
    """Use the exact launch panic string for the selected Qulomb kernel."""
    errors = []
    for name in re.findall(r"fn (launch_\w+)\(", dispatch):
        body = extract(dispatch, name)
        if "launch_kernel(" not in body:
            continue
        (kernel,) = re.findall(r"(apply_\w+_kernel)::launch_unchecked", body)
        (message,) = re.findall(r'launch_kernel\(\s*"([^"]+)"', body)
        errors.append(f'  | "metal/{name}/{kernel}" => {json.dumps(message)}')
    if len(errors) != 11:
        raise ValueError("changed Metal kernel inventory")
    return "\n".join(
        [
            "namespace MetalEntry",
            "def launchError : String → String",
            *errors,
            '  | _ => ""',
            "end MetalEntry",
            "",
        ]
    )


def main() -> None:
    """Bind the emitted coefficient expressions to the checked public route."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrong-rx", action="store_true")
    args = parser.parse_args()
    gate = (CORE / "gate.rs").read_text()
    if args.wrong_rx:
        original = "im: [0.0, -s, -s, 0.0]"
        if gate.count(original) != 1:
            raise ValueError("expected one Rx arm")
        gate = gate.replace(original, "im: [0.0, s, -s, 0.0]")
    planner = (SIM / "fusion/planner.rs").read_text()
    execution = (METAL / "execution.rs").read_text()
    check_gates(gate, planner, (METAL / "dispatch.rs").read_text())
    check_plan((SIM / "plan.rs").read_text(), execution, (METAL / "resource.rs").read_text())
    check_read(execution)
    for wrapper, flag in (
        ("run_with_options_and_metrics", "true"),
        ("run_unfused_with_options_and_metrics", "false"),
    ):
        ordered(
            extract(execution, wrapper),
            f"run_with_options_and_metrics_inner(circuit,options,{flag})",
        )
    states = (CORE / "statevector.rs").read_text()
    ordered(
        extract(states, "try_zero_with_validated_len"), "try_zeroed_vec::<f32>(len)?", "re[0]=1.0;"
    )
    ordered(extract(states, "try_basis_with_validated_len"), "re[0]=0.0;", "re[index]=1.0;")
    ordered(
        extract(states, "try_from_validated_f32_parts"),
        "re:try_copy_vec(re)?",
        "im:try_copy_vec(im)?",
    )
    ordered(
        extract((SIM / "plan.rs").read_text(), "validate_gate_capabilities"),
        "Gate::Measurement",
        "unitary.validate_f32_execution_coefficients()?",
    )
    ordered(
        extract(gate, "validate_f32_execution_coefficients"),
        "self.f64_parts()",
        "re.iter().chain(im)",
        "checked_unitary_coefficient(value)?",
    )
    ordered(extract(gate, "checked_unitary_coefficient"), "value as f32", "!narrowed.is_finite()")
    ordered(
        extract((METAL / "dispatch.rs").read_text(), "build_diagonal_payload"),
        "try_reserve_vec::<u32>(descriptor_len)?",
        "try_reserve_vec::<f32>(phase_len)?",
        "try_reserve_vec::<f32>(phase_len)?",
        "for operation in operations",
        "for gate in run.gates()",
        "encode_diagonal_gate(gate,&mut descriptors,&mut phase_re,&mut phase_im)?",
        "u32::as_bytes(&descriptors)",
        "f32::as_bytes(&phase_re)",
        "f32::as_bytes(&phase_im)",
    )
    ordered(
        extract((CORE / "kernels/diagonal.rs").read_text(), "encode_diagonal_gate"),
        "descriptors.extend_from_slice(&[kind,",
        "selector0 as u32,",
        "(selector0>>32)as u32,",
        "selector1 as u32,",
        "(selector1>>32)as u32,",
        "condition as u32,",
        "(condition>>32)as u32,",
        "let convert=|value:f64|F::from(value).ok_or(",
        "for(re,im)in phases{phase_re.push(convert(re)?);phase_im.push(convert(im)?);}",
    )
    ordered(
        extract((CORE / "statevector.rs").read_text(), "from_u64"),
        "low:value as u32",
        "high:(value>>32)as u32",
    )
    ordered(
        extract((SIM / "runtime.rs").read_text(), "gate_grid"),
        "hardware.plane_size_max==0||hardware.plane_size_max>hardware.max_units_per_cube",
        "let dim=CubeDim::new(client,work);",
        "dim.x>x||dim.y>y||dim.z>z",
        "gate_axes(work,dim.num_elems(),hardware.max_cube_count)",
    )
    Path("NativeMetalEntry.lean").write_text(
        named(gate, planner) + launch_errors((METAL / "dispatch.rs").read_text())
    )


if __name__ == "__main__":
    main()
