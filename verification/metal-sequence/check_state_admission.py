"""Reuse the normal CUDA route projection and check the state-only handoff."""

import sys
from pathlib import Path

from lower_entry import METAL, SIM, check_plan, check_read, ordered
from lower_gpu_density import extract

CUDA = Path(__file__).resolve().parent.parent / "cuda-schedule-source"
sys.path.insert(0, str(CUDA))
from check_raw_resource import _check_route, _projection  # noqa: E402

_check_route()
metal = (METAL / "execution.rs").read_text()
check_plan((SIM / "plan.rs").read_text(), metal, (METAL / "resource.rs").read_text())
check_read(metal)
runtime = SIM / "runtime/cuda"
execution = (runtime / "execution.rs").read_text()
resource = (runtime / "resource.rs").read_text()
kernels = (runtime / "kernels.rs").read_text()
ordered(
    extract(execution, "preflight_f32_request"),
    "request.n_qubits == 0",
    "usize::BITS",
    "request.real.len() != len || request.imag.len() != len",
    'validate_components(request.real, request.imag, "cuda f32 input statevector")?',
    "validate_f32_gates(request.n_qubits, request.gates)?",
)
ordered(
    extract(execution, "validate_components"),
    "real.iter().chain(imag).any(|value| !value.is_finite())",
    "cuda_f32_norm_accepted(real.iter().chain(imag).copied())",
)
ordered(
    extract(execution, "validate_f32_gates"), "for gate in gates", "preflight_gate(n_qubits,gate)?"
)
ordered(
    extract(execution, "preflight_gate"),
    "validate_gate_parameters(gate)?",
    "validate_distinct_targets(n_qubits,targets)?",
    "unitary.validate_f32_execution_coefficients()",
)
ordered(
    extract(execution, "execute_to_device"),
    "resource::catch_resource_stage(resource::state_buffers_bytes(len)?,",
    "initialize_from_parts(",
    "resource::catch_resource_stage(resource::state_buffers_bytes(len)?,",
    "allocate_empty(&context, len)",
    "run.target_matrices()",
    "barrier.gate()",
    "for gate in request.gates",
    "&mut buffers,len,gate,&mut scratch)",
)
ordered(extract(resource, "state_buffers_bytes"), "checked_device_bytes(", "len.checked_mul(2)")
ordered(
    extract(resource, "catch_resource_stage"),
    "Ok(Err(detail))",
    "ResourceAllocationFailed{requested_bytes,",
    "Err(_)",
    "ResourceAllocationFailed{requested_bytes,",
)
ordered(
    extract(resource, "upload_f32"),
    "f32_bytes(values)?",
    "create_from_slice(&bytes)",
    "ensure_buffer_registered(context,handle.clone())?",
)
ordered(
    extract(resource.split("\n}\n\npub(super) fn allocate_empty")[0], "allocate_empty"),
    "let real=context.client().empty(bytes)",
    "let imag=context.client().empty(bytes)",
    "ensure_buffer_registered(context,real.clone())?",
    "ensure_buffer_registered(context,imag.clone())?",
)
ordered(
    extract(kernels, "execute_prepared_gate"),
    "execute_prepared_gate_with_offset(context,buffers,len,gate,0,scratch)",
)
# The normal fused path bypasses execute_prepared_gate.
ordered(
    extract(execution, "execute_to_device"),
    "for target_matrix in run.target_matrices()",
    "kernels::launch_single_qubit(&context,&buffers,len,target_matrix.target,target_matrix.matrix,)",
)
entries = "r00,i00,r01,i01,r10,i10,r11,i11"
ordered(
    extract(kernels, "launch_single_qubit"),
    "let pair_count=len/2;",
    "let stride=1usize<<target;",
    "let (stride_low,stride_high)=logical_lanes(stride);",
    f"let [{entries}]=matrix.kernel_entries();",
    "apply_single_qubit_kernel::launch_unchecked::<f32>(",
    "BufferArg::from_raw_parts(buffers.real.clone(),len),",
    "BufferArg::from_raw_parts(buffers.imag.clone(),len),",
    f"stride_low,stride_high,pair_count,{entries},",
)
ordered(
    extract(kernels, "launch_unitary"),
    "apply_unitary_kernel::launch_unchecked::<f32>(",
    *(
        f"BufferArg::from_raw_parts({name}.clone(),len),"
        for name in ("buffers.real", "buffers.imag", "scratch.real", "scratch.imag")
    ),
    *(
        f"BufferArg::from_raw_parts(resources.{name}.clone(),resources.{size}),"
        for name, size in (
            ("matrix_re", "matrix_elements"),
            ("matrix_im", "matrix_elements"),
            ("masks_low", "arity"),
            ("masks_high", "arity"),
        )
    ),
    "len,resources.arity,resources.dim,",
    "std::mem::swap(&mut buffers.real,&mut scratch.real);",
    "std::mem::swap(&mut buffers.imag,&mut scratch.imag);",
)

source = _projection(extract(execution, "preflight_device_allocations")).split(
    "def sourcePageCodes"
)[0]
route = (CUDA / "RawResource.lean").read_text().split("-- The public code/category")[0]
print(
    route.replace("namespace CudaRawResource", "namespace StateCuda").replace(
        "-- ACTUAL_CUDA_RESOURCE", source
    )
)
print("end StateCuda")
