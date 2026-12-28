"""Check native temporary allocations and the error payloads used by ShotAdmission."""

from lower_entry import CORE, METAL, SIM, ordered
from lower_gpu_density import extract


def check() -> None:
    """Check only Qulomb's conversion, acquisition, and launch boundaries."""
    gate = (CORE / "gate.rs").read_text()
    state = (CORE / "statevector.rs").read_text()
    ordered(
        extract(state, "try_reserve_vec"),
        "len.checked_mul(std::mem::size_of::<T>())",
        "try_reserve_exact(len)",
        "CoreError::ResourceAllocationFailed{requested_bytes:bytes,",
    )
    ordered(
        extract(gate, "f32_execution_parts"),
        "Cow::Borrowed(re),Cow::Borrowed(im)",
        "narrow_unitary_plane(re)?",
        "narrow_unitary_plane(im)?",
    )
    ordered(
        extract(gate, "narrow_unitary_plane"),
        "try_reserve_vec(values.len())?",
        "checked_unitary_coefficient(value)?",
    )
    ordered(state, "struct LogicalIndexLanes{pub low:u32,pub high:u32,}")

    metal = (METAL / "dispatch.rs").read_text()
    mem = (METAL / "resource.rs").read_text()
    ordered(
        extract(metal, "launch_unitary_with_offset"),
        "unitary.f32_execution_parts()?",
        "masks_low=try_reserve_vec::<u32>(arity)?",
        "masks_high=try_reserve_vec::<u32>(arity)?",
        "lanes=try_reserve_vec::<LogicalIndexLanes>(arity)?",
        "checked_allocation_bytes(matrix_re.len(),std::mem::size_of::<f32>()",
        "checked_allocation_bytes(arity,std::mem::size_of::<u32>()",
        "resource_limits(client)?",
        "preflight_allocation(matrix_bytes,limits)?",
        "preflight_allocation(target_bytes,limits)?",
        "create_buffer(client,f32::as_bytes(&matrix_re))?",
        "create_buffer(client,f32::as_bytes(&matrix_im))?",
        "create_buffer(client,u32::as_bytes(&masks_low))?",
        "create_buffer(client,u32::as_bytes(&masks_high))?",
        "validate_address_type(client,address_type)?",
        "gate_grid(client,len,address_type)",
    )
    ordered(
        extract(metal, "launch_pauli_rotation"),
        "try_reserve_vec::<LogicalIndexLanes>(targets.len())?",
        "validate_address_type(",
    )
    ordered(
        extract(mem, "preflight_allocation"),
        "checked_aligned_bytes(",
        "aligned_bytes>limits.max_allocation_bytes",
        "CoreError::ResourceLimitExceeded{requested_bytes:aligned_bytes,limit_bytes:limits.max_allocation_bytes,",
    )
    ordered(
        extract(mem, "create_buffer"),
        "client.create_from_slice(bytes)",
        'Err(_)=>Err(backend_panic_error("metal buffer creation failed"))',
    )
    ordered(
        extract(mem, "validate_address_type"),
        "supports_address(address_type)",
        "CoreError::UnsupportedCapability(",
    )
    ordered(
        extract((SIM / "runtime/shots.rs").read_text(), "execute_batch"),
        "let state_len=layout.state_len;",
        "let len=shots.checked_mul(state_len).ok_or_else(size_error)?;",
        "for gate in gates",
        "backend.gate(&mut buffers.state,&mut buffers.scratch,len,gate)?;",
    )
    ordered(
        extract((METAL / "sampling.rs").read_text(), "gate"),
        "scratch.take().map(|s|UnitaryScratch{re:s.real,im:s.imag,})",
        "launch_unitary(self.client,&mut state.real,&mut state.imag,len,unitary,&mut spare,)?;",
        "*scratch=spare.map(|s|shots::State{real:s.re,imag:s.im,});",
    )
    ordered(
        extract(metal, "launch_unitary_with_offset"),
        "std::mem::swap(re_handle,&mut scratch.re)",
        "std::mem::swap(im_handle,&mut scratch.im)",
    )

    cuda = SIM / "runtime/cuda"
    resource = (cuda / "resource.rs").read_text()
    kernels = (cuda / "kernels.rs").read_text()
    ordered(
        extract((cuda / "execution.rs").read_text(), "gate"),
        "real:s.real.clone(),imag:s.imag.clone(),",
        "let mut active=buffers(state);",
        "let mut spare=scratch.as_ref().map(buffers);",
        "kernels::execute_prepared_gate(self.context,&mut active,len,gate,&mut spare)?;",
        "state.real=active.real;state.imag=active.imag;",
        "*scratch=spare.map(|s|shots::State{real:s.real,imag:s.imag,});",
    )
    ordered(
        extract(kernels, "launch_unitary"),
        "std::mem::swap(&mut buffers.real,&mut scratch.real)",
        "std::mem::swap(&mut buffers.imag,&mut scratch.imag)",
    )
    ordered(
        extract(kernels, "execute_prepared_gate_with_offset"),
        "unitary.targets().len()<2",
        "unitary.f32_execution_parts()?",
        "catch_resource_stage(unitary_resource_bytes(unitary.targets().len())?,",
        "CudaUnitaryResources::upload(context,targets,&matrix_re,&matrix_im)",
        'catch_stage("cuda",LifecycleStage::Launch',
    )
    ordered(
        extract(resource, "unitary_resource_allocation_bytes"),
        "dim.checked_mul(dim)",
        "checked_device_bytes(matrix_elements,",
        "checked_device_bytes(arity,",
        "Ok([matrix_bytes,matrix_bytes,mask_bytes,mask_bytes])",
    )
    ordered(extract(resource, "checked_device_bytes"), "checked_mul(std::mem::size_of::<f32>())")
    ordered(
        extract(resource, "unitary_resource_bytes"),
        "unitary_resource_allocation_bytes(arity)?",
        "try_fold(0usize",
        "total.checked_add(bytes)",
    )
    ordered(
        extract(resource, "catch_resource_stage"),
        "Ok(Err(detail))=>Err(CoreError::ResourceAllocationFailed{requested_bytes,",
        "Err(_)=>Err(CoreError::ResourceAllocationFailed{requested_bytes,",
    )
    ordered(
        extract(resource, "upload"),
        "target_masks.try_reserve_exact(arity)",
        "masks_low.try_reserve_exact(arity)",
        "masks_high.try_reserve_exact(arity)",
        "upload_f32(context,matrix_re)?",
        "upload_f32(context,matrix_im)?",
        "upload_u32(context,&masks_low)?",
        "upload_u32(context,&masks_high)?",
    )
    for kind in ("f32", "u32"):
        ordered(
            extract(resource, f"{kind}_bytes"),
            f"checked_mul(std::mem::size_of::<{kind}>())",
            "try_reserve_exact(byte_len)",
        )
        ordered(
            extract(resource, f"upload_{kind}"),
            f"{kind}_bytes(values)?",
            "create_from_slice(&bytes)",
            "ensure_buffer_registered(context,handle.clone())?",
        )


if __name__ == "__main__":
    check()
