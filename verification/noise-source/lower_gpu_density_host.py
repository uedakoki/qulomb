"""Guard the two native host-to-CubeCL density routes and lower their width rule."""

import sys
from pathlib import Path

from lower_gpu_density import extract, squash

SOURCE = Path("crates/qulomb-core/src")
CHECKED_PRODUCT = """dimension.checked_mul(dimension)
    .and_then(|elements| elements.checked_mul(operator_count))"""
METAL_ELEMENTS = """checked_allocation_elements(
    dimension, dimension, "Metal density Kraus matrix element count",
    )?.checked_mul(operator_count).ok_or(CoreError::ResourceSizeOverflow {
        operation: "Metal density Kraus matrix element count",
    })?"""
SHAPE = """let arity = channel.targets().len();
    let dimension = channel.dimension();
    let operator_count = channel.operators().len();"""
METAL_WIDTH = """required_address_type(
    matrix_len.max(matrix_elements), &[logical_usize_lanes(len)]);
    validate_address_type(client, address_type)?;"""
CUDA_WIDTH = """cuda_address_type(
    context, matrix_len.max(matrix_elements), &[len, arity, dimension],)?;"""


def require(source: str, expression: str, label: str) -> None:
    """Require one exact ordered source fragment with the named operation."""
    if squash(source).count(squash(expression)) != 1:
        raise ValueError(f"unsupported density host source: {label}")


def require_body(source: str, body: str, label: str) -> None:
    """Reject extra statements in helper branches being assigned semantics."""
    if squash(source.partition("{")[2]) != squash(body) + "}":
        raise ValueError(f"unsupported density host source: {label}")


def kernel_call(
    name: str,
    client: str,
    handles: tuple[tuple[str, str], ...],
    shape: tuple[str, ...],
    params: str = "::<f32>",
) -> str:
    """Describe all handle/element-count slots and launch scalars."""
    arguments = [client, "cube_count", "cube_dim", "address_type"]
    arguments.extend(f"BufferArg::from_raw_parts({handle},{size})" for handle, size in handles)
    arguments.extend(shape)
    return f"{name}::launch_unchecked{params}({','.join(arguments)},);"


def check(root: Path) -> None:
    """Relate checked lengths, selected index width, and diagonal launch/readback."""
    m = (root / SOURCE / "simulator/metal/density.rs").read_text()
    c = (root / SOURCE / "simulator/runtime/cuda/kernels.rs").read_text()
    host = (root / SOURCE / "simulator/runtime/cuda/density.rs").read_text()
    metal = extract(m, "launch_kraus_channel")
    cuda = extract(c, "launch_density_kraus")
    shape = ("len", "arity", "dimension", "operator_count", "false")
    sizes = ("matrix_len",) * 4 + ("arity", "matrix_elements", "matrix_elements")
    metal_handles = (
        "state_re.clone()",
        "state_im.clone()",
        "scratch.re.clone()",
        "scratch.im.clone()",
        "targets_handle",
        "kraus_re_handle",
        "kraus_im_handle",
    )
    cuda_handles = (
        "state.real.clone()",
        "state.imag.clone()",
        "workspace.real.clone()",
        "workspace.imag.clone()",
        "targets.clone()",
        "kraus_re.clone()",
        "kraus_im.clone()",
    )
    metal_call = kernel_call(
        "kraus_density_kernel",
        "client",
        tuple(zip(metal_handles, sizes, strict=True)),
        shape,
    )
    cuda_call = kernel_call(
        "kraus_density_kernel",
        "context.client()",
        tuple(zip(cuda_handles, sizes, strict=True)),
        shape,
    )
    require_body(
        metal,
        SHAPE
        + f"let matrix_elements = {METAL_ELEMENTS};"
        + METAL_UPLOAD
        + "let cube_dim = CubeDim::new(client, matrix_len);"
        "let cube_count = calculate_cube_count_elemwise(client, matrix_len, cube_dim);"
        f"let address_type = {METAL_WIDTH}"
        'launch_kernel("metal density Kraus kernel launch failed", || unsafe {'
        + metal_call
        + "})?; std::mem::swap(state_re, &mut scratch.re);"
        "std::mem::swap(state_im, &mut scratch.im); Ok(())",
        "Metal ordered upload, selected width, launch, and success-only plane swap",
    )
    require_body(
        cuda,
        f"let matrix_elements = {CHECKED_PRODUCT}"
        '.ok_or_else(|| "CUDA density Kraus matrix element count overflow".to_owned())?;'
        f"let address_type = {CUDA_WIDTH}"
        "let cube_dim = CubeDim::new(context.client(), matrix_len);"
        "let cube_count = calculate_cube_count_elemwise(context.client(), matrix_len, cube_dim);"
        "unsafe {" + cuda_call + "} Ok(())",
        "CUDA selected width and launch",
    )
    require_body(
        extract(host, "apply_kraus_channel"),
        SHAPE + CHECKED_UPLOAD + CUDA_UPLOAD + CUDA_TRANSFER,
        "CUDA ordered upload and success-only plane swap",
    )
    require_body(
        extract(host, "upload_kraus_plane"), CUDA_COEFFICIENTS, "CUDA ordered coefficient upload"
    )
    cuda_resource = (root / SOURCE / "simulator/runtime/cuda/resource.rs").read_text()
    require_body(
        extract(cuda_resource, "upload_u32"),
        """
        let bytes = u32_bytes(values)?;
        let handle = context.client().create_from_slice(&bytes);
        ensure_buffer_registered(context, handle.clone())?;
        Ok(handle)
        """,
        "CUDA target byte binding",
    )
    require_body(extract(cuda_resource, "u32_bytes"), CUDA_TARGET_BYTES, "CUDA target byte order")
    channels = (root / SOURCE / "simulator/density.rs").read_text()
    for name, body in (
        ("targets", "&self.targets"),
        ("operators", "&self.operators"),
        ("real", "&self.re"),
        ("imaginary", "&self.im"),
        ("dimension", "self.dimension"),
    ):
        require_body(extract(channels, name), body, f"stored channel {name}")
    require(
        extract(m, "run_density"),
        "let matrix_len = checked_allocation_elements(len, len, "
        '"Metal density matrix element count")?;',
        "Metal checked state length",
    )
    require(
        extract(host, "run_cuda_density"),
        "let matrix_len = len.checked_mul(len).ok_or(CoreError::ResourceSizeOverflow {"
        'operation: "CUDA density matrix element count", })?;',
        "CUDA checked state length",
    )
    metal_diagonal_call = kernel_call(
        "density_diagonal_kernel",
        "client",
        (("rho_re.clone()", "matrix_len"), ("diagonal.clone()", "len")),
        ("len",),
    )
    cuda_diagonal_call = kernel_call(
        "density_diagonal_kernel",
        "context.client()",
        (("rho_re.clone()", "matrix_len"), ("diagonal.clone()", "len")),
        ("len",),
    )
    require_body(
        extract(m, "launch_diagonal"),
        """let matrix_len = checked_allocation_elements(
              len, len, "Metal density matrix element count")?;
           let cube_dim = CubeDim::new(client, len);
           let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
           let address_type = required_address_type(matrix_len, &[logical_usize_lanes(len)]);
           validate_address_type(client, address_type)?;
           launch_kernel("metal density diagonal kernel launch failed", || unsafe {"""
        + metal_diagonal_call
        + "})",
        "Metal diagonal width and launch",
    )
    require_body(
        extract(c, "launch_density_diagonal"),
        """let address_type = cuda_address_type(context, matrix_len, &[len])?;
           let cube_dim = CubeDim::new(context.client(), len);
           let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
           unsafe {"""
        + cuda_diagonal_call
        + "} Ok(())",
        "CUDA diagonal width and launch",
    )
    require_body(
        extract((root / SOURCE / "simulator/density.rs").read_text(), "output_parts"),
        """match output {
            DensityOutputRequest::DiagonalProbabilities => (true, None),
            DensityOutputRequest::PauliExpectations(terms) => (false, Some(terms)),
            DensityOutputRequest::ProbabilitiesAndPauliExpectations(terms) => (true, Some(terms)),
        }""",
        "shared density output selection",
    )
    for body in (extract(m, "run_density"), extract(host, "run_cuda_density")):
        require(body, DIAGONAL_COUNT, "observable element count")
    require(
        extract(m, "run_density"),
        "if let Some(diagonal_output) = diagonal_output.as_ref() {"
        "launch_diagonal(&client, &state_re, diagonal_output, len)?; }",
        "Metal diagonal reads the current real state",
    )
    require(
        extract(host, "run_cuda_density"),
        'if let Some(diagonal) = diagonal_output.as_ref() { catch_stage("cuda", '
        "LifecycleStage::Launch, || { kernels::launch_density_diagonal("
        "&context, &state.real, diagonal, len, matrix_len) })?; }",
        "CUDA diagonal reads the current real state",
    )
    require(extract(m, "run_density"), METAL_RESULT, "Metal raw diagonal result")
    require(extract(host, "run_cuda_density"), CUDA_RESULT, "CUDA raw diagonal result")
    require_body(extract(host, "read_f32_as_f64"), CUDA_READBACK, "CUDA raw diagonal readback")
    readback = (root / SOURCE / "simulator/metal/readback.rs").read_text()
    require_body(extract(readback, "checked_readback"), METAL_READBACK, "Metal raw readback")
    require_body(
        extract(readback, "try_copy_f32_as_f64"),
        "let mut copied = try_reserve_vec::<f64>(values.len())?;"
        "for &value in values { copied.push(f64::from(value)); } Ok(copied)",
        "Metal egress widening",
    )
    resource = (root / SOURCE / "simulator/metal/resource.rs").read_text()
    require_body(
        extract(resource, "create_buffer"),
        """
        match catch_unwind(AssertUnwindSafe(|| client.create_from_slice(bytes))) {
            Ok(handle) => Ok(handle),
            Err(_) => Err(backend_panic_error("metal buffer creation failed")),
        }
        """,
        "Metal upload byte binding",
    )
    require_body(
        extract(resource, "logical_usize_lanes"),
        "logical_lanes(value as u64)",
        "Metal length-to-lanes",
    )
    require_body(
        extract(resource, "logical_lanes"),
        "LogicalIndexLanes::from_u64(value)",
        "Metal lane binding",
    )
    lanes = (root / SOURCE / "statevector.rs").read_text()
    require_body(
        extract(lanes, "from_u64"),
        "Self {low: value as u32, high: (value >> 32) as u32,}",
        "Metal high logical lane",
    )
    require_body(
        extract(resource, "required_address_type"),
        "if array_len > u32::MAX as usize || lanes.iter().any(|lane| lane.high != 0)"
        "{ AddressType::U64 } else { AddressType::U32 }",
        "Metal width decision",
    )
    require_body(
        extract(resource, "validate_address_type"),
        "if client.properties().supports_address(address_type) { Ok(()) } else { "
        "Err(CoreError::UnsupportedCapability("
        '"metal backend does not support the requested logical address width",)) }',
        "Metal device-supported width",
    )
    require_body(
        extract(c, "required_address_type"),
        "if len > u32::MAX as usize || indices.iter().any(|index| *index > u32::MAX as usize)"
        "{ AddressType::U64 } else { AddressType::U32 }",
        "CUDA width decision",
    )
    require_body(
        extract(c, "cuda_address_type"),
        "let address_type = required_address_type(len, indices);"
        "if context.client().properties().supports_address(address_type) "
        "{ Ok(address_type) } else { "
        'Err("CUDA backend does not support the requested logical address width".to_owned()) }',
        "CUDA device-supported width",
    )


# Freeze only the host operations that establish the parameterized source
# model's inputs. Transport into actual device memory remains an assumption.
METAL_UPLOAD = """let mut kraus_re = try_reserve_vec::<f32>(matrix_elements)?;
    let mut kraus_im = try_reserve_vec::<f32>(matrix_elements)?;
    for operator in channel.operators() {
        kraus_re.extend(operator.real().iter().map(|&value| value as f32));
        kraus_im.extend(operator.imaginary().iter().map(|&value| value as f32));
    }
    let mut targets = try_reserve_vec::<u32>(arity)?;
    for &target in channel.targets() {
        targets.push(
            u32::try_from(target).map_err(|_| CoreError::ResourceSizeOverflow {
                operation: "Metal density channel target conversion",
            })?,
        );
    }
    let matrix_bytes = checked_allocation_bytes(
        matrix_elements, std::mem::size_of::<f32>(), "Metal density Kraus matrix bytes",
    )?;
    let target_bytes = checked_allocation_bytes(
        arity, std::mem::size_of::<u32>(), "Metal density channel target bytes",
    )?;
    preflight_allocation(matrix_bytes, limits)?;
    preflight_allocation(matrix_bytes, limits)?;
    preflight_allocation(target_bytes, limits)?;
    let kraus_re_handle = create_buffer(client, f32::as_bytes(&kraus_re))?;
    let kraus_im_handle = create_buffer(client, f32::as_bytes(&kraus_im))?;
    let targets_handle = create_buffer(client, u32::as_bytes(&targets))?;
    let scratch = workspace.as_mut().ok_or_else(|| {
        CoreError::BackendExecutionFailed("metal density channel workspace is missing".to_owned())
    })?;"""
CUDA_UPLOAD = """let target_bytes = arity.checked_mul(std::mem::size_of::<u32>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA density channel target bytes",
        })?;
    let upload_bytes = matrix_bytes.checked_mul(2)
        .and_then(|bytes| bytes.checked_add(target_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA density channel upload bytes",
        })?;
    let (targets, kraus_re, kraus_im) = resource::catch_resource_stage(upload_bytes, || {
        let mut target_values = Vec::new();
        target_values.try_reserve_exact(arity)
            .map_err(|error| format!("CUDA density target allocation failed: {error}"))?;
        for &target in channel.targets() {
            target_values.push(u32::try_from(target)
                .map_err(|_| "CUDA density target exceeds u32 range".to_owned())?,);
        }
        let targets = resource::upload_u32(context, &target_values)?;
        drop(target_values);
        let kraus_re = upload_kraus_plane(context, channel, false, matrix_elements)?;
        let kraus_im = upload_kraus_plane(context, channel, true, matrix_elements)?;
        Ok((targets, kraus_re, kraus_im))
    })?;
    let workspace = workspace.as_mut().ok_or_else(|| {
        CoreError::BackendExecutionFailed("CUDA density workspace is missing".to_owned())
    })?;"""
CUDA_COEFFICIENTS = """let byte_len = elements.checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "CUDA density Kraus upload byte count overflow".to_owned())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_len)
        .map_err(|error| format!("CUDA density Kraus upload allocation failed: {error}"))?;
    for operator in channel.operators() {
        let values = if imaginary { operator.imaginary() } else { operator.real() };
        for &value in values {
            bytes.extend_from_slice(&(value as f32).to_le_bytes());
        }
    }
    let handle = context.client().create_from_slice(&bytes);
    resource::ensure_buffer_registered(context, handle.clone())?;
    Ok(handle)"""
CUDA_TARGET_BYTES = """let byte_len = values.len().checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "CUDA u32 upload byte length overflow".to_owned())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_len)
        .map_err(|error| format!("CUDA u32 upload allocation failed: {error}"))?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)"""

DIAGONAL_COUNT = """let (want_probabilities, expectation_terms) = output_parts(request.output);
    let probability_count = if want_probabilities { len } else { 0 };"""
CHECKED_UPLOAD = f"""let matrix_elements = {CHECKED_PRODUCT.replace("elements", "values")}
    .ok_or(CoreError::ResourceSizeOverflow {{
        operation: "CUDA density Kraus matrix element count",
    }})?;
    let matrix_bytes = resource::state_component_bytes(matrix_elements)?;"""
CUDA_TRANSFER = """catch_stage("cuda", LifecycleStage::Launch, || {
    kernels::launch_density_kraus(context, state, workspace, &targets, &kraus_re, &kraus_im,
                                   matrix_len, len, arity, dimension, operator_count,)
    })?;
    std::mem::swap(&mut state.real, &mut workspace.real);
    std::mem::swap(&mut state.imag, &mut workspace.imag);
    Ok(())"""
METAL_RESULT = """let probabilities = match diagonal_output {
    Some(output) => {
      let diagonal_bytes = read_buffer(&client, output)?;
      Some(try_copy_f32_as_f64(checked_readback::<f32>(
         &diagonal_bytes, probability_count, "Metal density diagonal probabilities",
      )?)?)
    }
    None => None,
  };
  Ok(DensityResult::from_parts(trace, probabilities, host_expectations,))"""
CUDA_RESULT = """let probabilities = match diagonal_output {
    Some(diagonal) => Some(read_f32_as_f64(
        &context, &diagonal, probability_count, "CUDA density diagonal probabilities",
    )?),
    None => None,
  };
  if probabilities
      .as_ref()
      .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
  {
    return Err(CoreError::BackendExecutionFailed(
        "CUDA density probability is not finite".to_owned(),
    ));
  }
  Ok(DensityResult::from_parts(trace, probabilities, scalar_values,))"""
CUDA_READBACK = """let expected_bytes = count.checked_mul(std::mem::size_of::<f32>())
    .ok_or(CoreError::ResourceSizeOverflow {
        operation: "CUDA density readback byte length",
    })?;
  let bytes = catch_stage("cuda", LifecycleStage::Readback, || {
      context.client().read_one(handle.clone()).map_err(|error| error.to_string())
  })?;
  if bytes.len() != expected_bytes {
    return Err(CoreError::BackendExecutionFailed(format!(
        "{description} readback returned {} bytes; expected {expected_bytes}", bytes.len()
    )));
  }
  let mut values = try_reserve_vec::<f64>(count)?;
  for chunk in bytes.chunks_exact(std::mem::size_of::<f32>()) {
    let bytes: [u8; 4] = chunk.try_into().map_err(|_| {
        CoreError::BackendExecutionFailed(format!("{description} readback decoding failed"))
    })?;
    values.push(f64::from(f32::from_le_bytes(bytes)));
  }
  Ok(values)"""

METAL_READBACK = """let expected_bytes = expected_elements.checked_mul(std::mem::size_of::<T>())
      .ok_or(CoreError::ResourceSizeOverflow {
            operation: "readback element count * element size",
      })?;
    if bytes.len() != expected_bytes {
        return Err(CoreError::BackendExecutionFailed(format!(
            "metal {context} readback returned {} bytes; expected {expected_bytes}", bytes.len()
        )));
    }
    if (bytes.as_ptr() as usize) % std::mem::align_of::<T>() != 0 {
        return Err(CoreError::BackendExecutionFailed(format!(
            "metal {context} readback is not aligned for {}", T::type_name()
        )));
    }
    let values = catch_unwind(AssertUnwindSafe(|| T::from_bytes(bytes)))
        .map_err(|_| backend_panic_error("metal readback decoding failed"))?;
    if values.len() != expected_elements {
        return Err(CoreError::BackendExecutionFailed(format!(
            "metal {context} readback returned {} elements; expected {expected_elements}",
            values.len()
        )));
    }
    Ok(values)"""


if __name__ == "__main__":
    check(Path(sys.argv[1]))
    print("""namespace NativeDensityHost
def addressWidth (state table : Nat) (metadata : List Nat) : Nat :=
  if max state table < 2^32 ∧ ∀ a ∈ metadata, a < 2^32 then 32 else 64
end NativeDensityHost""")
