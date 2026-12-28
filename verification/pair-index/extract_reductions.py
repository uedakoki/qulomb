# ruff: noqa: RUF001  # Lean uses the multiplication symbol for its product type.
"""Lower only audited source expressions for the prepared-result proof."""

import ast
import re
import sys
from pathlib import Path

from extract_prepared_ownership import _python_function, _rust_function
from extract_shot_boundary import same_statements


def _weighted(path: Path) -> str:
    module = ast.parse(path.read_text(encoding="utf-8"))
    (helper,) = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_weighted_expectations"
    ]
    builtins = {"_weighted_expectations", "sum", "zip"}
    for node in ast.walk(module):
        if (
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node is not helper
            and node.name in builtins
        ):
            raise SystemExit("Unexpected weighting helper or builtin rebinding")
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and node.id in builtins
        ):
            raise SystemExit("Unexpected weighting helper or builtin rebinding")
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (item.asname or item.name.split(".")[0]) in builtins | {"*"} for item in node.names
        ):
            raise SystemExit("Unexpected weighting helper or builtin import")
    arguments = (
        "expectations: tuple[complex, ...], "
        "terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...]"
    )
    if helper.decorator_list or ast.unparse(helper.args) != arguments:
        raise SystemExit("Unexpected weighting helper declaration")
    operations = {"*": "ScalarAngle.phaseMul", "+": "(fun w z => (w.1+z.1, w.2+z.2))"}
    for symbol in operations:
        expected = ast.parse(
            f"""return sum(
                (coeff {symbol} expectation
                 for expectation, (_, coeff) in zip(expectations, terms, strict=True)),
                start=0j,
            )"""
        ).body
        if same_statements(helper.body, expected):
            break
    else:
        raise SystemExit("Unsupported weighting expression")
    # Verify the bridge on both prepared estimator surfaces. Validation and
    # routing are checked on the actual call paths, not modeled by this check.
    use = ast.parse("value = _weighted_expectations(resolved_expectations, terms)").body
    for name, count in {
        "_estimate_native_z_only_terms": 3,
        "_estimate_native_general_pauli_terms": 2,
    }.items():
        (caller,) = [
            node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name
        ]
        assignments = [
            node
            for node in ast.walk(caller)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "value" for target in node.targets
            )
        ]
        if len(assignments) != count or any(not same_statements([a], use) for a in assignments):
            raise SystemExit("Unsupported prepared weighting call site")
    return (
        "namespace WeightedReduction\n"
        "def sourceOperation : Prod Rat Rat → Prod Rat Rat → Prod Rat Rat :=\n"
        f"  {operations[symbol]}\n"
        "end WeightedReduction"
    )


def _compact(code: str) -> str:
    return "".join(re.sub(r"//[^\n]*", "", code).split())


def _guard(source: str, name: str, expected: str) -> None:
    if _compact(_rust_function(source, name).partition("{")[2]) != _compact(expected + "}"):
        raise ValueError(f"changed reduction source: {name}")


def _contractions(root: Path) -> str:
    """Both launch routes must use the same contraction with their respective accumulator."""
    source = (root / "kernels/pauli_expectation.rs").read_text(encoding="utf-8")
    helper = _rust_function(source, "pauli_contribution")
    (op,) = re.findall(r"\* transformed_re ([+-]) A::cast_from\(im\[target\]\)", helper)
    (phase,) = re.findall(r"y_count_mod_four == 1 \{\s*phase_im = (-?sign);", helper)
    _guard(
        source,
        "pauli_contribution",
        """
        let target = source ^ flip_mask;
        let sign = A::cast_from(parity_sign(source, parity_mask_low, parity_mask_high));
        let mut phase_re = A::new(0.0f32);
        let mut phase_im = A::new(0.0f32);
        if y_count_mod_four == 0 { phase_re = sign; }
        else if y_count_mod_four == 1 { phase_im = @PHASE@; }
        else if y_count_mod_four == 2 { phase_re = -sign; }
        else { phase_im = -sign; }
        let source_re = A::cast_from(re[source]);
        let source_im = A::cast_from(im[source]);
        let transformed_re = phase_re * source_re - phase_im * source_im;
        let transformed_im = phase_re * source_im + phase_im * source_re;
        A::cast_from(re[target]) * transformed_re @OP@ A::cast_from(im[target]) * transformed_im
        """.replace("@PHASE@", phase).replace("@OP@", op),
    )
    _guard(
        source,
        "general_pauli_expectation_contributions_kernel",
        """
        if ABSOLUTE_POS >= len { terminate!(); }
        let source = ABSOLUTE_POS;
        let flip_mask = restore_logical_index(flip_mask_low, flip_mask_high);
        contributions[source] = pauli_contribution::<f32, f32>(
          re, im, source, flip_mask, parity_mask_low, parity_mask_high, y_count_mod_four,
        );
        """,
    )
    kernel = _rust_function(source, "cpu_pauli_expectations_kernel")
    (limit,) = re.findall(r"while source < (len(?:\.min\(1usize\))?) \{", kernel)
    _guard(
        source,
        "cpu_pauli_expectations_kernel",
        """
        let mut term = UNIT_POS as usize;
        while term < terms {
            let slot = term * 5usize;
            let flip = restore_logical_index(masks[slot], masks[slot + 1]);
            let parity_low = masks[slot + 2];
            let parity_high = masks[slot + 3];
            let phase = masks[slot + 4] as usize;
            let mut sum = 0.0f64;
            let mut correction = 0.0f64;
            let mut source = 0usize;
            while source < @LIMIT@ {
                let value = pauli_contribution::<T, f64>(
                    re, im, source, flip, parity_low, parity_high, phase);
                let (next, corrected) = compensated_add(sum, correction, value);
                sum = next;
                correction = corrected;
                source += 1usize;
            }
            values[term] = sum + correction;
            term += CUBE_DIM as usize;
        }
        """.replace("@LIMIT@", limit),
    )
    _guard(
        source,
        "compensated_add",
        """
        let next = sum + value;
        let residual = select(sum.abs() >= value.abs(),
            (sum - next) + value, (value - next) + sum,);
        (next, correction + residual)
        """,
    )
    contraction = (
        f"  let v := ScalarAngle.phaseMul phase source\n  target.1 * v.1 {op} target.2 * v.2"
    )
    return (
        "namespace PauliReduction\n"
        f"def sourceCpu (target source phase : Prod Rat Rat) : Rat :=\n{contraction}\n"
        f"def sourceGpu (target source phase : Prod Rat Rat) : Rat :=\n{contraction}\n"
        f"def sourceY (sign : Rat) : Rat := {phase}\n"
        f"def sourceBasis (n : Nat) := List.range {'n' if limit == 'len' else '(min n 1)'}\n"
        "def sourceLane (lane stride k : Nat) := lane + stride * k\n"
        "def sourceStep (acc : Rat × Rat) (v : Rat) : Rat × Rat :=\n"
        "  let next := acc.1 + v\n"
        "  let residual := if acc.1.abs ≥ v.abs then (acc.1-next)+v else (v-next)+acc.1\n"
        "  (next, acc.2 + residual)\n"
        "end PauliReduction"
    )


def _cpu_launch(root: Path) -> None:
    """Connect the retained planes to the actual CubeCL launches and readback."""
    cpu = (root / "simulator/cpu/reduction.rs").read_text(encoding="utf-8")
    if (
        "pauli_expectation::cpu_pauli_expectations_kernel,"
        "probability::{cpu_marginal_probabilities_kernel,probabilities_kernel}" not in _compact(cpu)
    ):
        raise ValueError("changed CPU reduction kernel imports")
    host = (root / "simulator/runtime/host.rs").read_text(encoding="utf-8")
    _guard(
        host,
        "is_cpu",
        "client.service_id().service == std::any::TypeId::of::<CpuServer>()",
    )
    _guard(
        host,
        "upload",
        """
        let bytes = T::as_bytes(data);
        if !is_cpu(client) {
            return allocate(client, bytes.len(), || client.create_from_slice(bytes));
        }
        let handle = empty(client, bytes.len())?;
        sync(client, &[&handle])?;
        let mut resource = client
            .get_resource::<CpuServer>(handle.clone())
            .map_err(|e| CoreError::BackendExecutionFailed(e.to_string()))?;
        let dst = resource.resource_mut().write();
        let Some(dst) = dst.get_mut(..bytes.len()) else {
            return Err(CoreError::BackendExecutionFailed(
                "short CPU upload buffer".to_owned(),
            ));
        };
        dst.copy_from_slice(bytes);
        Ok(handle)
    """,
    )
    _guard(
        host,
        "read_into",
        """
        sync(client, &[&handle])?;
        catch_stage("cpu", LifecycleStage::Readback, || {
            let bytes = client.read_one(handle).map_err(|e| e.to_string())?;
            if bytes.len() != size_of_val(dst) {
                return Err("unexpected CPU buffer length".to_owned());
            }
            dst.copy_from_slice(T::from_bytes(&bytes));
            Ok(())
        })
    """,
    )
    state = (root / "statevector.rs").read_text(encoding="utf-8")
    _guard(state, "split_logical_index", "LogicalIndexLanes::from_u64(value)")
    _guard(state, "from_u64", "Self {low: value as u32, high: (value >> 32) as u32,}")
    _guard(
        cpu,
        "reduce",
        """
        match state.parts() {
            StateVectorParts::F32 { re, im } => reduce_parts(re, im, operation, output),
            StateVectorParts::F64 { re, im } => reduce_parts(re, im, operation, output),
        }
    """,
    )
    _guard(cpu, "reduction_grid", "CubeCount::new_1d(u32::try_from(count).unwrap_or(u32::MAX))")
    _guard(
        cpu,
        "reduce_parts",
        """
        host::with_client(|client| {
            catch_stage("cpu", LifecycleStage::Launch, || {
                client
                    .exclusive(|| reduce_on_client(client, re, im, operation, values))
                    .map_err(|error| error.to_string())
            })?
        })
    """,
    )
    _guard(
        cpu,
        "reduce_on_client",
        """
        let len = re.len();
        let real = host::upload(client, re)?;
        let imag = host::upload(client, im)?;
        if let Reduction::Marginal(subset) = operation {
            marginal_into::<T>(client, &real, &imag, len, subset, values)?;
            return Ok(());
        }
        let output = host::empty(client, size_of_val(values))?;
        if let Reduction::Pauli(masks) = operation {
            let descriptors = host::upload(client, masks)?;
            let units = client.properties().hardware.max_units_per_cube as usize;
            unsafe {
                cpu_pauli_expectations_kernel::launch_unchecked::<T>(
                    client, CubeCount::new_1d(1), CubeDim::new(client, units), AddressType::U64,
                    BufferArg::from_raw_parts(real, len), BufferArg::from_raw_parts(imag, len),
                    BufferArg::from_raw_parts(descriptors, masks.len()),
                    BufferArg::from_raw_parts(output.clone(), values.len()), len, values.len(),
                );
            }
        } else {
            let (grid, dim, address) = gate_grid(client, len, AddressType::U64)
                .map_err(CoreError::BackendExecutionFailed)?;
            unsafe {
                probabilities_kernel::launch_unchecked::<T, f64>(
                    client, grid, dim, address,
                    BufferArg::from_raw_parts(real, len), BufferArg::from_raw_parts(imag, len),
                    BufferArg::from_raw_parts(output.clone(), len), len,
                );
            }
        }
        host::read_into(client, output, values)
    """,
    )
    _guard(
        cpu,
        "mask_words",
        """
        let flip = split_logical_index(flip);
        let parity = split_logical_index(parity);
        [flip.low, flip.high, parity.low, parity.high, phase as u32]
    """,
    )
    _guard(
        cpu,
        "z_expectation_from_state",
        """
        let mask = z_qubit_parity_mask(state.len().ilog2() as usize, z_qubits, true)?;
        let mut value = [0.0];
        reduce(state, Reduction::Pauli(&mask_words((0, mask, 0))), &mut value,)?;
        Ok(value[0])
    """,
    )
    _guard(
        cpu,
        "expectation_batch",
        """
        let count = masks.len();
        let mut descriptors = try_reserve_vec::<[u32; 5]>(count)?;
        for mask in masks { descriptors.push(mask_words(mask?)); }
        values.resize(count, 0.0);
        reduce(state, Reduction::Pauli(descriptors.as_flattened()), values)
    """,
    )
    _guard(
        cpu,
        "z_expectations",
        """
        let n = state.len().ilog2() as usize;
        expectation_batch(state, terms.iter().map(|term| z_qubit_parity_mask(n, term, true)
            .map(|parity| (0, parity, 0))), values,)
    """,
    )
    _guard(
        cpu,
        "pauli_expectations",
        """
        let n = state.len().ilog2() as usize;
        expectation_batch(state, terms.iter().map(|term| pauli_masks(n, term)), values)
    """,
    )
    _guard(
        cpu,
        "marginal_into",
        """
        if targets.is_empty() || values.len() != marginal_output_len(targets.len())? {
            return Err(CoreError::InvalidInput("inconsistent marginal dimensions"));
        }
        let mut indices = try_reserve_vec::<u32>(targets.len())?;
        for &target in targets {
            if target >= len.ilog2() as usize { return Err(CoreError::QubitOutOfRange(target)); }
            indices.push(target as u32);
        }
        let subset = host::upload(client, &indices)?;
        let output = host::empty(client, size_of_val(values))?;
        unsafe {
            cpu_marginal_probabilities_kernel::launch_unchecked::<T>(
                client, reduction_grid(values.len()), CubeDim::new_1d(1), AddressType::U64,
                BufferArg::from_raw_parts(re.clone(), len),
                BufferArg::from_raw_parts(im.clone(), len),
                BufferArg::from_raw_parts(subset.clone(), indices.len()),
                BufferArg::from_raw_parts(output.clone(), values.len()),
                len, values.len(), indices.len(),
            );
        }
        host::read_into(client, output, values)?;
        Ok(subset)
    """,
    )
    _guard(
        cpu,
        "cpu_result",
        """
        let temporary_buffer_bytes = descriptors.checked_mul(size_of::<D>()).ok_or(
            CoreError::ResourceSizeOverflow { operation: "CPU reduction descriptor bytes", })?;
        Ok(PreparedReductionResult { values, host_device_transfer_seconds: 0.0,
            host_device_transfer_bytes: 0,
            reduction_dispatch_count: usize::from(descriptors != 0), temporary_buffer_bytes, })
    """,
    )


def _paired_marginal(root: Path) -> str:
    """Guard the nonempty route; project the actual ordered Metal upload."""

    def body(file: str, name: str) -> str:
        return _rust_function((root / file).read_text(encoding="utf-8"), name)

    def ordered(code: str, *pieces: str) -> None:
        remaining = "".join(code.split())
        for piece in pieces:
            key = "".join(piece.split())
            if remaining.count(key) != 1:
                raise ValueError(f"changed prepared marginal route: {piece}")
            remaining = remaining.split(key, 1)[1]

    owner = "simulator/prepared.rs"
    cpu = "simulator/cpu/reduction.rs"
    metal = "simulator/metal/reduction.rs"
    owner_body = body(owner, "marginal_probabilities")
    admission = """
        let (circuit, backend) = self.ensure_live()?;
        let subset = cpu::validate_marginal_subset(circuit.n_qubits(), subset)?;
        let output_count = cpu::marginal_output_len(subset.len())?;
    """
    if not "".join(owner_body.partition("{")[2].split()).startswith("".join(admission.split())):
        raise ValueError("changed prepared marginal admission or error propagation")
    ordered(
        owner_body,
        "self.ensure_live()?",
        "cpu::validate_marginal_subset(circuit.n_qubits(), subset)?",
        "cpu::marginal_output_len(subset.len())?",
        "output_count.checked_mul(std::mem::size_of::<f32>())",
        "self.preflight_reduction_accounting(output_count)?",
        "match backend {",
        "PreparedBackend::Gpu(state) => state.probabilities(Some(&subset))",
        "PreparedBackend::Cpu(state) => cpu::prepared_marginal_probabilities(state, &subset)",
        "PreparedBackend::Cuda(state) => {",
        "let planes = state.planes();",
        "super::device_reduction::probabilities::<f32>(planes, limit, Some(&subset),)",
        "PreparedBackend::Metal(state) => state.marginal_probabilities(output_count, &subset)",
        "self.commit_reduction_accounting(accounting, result)",
    )
    gpu = body(
        "simulator/device_reduction.rs", r"probabilities<F: Float \+ CubeElement \+ Into<f64>>"
    )
    ordered(
        gpu,
        "let re = BufferArg::from_raw_parts(re_handle.clone(), len);",
        "let im = BufferArg::from_raw_parts(im_handle.clone(), len);",
        "let out = BufferArg::from_raw_parts(output.clone(), count);",
        "if let Some(qs) = subset {",
        "for &q in qs { indices.push(q as u32); }",
        "let descriptors = host::upload(client, &indices)?;",
        "gpu_marginal_kernel::launch_unchecked::<F>(",
        "client, grid, dim, width, re, im, BufferArg::from_raw_parts(descriptors, indices.len()),"
        "out, len, count, qs.len(),",
        "probabilities_kernel::launch_unchecked::<F, F>(",
        "client, grid, dim, width, re, im, out, len,",
        "read_expectations(",
    )
    kernel = body("kernels/probability.rs", "gpu_marginal_kernel")
    ordered(
        kernel,
        "let outcome = ABSOLUTE_POS;",
        "if outcome < outcomes {",
        "if subset_len == 0usize {",
        "values[outcome] = F::new(1.0f32);",
        "values[outcome] = gpu_marginal_probability::<F>(re, im, subset, len,"
        " subset_len, outcome);",
    )
    validator = body(cpu, "validate_marginal_subset").partition("{")[2]
    duplicate = re.findall(r"if \(seen & mask\) (!=|==) 0 \{", validator)
    if len(duplicate) != 1:
        raise ValueError("changed prepared marginal duplicate predicate")
    (comparison,) = duplicate
    # Read the complete ordered validation and second (copy) pass. A prefix
    # like `if (seen & mask) != 0` alone admits extra conditions or errors.
    validation = """
        let mut seen = 0usize;
        for &raw_qubit in subset {
            let qubit = usize::try_from(raw_qubit).map_err(|_| {
                CoreError::InvalidInput(
                    "marginal probability subset qubit index must be non-negative"
                )
            })?;
            if qubit >= n_qubits {
                return Err(CoreError::QubitOutOfRange(qubit));
            }
            let mask = qubit_mask(qubit)?;
            if (seen & mask) @COMPARE@ 0 {
                return Err(CoreError::InvalidInput(
                    "marginal probability subset requires unique qubits",
                ));
            }
            seen |= mask;
        }
        let mut normalized = try_reserve_vec::<usize>(subset.len())?;
        for &raw_qubit in subset {
            normalized.push(usize::try_from(raw_qubit).map_err(|_| {
                CoreError::InvalidInput(
                    "marginal probability subset qubit index must be non-negative"
                )
            })?);
        }
        Ok(normalized)
    }
    """.replace("@COMPARE@", comparison)
    if "".join(validator.split()) != "".join(validation.split()):
        raise ValueError("changed prepared marginal ordered subset validation")
    ordered(
        (root / cpu).read_text(encoding="utf-8").partition("use crate::{")[2].partition(";")[0],
        "statevector::{qubit_mask,",
    )
    mask = body("statevector.rs", "qubit_mask").partition("{")[2]
    expected_mask = """
        1usize.checked_shl(u32::try_from(qubit).unwrap_or(u32::MAX))
            .ok_or(CoreError::QubitIndexTooLarge(qubit))
    }
    """
    if "".join(mask.split()) != "".join(expected_mask.split()):
        raise ValueError("changed prepared marginal mask")
    ordered(
        body(cpu, "marginal_output_len"),
        "u32::try_from(subset_len).map_err",
        "1usize.checked_shl(shift).ok_or(CoreError::ResourceSizeOverflow",
    )
    cpu_route = """
        let output_len = marginal_output_len(subset.len())?;
        let mut values = try_reserve_vec::<f64>(output_len)?;
        values.resize(output_len, 0.0);
        if subset.is_empty() {
            values[0] = 1.0;
        } else {
            reduce(state, Reduction::Marginal(subset), &mut values)?;
        }
        cpu_result::<u32>(values, subset.len())
    }
    """
    actual_cpu = body(cpu, "prepared_marginal_probabilities").partition("{")[2]
    if "".join(actual_cpu.split()) != "".join(cpu_route.split()):
        raise ValueError("changed prepared CPU marginal precision or result binding")
    (cpu_empty,) = re.findall(r"values\[0\]\s*=\s*([0-9]+)\.0;", actual_cpu)
    adapter = body(metal, "marginal_probabilities")
    (upload,) = re.findall(
        r"for &qubit in (subset(?:\.iter\(\)\.rev\(\))?) \{\s*descriptors.push",
        adapter,
    )
    ordered(
        body(metal, "launch_marginal_probabilities"),
        "marginal_probabilities_kernel::launch_unchecked(",
        "BufferArg::from_raw_parts(re_handle.clone(), state_len)",
        "BufferArg::from_raw_parts(im_handle.clone(), state_len)",
        "BufferArg::from_raw_parts(probability_handle.clone(), output_len)",
        "BufferArg::from_raw_parts(subset_handle.clone(), subset_len)",
    )
    # Keep the typed Metal vector connected all the way to the returned field.
    # The checked decoder/ABI is still the existing local readback premise.
    copy_body = body("simulator/metal/readback.rs", "try_copy_f32_as_f64").partition("{")[2]
    copy_expected = """
        let mut copied = try_reserve_vec::<f64>(values.len())?;
        for &value in values { copied.push(f64::from(value)); }
        Ok(copied)
    }
    """
    if "".join(copy_body.split()) != "".join(copy_expected.split()):
        raise ValueError("changed prepared marginal ordered widening")
    # Check the import and the active adapter's complete lexical scope, not
    # unrelated implementations in this module. The only alternate prefix
    # recognized by the projector is the audited descriptor-order negative.
    imports = (root / metal).read_text(encoding="utf-8").partition(";")[0]
    ordered(
        imports,
        "use super::{",
        "prepared::PreparedMetalState,",
        "readback::{checked_readback, try_copy_f32_as_f64, try_copy_readback},",
        "resource::{",
    )
    launch_prefix = """
        let output_bytes = checked_allocation_bytes(
            output_len,
            std::mem::size_of::<f32>(),
            "prepared marginal output length * scalar bytes",
        )?;
        let descriptor_bytes = checked_allocation_bytes(
            subset.len(),
            std::mem::size_of::<u32>(),
            "prepared marginal subset length * descriptor bytes",
        )?;
        let descriptor_allocation_bytes = descriptor_bytes.max(std::mem::size_of::<u32>());
        let mut descriptors = try_reserve_vec::<u32>(subset.len().max(1))?;
        for &qubit in @UPLOAD@ {
            descriptors.push(u32::try_from(qubit).map_err(|_| {
                CoreError::ResourceSizeOverflow {
                    operation: "prepared marginal subset descriptor conversion",
                }
            })?);
        }
        if descriptors.is_empty() {
            descriptors.push(0);
        }
        let limits = resource_limits(&self.client)?;
        preflight_allocation(output_bytes, limits)?;
        preflight_allocation(descriptor_allocation_bytes, limits)?;
        let output_handle = create_empty_buffer(&self.client, output_bytes)?;
        let descriptor_handle = create_buffer(&self.client, u32::as_bytes(&descriptors))?;
        launch_marginal_probabilities(MarginalProbabilityLaunch {
            client: &self.client,
            re_handle: &self.re_handle,
            im_handle: &self.im_handle,
            probability_handle: &output_handle,
            subset_handle: &descriptor_handle,
    """.replace("@UPLOAD@", upload)
    result_tail = """
            state_len: self.len, subset_len: subset.len(), output_len,
        })?;
        sync_client(&self.client, &[&output_handle])?;
        let transfer_started = Instant::now();
        let readback = read_buffer(&self.client, output_handle)?;
        let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
        let host_device_transfer_bytes = readback.len();
        let readback =
            checked_readback::<f32>(&readback, output_len, "prepared marginal probabilities")?;
        let values = try_copy_f32_as_f64(readback)?;
        Ok(PreparedReductionResult {
            values,
            host_device_transfer_seconds,
            host_device_transfer_bytes,
            reduction_dispatch_count: 1,
            temporary_buffer_bytes: descriptor_allocation_bytes,
        })
    }
    """
    active = "".join(adapter.partition("{")[2].split())
    tail = "".join(result_tail.split())
    if not active.endswith(tail):
        raise ValueError("changed prepared marginal ordered return")
    if active.removesuffix(tail) != "".join(launch_prefix.split()):
        raise ValueError("changed prepared marginal lexical binding or launch")
    subset = "qs" if upload == "subset" else "qs.reverse"
    duplicate_op = {"!=": "≠", "==": "="}[comparison]
    return (
        "namespace Marginal\n"
        f"def sourceCpuEmpty : Rat := {cpu_empty}\n"
        "def sourceGpuEmpty : Rat := 1\n"
        "def sourceGpuSubset (qs : List Nat) := qs\n"
        "def sourceMask (q : Nat) := 2 ^ q\n"
        "abbrev sourceDuplicate (seen q : Nat) : Prop := "
        f"(seen &&& sourceMask q) {duplicate_op} 0\n"
        "def sourceMark (seen q : Nat) := seen ||| sourceMask q\n"
        f"def sourceMetalSubset (qs : List Nat) := {subset}\nend Marginal"
    )


def _cpu_marginal_owner(root: Path) -> str:
    """Read the actual retained planes and basis association for both CPU precisions."""
    core = root / "crates/qulomb-core/src"
    owner = (core / "simulator/prepared.rs").read_text(encoding="utf-8")
    constructor = _rust_function(owner, "new_cpu").partition("{")[2]
    if "".join(constructor.split()) != (
        "Self{host:Some(host),backend:Some(PreparedBackend::Cpu(state)),accounting,}}"
    ):
        raise ValueError("changed prepared CPU owner construction")
    state = (core / "statevector.rs").read_text(encoding="utf-8")
    parts = _rust_function(state, "parts")
    expected = """pub fn parts(&self) -> StateVectorParts<'_> {
        match &self.storage {
            StateVectorStorage::F32 { re, im } => StateVectorParts::F32 { re, im },
            StateVectorStorage::F64 { re, im } => StateVectorParts::F64 { re, im },
        }
    }"""
    if "".join(parts.split()) != "".join(expected.split()):
        raise ValueError("changed immutable prepared CPU plane ownership")

    _cpu_launch(core)
    return (
        "namespace Marginal\n"
        "def sourceCpuPairs (re im : List Rat) := re.zip im\n"
        "def sourceCpuMass (re im : Rat) := re * re + im * im\n"
        "def sourceCpuSubset (qs : List Nat) := qs\n"
        "end Marginal"
    )


def _marginal_private_handoff(root: Path) -> str:
    """Project the existing native value tuple and the private Python copy."""
    native = (root / "crates/qulomb-python/src/simulator/prepared.rs").read_text(encoding="utf-8")
    bridge = _rust_function(native, "marginal_probabilities")
    if "".join(bridge.partition("{")[2].split()) != (
        "self.state.marginal_probabilities(&subset).map(reduction_payload).map_err(to_py_err)}"
    ):
        raise ValueError("changed prepared marginal native handoff")
    payload = _rust_function(native, "reduction_payload").partition("{")[2]
    names = (
        "values",
        "host_device_transfer_seconds",
        "host_device_transfer_bytes",
        "reduction_dispatch_count",
        "temporary_buffer_bytes",
    )
    if "".join(payload.split()) != "(" + "".join(f"result.{name}," for name in names) + ")}":
        raise ValueError("changed prepared marginal native tuple order")
    python = (root / "python/qulomb/_prepared_state.py").read_text(encoding="utf-8")
    wrapper = _python_function(python, "_PreparedState", "_marginal_probabilities")
    copied = ast.parse(
        "return tuple(values), transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes"
    ).body
    argument = ast.parse("self._native.marginal_probabilities(list(subset))").body[0]
    reached = [
        ast.Expr(value=node)
        for node in ast.walk(wrapper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "marginal_probabilities"
    ]
    if not same_statements(wrapper.body[-1:], copied) or not same_statements(reached, [argument]):
        raise ValueError("changed prepared marginal private tuple handoff")
    # The normal owner guard separately checks the full Rust/Python methods
    # and structured error translator (extract_prepared_ownership.py).
    return (
        "namespace Marginal\n"
        "def sourceCpuPrivatePayload (values : List Rat) : List Rat × Rat × Nat × Nat × Nat :=\n"
        "  (values, 0, 0, 0, 0)\n"
        "end Marginal"
    )


def _marginal_scans(root: Path) -> str:
    """Both backends enumerate a bin with the same carry through the selected bits."""
    source = (root / "kernels/probability.rs").read_text(encoding="utf-8")
    if _compact(source).count("usesuper::measurement::amplitude_weight;") != 1:
        raise ValueError("changed shared marginal weight binding")
    weight = (root / "kernels/measurement.rs").read_text(encoding="utf-8")
    _guard(weight, "amplitude_weight", "re * re + im * im")
    shader = _rust_function(source, "marginal_probabilities_kernel").partition("{")[2]
    expected = """
        let outcome = ABSOLUTE_POS;
        if outcome >= output_len { terminate!(); }
        if subset_len == 0usize { probabilities[outcome] = 1.0; terminate!(); }
        probabilities[outcome] =
            gpu_marginal_probability::<f32>(re, im, subset, state_len, subset_len, outcome);
    }
    """
    if _compact(shader) != _compact(expected):
        raise ValueError("changed prepared marginal Metal basis sweep")
    (metal_empty,) = re.findall(r"probabilities\[outcome\]\s*=\s*([0-9]+)\.0;", shader)
    _guard(
        source,
        "cpu_marginal_probabilities_kernel",
        """
        let mut outcome = ABSOLUTE_POS;
        while outcome < outcomes {
            values[outcome] = marginal_probability::<T, f64>(
                re, im, subset, len, subset_len, outcome);
            outcome += CUBE_COUNT_X as usize;
        }
    """,
    )
    kernel = _rust_function(source, "marginal_probability")
    (op,) = re.findall(r"sum (\+=|=) amplitude_weight::<A>\(real, imag\);", kernel)
    (step,) = re.findall(r"let next = \(basis \| selected\) \+ ([12])usize;", kernel)
    _guard(
        source,
        "marginal_probability",
        """
        let mut fixed = 0usize;
        let mut selected = 0usize;
        let mut position = 0usize;
        while position < subset_len {
            let qubit = subset[position] as usize;
            selected |= 1usize << qubit;
            fixed |= ((outcome >> position) & 1usize) << qubit;
            position += 1usize;
        }
        let mut sum = A::new(0.0f32);
        let mut basis = fixed;
        while basis < len {
            let real = A::cast_from(re[basis]);
            let imag = A::cast_from(im[basis]);
            sum @OP@ amplitude_weight::<A>(real, imag);
            let next = (basis | selected) + @STEP@usize;
            basis = (next ^ (next & selected)) | fixed;
        }
        sum
    """.replace("@STEP@", step).replace("@OP@", op),
    )
    _guard(
        source,
        "gpu_marginal_probability",
        """
        let mut fixed = 0usize;
        let mut selected_mask = 0usize;
        let mut position = 0usize;
        while position < subset_len {
            let qubit = subset[position] as usize;
            selected_mask |= 1usize << qubit;
            fixed |= ((outcome >> position) & 1usize) << qubit;
            position += 1usize;
        }
        let mut blocks = Array::<A>::new(64usize);
        let mut count = 0usize;
        let mut sum = A::new(0.0f32);
        let mut basis = fixed;
        while basis < len {
            sum = amplitude_weight::<A>(re[basis], im[basis]);
            let mut level = 0usize;
            let mut occupied = count;
            while occupied & 1usize != 0usize {
                sum += blocks[level];
                level += 1usize;
                occupied >>= 1usize;
            }
            blocks[level] = sum;
            count += 1usize;
            let next = (basis | selected_mask) + 1usize;
            basis = (next ^ (next & selected_mask)) | fixed;
        }
        sum
        """,
    )
    add = "fun a p => a+p" if op == "+=" else "fun _ p => p"
    return (
        "namespace Marginal\n"
        f"def sourceMetalEmpty : Rat := {metal_empty}\n"
        f"def sourceGather : Rat → Rat → Rat := {add}\n"
        "def sourceNext (basis selected fixed : Nat) : Nat :=\n"
        f"  let next := (basis ||| selected) + {step}\n"
        "  (next ^^^ (next &&& selected)) ||| fixed\n"
        "end Marginal"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(_weighted(root / "python/qulomb_quri/_estimator_execution.py"))
    print(_contractions(root / "crates/qulomb-core/src"))
    print(_marginal_scans(root / "crates/qulomb-core/src"))
    print(_cpu_marginal_owner(root))
    print(_marginal_private_handoff(root))
    print(_paired_marginal(root / "crates/qulomb-core/src"))
