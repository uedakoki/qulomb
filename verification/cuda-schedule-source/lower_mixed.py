"""Project the reviewed, active raw CUDA descriptor operands (not device FP)."""

import re
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash

HERE = Path(__file__).resolve().parent
CORE = Path("crates/qulomb-core/src")
CUDA = CORE / "simulator/runtime/cuda"
SCALAR = CORE / "kernels/single_qubit.rs"
RETURN = """Ok(PreparedCudaState {
            context,
            buffers,
            len,
        })"""
STALE_RETURN = "Ok(PreparedCudaState { context, buffers: scratch.unwrap_or(buffers), len, })"
DIRECT = "kernels::execute_prepared_gate(&context, &mut buffers, len, gate, &mut scratch)?;"
STALE = (
    """let gate = if matches!(gate, Gate::UnitaryMatrix(_)) {
                request.gates.iter().find(|prior| matches!(prior, Gate::UnitaryMatrix(_)))
                    .unwrap_or(gate)
            } else { gate };
            """
    + DIRECT
)


def active_source(root: Path) -> None:
    """Reuse reviewed full-file rows for the live module and dispatch chain."""
    source = root / "verification"
    checked = {
        "raw-gpu-geometry/admission.sha256": (
            CORE / "kernels/unitary.rs",
            CORE / "kernels/mod.rs",
            SCALAR,
            CORE / "simulator/mod.rs",
            CORE / "simulator/runtime.rs",
            CORE / "simulator/runtime/cuda.rs",
            *(CUDA / file for file in ("execution.rs", "kernels.rs", "resource.rs")),
        ),
        "pauli-egress/sources.sha256": (CORE / "simulator/dispatch.rs",),
        "gate-roundoff/rotation-entry.sha256": (CORE / "lib.rs", CORE / "gate.rs"),
        "gate-roundoff/fusion-assembly-source.sha256": (
            CORE / "simulator/fusion.rs",
            CORE / "simulator/fusion/assembly.rs",
            CORE / "simulator/fusion/planner/order.rs",
        ),
    }
    for manifest, paths in checked.items():
        rows = [
            line.split()
            for line in (source / manifest).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        for path in paths:
            fields = [str(path), "*"] if manifest == "pauli-egress/sources.sha256" else [str(path)]
            (digest,) = [row[0] for row in rows if row[1:] == fields]
            if sha256((root / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"changed active CUDA mixed source: {path}")


def _require(body: str, fragment: str) -> None:
    if squash(body).count(squash(fragment)) != 1:
        raise ValueError(f"unrecognized actual CUDA operand: {fragment}")


def scalar_stores(source: str) -> list[tuple[str, str]]:
    """Require one FMA with negative zero per product before exact arithmetic."""
    product = re.compile(r"fma\((m[01][01]_(?:re|im)),(a[01]_(?:re|im)),F::new\(-0\.0f32\)\)")
    kernel = squash(dynamic_cube(source, "apply_single_qubit_kernel"))
    _require(
        kernel,
        """
        let stride = restore_logical_index(stride_low, stride_high);
        let pair = ABSOLUTE_POS;
        let block = pair / stride;
        let offset = pair % stride;
        let i0 = block * (stride * 2) + offset;
        let i1 = i0 + stride;
        let a0_re = re[i0]; let a0_im = im[i0];
        let a1_re = re[i1]; let a1_im = im[i1];
        """,
    )
    stores = kernel.split("leta1_im=im[i1];")[1].removesuffix("}").split(";")
    if len(stores) != 5 or stores[-1]:
        raise ValueError("expected exactly four shared scalar stores")
    result = []
    for index, destination in enumerate(("re[i0]", "im[i0]", "re[i1]", "im[i1]")):
        dest, _, rhs = stores[index].partition("=")
        if dest != destination or not re.fullmatch(
            rf"{product.pattern}(?:[+-]{product.pattern}){{3}}", rhs
        ):
            raise ValueError(f"unexpected shared scalar store: {stores[index]}")
        result.append((dest, product.sub(r"\1*\2", rhs)))
    return result


def scalar_rows(source: str) -> str:
    """Translate the four live signed stores, retaining operand and lane order."""
    rows = []
    for _, rhs in scalar_stores(source):
        for row in range(2):
            for part, lane in (("re", 1), ("im", 2)):
                rhs = rhs.replace(f"a{row}_{part}", f"x{row}.{lane}")
                for col in range(2):
                    rhs = rhs.replace(f"m{row}{col}_{part}", f"({part} {2 * row + col})")
        rows.append(re.sub(r"([*+-])", r" \1 ", rhs))
    return f"""def scalar (re im : Nat → Rat) (x0 x1 : Prod Rat Rat) (high : Bool) : Prod Rat Rat :=
  if high then ({rows[2]}, {rows[3]})
  else ({rows[0]}, {rows[1]})"""


def projection(
    root: Path, execution: str, *, swap_upload: bool = False, scalar_source: str | None = None
) -> str:
    """Recognize the touched direct and optimized call parameters independently."""
    run = extract(execution, "execute_to_device")
    stale_return = squash(STALE_RETURN) in squash(run)
    _require(run, STALE_RETURN if stale_return else RETURN)
    # The stale-return probe allocates scratch for a generic barrier.
    current, scratch, result = (
        ("_current", "scratch", "scratch") if stale_return else ("current", "_scratch", "current")
    )
    _require(
        run,
        """
        LoweredOperation::FusedSingleQubitRun(run) => {
            for target_matrix in run.target_matrices() {
                catch_stage("cuda", LifecycleStage::Launch, || {
                    kernels::launch_single_qubit(&context, &buffers, len,
                        target_matrix.target, target_matrix.matrix,)
                })?;
            }
        }
    """,
    )
    has_stale = squash(STALE) in squash(run)
    _require(run, "for gate in request.gates {" + (STALE if has_stale else DIRECT) + "}")
    _require(
        run,
        """
        LoweredOperation::GenericBarrier(barrier) => {
            kernels::execute_prepared_gate(
                &context, &mut buffers, len, barrier.gate(), &mut scratch,
            )?;
        }
    """,
    )
    _require(run, "sync_client(&context, &[&buffers.real, &buffers.imag])?;")
    _require(
        extract(execution, "run_f32"),
        """
        let state = self.execute_to_device(request)?;
        readback_state(&state.context, state.buffers, state.len, "CUDA execution")
    """,
    )
    _require(
        extract(execution, "readback_statevector"),
        """
        CudaStatevector::from_readback(&real, &imag, len, baseline)
    """,
    )
    kernel = (root / CUDA / "kernels.rs").read_text()
    _require(
        extract(kernel, "execute_prepared_gate"),
        "execute_prepared_gate_with_offset(context, buffers, len, gate, 0, scratch)",
    )
    prepared = extract(kernel, "execute_prepared_gate_with_offset")
    _require(prepared, "if let Gate::UnitaryMatrix(unitary) = gate {")
    _require(prepared, "let (matrix_re, matrix_im) = unitary.f32_execution_parts()?;")
    _require(
        prepared, "let targets = shifted_targets.as_deref().unwrap_or_else(|| unitary.targets());"
    )
    if swap_upload:
        site = "CudaUnitaryResources::upload(context, targets, &matrix_re, &matrix_im)"
        if prepared.count(site) != 1:
            raise ValueError("missing CUDA upload plane mutation site")
        prepared = prepared.replace(
            site, "CudaUnitaryResources::upload(context, targets, &matrix_im, &matrix_re)"
        )
    # Preserve the actual operand order through to Mixed.generic_row.
    ((first, second),) = re.findall(
        r"\|\|CudaUnitaryResources::upload\(context,targets,&(matrix_re|matrix_im),"
        r"&(matrix_re|matrix_im)\),",
        squash(prepared),
    )
    plane = {"matrix_re": "real", "matrix_im": "imaginary"}
    _require(
        prepared,
        "launch_gate(context, buffers, len, gate, target_offset, scratch, resources.as_ref(),)",
    )
    _require(
        extract(kernel, "launch_single_qubit"),
        """
        let [r00, i00, r01, i01, r10, i10, r11, i11] = matrix.kernel_entries();
        unsafe {
            apply_single_qubit_kernel::launch_unchecked::<f32>(
                context.client(), cube_count, cube_dim, address_type,
                BufferArg::from_raw_parts(buffers.real.clone(), len),
                BufferArg::from_raw_parts(buffers.imag.clone(), len),
                stride_low, stride_high, pair_count, r00, i00, r01, i01, r10, i10, r11, i11,
            );
        }
    """,
    )
    launch = extract(kernel, "launch_gate")
    _require(launch, "if let Some((target, matrix)) = gate.single_qubit_matrix() {")
    _require(
        launch,
        """return launch_single_qubit(
            context, buffers, len, offset_qubit(target, target_offset)?, matrix,
        );""",
    )
    _require(launch, "return launch_unitary(context, buffers, len, scratch, resources);")
    _require(
        extract(kernel, "launch_unitary"),
        """
        BufferArg::from_raw_parts(buffers.real.clone(), len),
        BufferArg::from_raw_parts(buffers.imag.clone(), len),
        BufferArg::from_raw_parts(scratch.real.clone(), len),
        BufferArg::from_raw_parts(scratch.imag.clone(), len),
        BufferArg::from_raw_parts(resources.matrix_re.clone(), resources.matrix_elements),
        BufferArg::from_raw_parts(resources.matrix_im.clone(), resources.matrix_elements),
        BufferArg::from_raw_parts(resources.masks_low.clone(), resources.arity),
        BufferArg::from_raw_parts(resources.masks_high.clone(), resources.arity),
        len, resources.arity, resources.dim,
    """,
    )
    upload = extract((root / CUDA / "resource.rs").read_text(), "upload")
    _require(upload, "for &target in targets { target_masks.push(1usize.checked_shl(target as u32)")
    _require(
        upload,
        """
        let matrix_re = upload_f32(context, matrix_re)?;
        let matrix_im = upload_f32(context, matrix_im)?;
        let masks_low = upload_u32(context, &masks_low)?;
        let masks_high = upload_u32(context, &masks_high)?;
    """,
    )
    choice = "first" if has_stale else "current"
    prior = "first" if has_stale else "_first"
    selected = "_current" if has_stale else "current"
    return f"""import Std

namespace NativeCudaMixed

{scalar_rows((root / SCALAR).read_text() if scalar_source is None else scalar_source)}
def returned {{A : Type}} ({current} {scratch} : A) : A := {result}
def rawGeneric {{A : Type}} ({prior} {selected} : A) : A := {choice}
def fusedGeneric {{A : Type}} (current : A) : A := current
def packed {{P : Type}} (targets : List Nat) (real imaginary : Nat → P) :
    Prod (List Nat) (Prod (Nat → P) (Nat → P)) :=
  (targets.map (1 <<< ·), {plane[first]}, {plane[second]})

end NativeCudaMixed
"""
