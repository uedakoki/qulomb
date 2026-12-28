"""Keep live, ordered FMA terms from the existing checked pair parsers."""

import sys
from pathlib import Path
from runpy import run_path

from check import _ordered_products, bindings, msl, ptx
from lower_gpu_density import extract, squash


def lower_pair(cuda: str, metal: str, dispatch: str) -> str:
    """Emit four rows per backend in known store order; do not accept by term count."""
    result = ["import GpuStoredPair", "namespace ActualStoredGpuPair", "open GpuStoredPair"]
    for name, parsed in (("cuda", ptx.effects(cuda)), ("metal", msl.effects(metal))):
        if len(parsed) != 4:
            raise ValueError("expected four actual pair stores")
        rows = []
        for expr in parsed:
            products = _ordered_products(expr)
            if len(products) != 4:
                raise ValueError("expected one product followed by three live FMAs")
            terms = [
                f"⟨{c[1:]}, {a[1:]}, {'true' if sign < 0 else 'false'}⟩" for c, a, sign in products
            ]
            rows.append("![" + ", ".join(terms) + "]")
        result.append(f"def {name} (i : Fin 4) : Row := ![" + ",\n  ".join(rows) + "] i")
    return "\n".join([*result, dispatch, "end ActualStoredGpuPair", ""])


def lower_dispatch(root: Path) -> str:
    """Accept only the actual full borrow and audited scalar traversal forms."""
    sim = root / "crates/qulomb-core/src/simulator"
    assembly = (sim / "fusion/assembly.rs").read_text()
    accessor = squash(extract(assembly, "target_matrices"))
    if accessor.partition("{")[2] != "&self.target_matrices}":
        raise ValueError("pair dispatch no longer borrows the full descriptor list")

    metal = squash(
        extract((sim / "metal/dispatch.rs").read_text(), "launch_cost_bounded_single_qubit_run")
    )
    cuda = squash(extract((sim / "runtime/cuda/execution.rs").read_text(), "execute_to_device"))
    # Complete surrounding executable bodies are independently pinned. Refuse
    # other traversal/operand forms rather than assign them these meanings.
    chunk = (
        "lettarget_matrices=run.target_matrices();"
        "iftarget_matrices.is_empty(){returnOk(0);}"
        "forchunkintarget_matrices.chunks(MAX_FUSED_TARGETS_PER_DISPATCH){"
        "iflet[target_matrix]=chunk{"
        "launch_single_qubit(client,re_handle,im_handle,len,"
        "target_matrix.target,target_matrix.matrix,)?;}else{"
    )
    loop = (
        "LoweredOperation::FusedSingleQubitRun(run)=>{"
        "fortarget_matrixinrun.target_matrices(){"
        'catch_stage("cuda",LifecycleStage::Launch,||{'
        "kernels::launch_single_qubit(&context,&buffers,len,"
        "target_matrix.target,target_matrix.matrix,)})?;}}"
    )
    if metal.count(chunk) != 1 or cuda.count(loop) != 1:
        raise ValueError("pair dispatch no longer forwards the same target and matrix")
    return """structure Descriptor where
  target : Nat
  packed : Fin 8 → Rat

private def borrowed (descriptors : List Descriptor) := descriptors

-- Project only scalar dispatch attempts. Metal multi-item chunks are excluded.
def metalAttempt (descriptors : List Descriptor) : List Descriptor :=
  match borrowed descriptors with
  | [d] => [⟨d.target, d.packed⟩]
  | _ => []

def cudaAttempts (descriptors : List Descriptor) : List Descriptor :=
  (borrowed descriptors).map (fun d => ⟨d.target, d.packed⟩)
"""


def main(root: Path, captures: Path, out: Path) -> None:
    """Reuse existing active host route checks and proofs; do not emulate a GPU."""
    verification = root / "verification"
    here = verification / "gate-roundoff"
    if bindings(root) != (here / "source.sha256").read_text():
        raise ValueError("changed selected gate roundoff source")
    metal_path = verification / "metal-sequence"
    metal = run_path(str(metal_path / "check.py"))
    metal["_check_serial_facade"]()
    if metal["receipt"]() != (metal_path / "host.sha256").read_text():
        raise ValueError("changed selected Metal sequence")
    fused = metal["_functions"](metal["DISPATCH"], metal["CHUNKS"])
    (out / "ActualMetalSchedule.lean").write_text(
        metal["_lower_pairs"](fused, metal["_unitary_tail"]())
    )
    cuda_path = verification / "cuda-schedule-source"
    cuda = run_path(str(cuda_path / "check_trace.py"))
    if cuda["receipt"](root) != (cuda_path / "host.sha256").read_text():
        raise ValueError("changed selected CUDA sequence")
    (out / "NativeCuda.lean").write_text(
        cuda["lower_swaps"](cuda["swap_tail"](root)) + cuda["lower_diagonal_capability"](root)
    )
    (out / "ActualStoredGpuPair.lean").write_text(
        lower_pair(
            (captures / "cuda-single-pair.ptx").read_text(),
            (captures / "named-single-pair.msl").read_text(),
            lower_dispatch(root),
        )
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
