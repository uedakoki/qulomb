"""Check the live producer operands independently of historical capture identity."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from check_host import check_pair_launch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("crates/qulomb-core/src")
sys.path[:0] = [
    str(ROOT / "verification" / d)
    for d in ("metal-sequence", "noise-source", "cuda-schedule-source")
]
from check_shot_admission import check_unitary_width  # noqa: E402
from lower_gpu_density_host import check as check_density  # noqa: E402
from lower_mixed import scalar_stores  # noqa: E402

CUDA = "simulator/runtime/cuda/kernels.rs"
METAL = "simulator/metal/dispatch.rs"


def check_live(root: Path) -> None:
    """Run the same operand checks used by the individual source proofs."""
    src = root / SOURCE
    check_pair_launch(src)
    check_unitary_width((src / CUDA).read_text(), (src / METAL).read_text())
    check_density(root)


class HostSourceTests(unittest.TestCase):
    """Require the intended producer check to reject each single edit."""

    def test_scalar_product_rounding(self) -> None:
        """Reject a lost rounding boundary or a changed FMA addend."""
        source = (ROOT / SOURCE / "kernels/single_qubit.rs").read_text()
        self.assertEqual(len(scalar_stores(source)), 4)
        original = "fma(m00_re, a0_re, F::new(-0.0f32))"
        self.assertEqual(source.count(original), 1)
        for changed in (
            "m00_re * a0_re",
            original.replace("-0.0", "0.0"),
            original.replace("-0.0", "1.0"),
        ):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "scalar store"):
                scalar_stores(source.replace(original, changed))

    def test_reject_changed_stride_or_density(self) -> None:
        """Exercise width, conversion and density product independently."""
        metal_call = "LogicalIndexLanes::from_u64(value)"
        cuda_call = "logical_lanes_u64(value as u64)"
        wrong_stride = "let value = if value == 2 { 1 } else { value };\n    "
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            shutil.copytree(ROOT / SOURCE, root / SOURCE)
            check_live(root)
            for relative, call, replacement, error in (
                (
                    METAL,
                    "apply_single_qubit_kernel::launch_unchecked::<f32>(",
                    "apply_single_qubit_kernel::launch_unchecked::<f64>(",
                    "changed selected host launch",
                ),
                (
                    "kernels/single_qubit.rs",
                    "m00_re: F,",
                    "m00_re: f32,",
                    "kernel argument types or order changed",
                ),
                (
                    "simulator/metal/resource.rs",
                    metal_call,
                    wrong_stride + metal_call,
                    "Metal lane binding",
                ),
                (
                    METAL,
                    "len.max(matrix_re.len())",
                    "len.min(matrix_re.len())",
                    "required_address_type",
                ),
                (
                    CUDA,
                    "len.max(resources.matrix_elements)",
                    "len.min(resources.matrix_elements)",
                    "len.max",
                ),
                (CUDA, cuda_call, wrong_stride + cuda_call, "CUDA stride lane binding"),
                (
                    CUDA,
                    "let matrix_elements = dimension",
                    "let matrix_elements = len",
                    "CUDA selected width and launch",
                ),
            ):
                with self.subTest(relative=relative, call=call):
                    path = root / SOURCE / relative
                    text = path.read_text()
                    self.assertEqual(text.count(call), 1)
                    path.write_text(text.replace(call, replacement))
                    try:
                        with self.assertRaisesRegex(ValueError, error):
                            check_live(root)
                    finally:
                        path.write_text(text)


if __name__ == "__main__":
    unittest.main()
