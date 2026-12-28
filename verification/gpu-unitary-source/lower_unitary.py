# ruff: noqa: RUF001  # Lean product type syntax in the output.
"""Strict source binding for the real arbitrary-arity CubeCL statevector kernel."""

import re
import sys
from pathlib import Path

from lower_gpu_density import dynamic_cube, squash

BODY = """pub fn apply_unitary_kernel<F: Float>(
    input_re: &[F], input_im: &[F], output_re: &mut [F], output_im: &mut [F],
    matrix_re: &[F], matrix_im: &[F], target_masks_low: &[u32], target_masks_high: &[u32],
    len: usize, arity: usize, dim: usize,
) {
    if ABSOLUTE_POS >= len { terminate!(); }
    let output_index = ABSOLUTE_POS;
    let mut output_local = 0usize;
    let mut target_index = 0usize;
    while target_index < arity {
        let mask = (target_masks_low[target_index] as u64
            | ((target_masks_high[target_index] as u64) << 32)) as usize;
        if (output_index & mask) != 0 { output_local |= 1usize << target_index; }
        target_index += 1;
    }
    let mut sum_re = F::new(0.0f32);
    let mut sum_im = F::new(0.0f32);
    let mut source_local = 0usize;
    while source_local < dim {
        let mut source_index = output_index;
        let mut bit_index = 0usize;
        while bit_index < arity {
            let mask = (target_masks_low[bit_index] as u64
                | ((target_masks_high[bit_index] as u64) << 32)) as usize;
            let output_bit = (output_local >> bit_index) & 1usize;
            let source_bit = (source_local >> bit_index) & 1usize;
            if output_bit != source_bit { source_index ^= mask; }
            bit_index += 1;
        }
        let matrix_index = output_local * dim + source_local;
        let coefficient_re = matrix_re[matrix_index];
        let coefficient_im = matrix_im[matrix_index];
        let value_re = input_re[source_index];
        let value_im = input_im[source_index];
        sum_re += coefficient_re * value_re @R@ coefficient_im * value_im;
        sum_im += coefficient_re * value_im @I@ coefficient_im * value_re;
        source_local += 1;
    }
    output_re[output_index] = sum_re;
    output_im[output_index] = sum_im;
}"""


def lower(path: Path, *, captured: bool = False) -> str:
    """Read exact Rust shape and preserve the observed signed accumulator ops."""
    text = path.read_text()
    if squash(text[: text.index("#[cube")]) != "#![allow(missing_docs)]usecubecl::prelude::*;":
        raise ValueError("unverified CubeCL module prelude")
    expected = BODY
    if captured:
        expected = expected.replace("<F: Float>", "").replace("[F]", "[f32]")
        expected = expected.replace("F::new(0.0f32)", "0.0")
    shape = re.escape(squash(expected))
    for mark in ("@R@", "@I@"):
        shape = shape.replace(re.escape(mark), r"([+-])")
    match = re.fullmatch(shape, squash(dynamic_cube(text, "apply_unitary_kernel")))
    if not match:
        raise ValueError("unsupported unitary guard, upload identifiers or loop body")
    real, imag = ("add" if x == "+" else "sub" for x in match.groups())
    return f"""import Std
namespace NativeUnitary

-- maskAt is the real host-uploaded (low|high<<32) position mask, restricted
-- to an admitted width in the machine-address theorem.
def pack (out : Nat) (masks : List Nat) : Nat :=
  (masks.zipIdx 0).foldl (fun acc (mask,j) =>
    if out &&& mask ≠ 0 then acc ||| (1 <<< j) else acc) 0

def replace (out col : Nat) (masks : List Nat) : Nat :=
  let row := pack out masks
  (masks.zipIdx 0).foldl (fun acc (mask,j) =>
    if ((row >>> j) &&& 1) ≠ ((col >>> j) &&& 1) then acc ^^^ mask else acc) out

def locations (out dim col : Nat) (masks : List Nat) : Nat × Nat :=
  (pack out masks * dim + col, replace out col masks)

def update {{F : Type}} (add sub mul : F → F → F)
    (acc coefficient value : F × F) : F × F :=
  (add acc.1 ({real} (mul coefficient.1 value.1) (mul coefficient.2 value.2)),
   add acc.2 ({imag} (mul coefficient.1 value.2) (mul coefficient.2 value.1)))

def execute {{F : Type}} (len dim out : Nat) (masks : List Nat) (zero : F)
    (add sub mul : F → F → F) (matrix input : Nat → F × F) : Option (Nat × (F × F)) :=
  if out < len then some (out,
    (List.range dim).foldl (fun acc col =>
      let (entry, src) := locations out dim col masks
      update add sub mul acc (matrix entry) (input src)) (zero,zero))
  else none

end NativeUnitary"""


if __name__ == "__main__":
    if sys.argv[2:] not in ([], ["--captured-f32"]):
        raise ValueError("expected a kernel path and optional --captured-f32")
    print(lower(Path(sys.argv[1]), captured=bool(sys.argv[2:])))
