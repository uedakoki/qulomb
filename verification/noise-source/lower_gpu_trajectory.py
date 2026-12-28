"""Lower the shared GPU Kraus statevector action, not the generated machine code."""

import re
import sys
from pathlib import Path

from lower_gpu_density import dynamic_cube, squash

KRAUS = """pub fn apply_kraus_statevector_kernel<F: Float>(
    state_re: &[F], state_im: &[F], output_re: &mut [F], output_im: &mut [F],
    matrix_re: &[F], matrix_im: &[F], targets: &[u32],
    len: usize, dimension: usize, target_count: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len { terminate!(); }
    let mut row = 0usize;
    let mut base = index;
    let mut position = 0usize;
    while position < target_count {
        let target = targets[position] as usize;
        let bit = (index >> target) & 1usize;
        row |= bit << position;
        base -= bit << target;
        position += 1usize;
    }
    let mut real = F::new(0.0f32);
    let mut imaginary = F::new(0.0f32);
    let mut column = 0usize;
    while column < dimension {
        let mut input_index = base;
        let mut target_position = 0usize;
        while target_position < target_count {
            let target = targets[target_position] as usize;
            let bit = (column >> target_position) & 1usize;
            input_index += bit << target;
            target_position += 1usize;
        }
        let matrix_index = row * dimension + column;
        let coefficient_re = matrix_re[matrix_index];
        let coefficient_im = matrix_im[matrix_index];
        let amplitude_re = state_re[input_index];
        let amplitude_im = state_im[input_index];
        real += coefficient_re * amplitude_re @R@ coefficient_im * amplitude_im;
        imaginary += coefficient_re * amplitude_im @I@ coefficient_im * amplitude_re;
        column += 1usize;
    }
    output_re[index] = real;
    output_im[index] = imaginary;
}"""

NORMALIZE = """pub fn normalize_trajectory_state_kernel<F: Float, A: Float + LaunchArg>(
    state_re: &mut [F], state_im: &mut [F], len: usize, inverse_norm: A,
) {
    let index = ABSOLUTE_POS;
    if index >= len { terminate!(); }
    state_re[index] = F::cast_from(A::cast_from(state_re[index]) * inverse_norm);
    state_im[index] = F::cast_from(A::cast_from(state_im[index]) * inverse_norm);
}"""


TERMINAL_STEP = """while node < len {
    let left = node * 2usize;
    let left_probability = probability_tree[left];
    let right_probability = probability_tree[left + 1usize];
    if left_probability <= 0.0 {
        node = left + 1usize;
    } else if right_probability <= 0.0 || threshold < left_probability {
        node = left;
    } else {
        threshold -= left_probability;
        node = left + 1usize;
    }
}"""


LEAVES = """pub fn trajectory_probability_tree_leaves_kernel(
    state_re: &[f32], state_im: &[f32], probability_tree: &mut [f32], len: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len { terminate!(); }
    let real = state_re[index];
    let imaginary = state_im[index];
    probability_tree[len + index] = real * real + imaginary * imaginary;
}"""

TERMINAL = """pub fn sample_trajectory_outcome_kernel(
    probability_tree: &[f32], outcome: &mut [u64], len: usize, threshold: f32,
) {
    if ABSOLUTE_POS != 0usize { terminate!(); }
    let total = probability_tree[1usize];
    if total <= 0.0 || total.is_nan() || total.is_inf() {
        outcome[0] = len as u64;
        terminate!();
    }
    let mut threshold = threshold * total;
    let mut node = 1usize;
    @STEP@
    outcome[0] = (node - len@OFFSET@) as u64;
}"""


def kraus_signs(text: str) -> tuple[str, str]:
    """Read the two multiplication signs from the shared Kraus kernel."""
    src = squash(dynamic_cube(text, "apply_kraus_statevector_kernel"))
    pattern = re.escape(squash(KRAUS)).replace("@R@", r"([+-])").replace("@I@", r"([+-])")
    if not (shape := re.fullmatch(pattern, src)):
        raise ValueError("unsupported GPU trajectory Kraus action")
    return shape[1], shape[2]


def lower(text: str) -> str:
    """Reject unmatched guards or dataflow and retain both multiplication signs."""
    signs = kraus_signs(text)
    norm = squash(dynamic_cube(text, "normalize_trajectory_state_kernel"))
    if norm != squash(NORMALIZE):
        raise ValueError("unsupported GPU trajectory normalization")
    leaves = squash(dynamic_cube(text, "trajectory_probability_tree_leaves_kernel"))
    if leaves != squash(LEAVES):
        raise ValueError("unsupported GPU trajectory leaf placement")
    terminal = squash(dynamic_cube(text, "sample_trajectory_outcome_kernel"))
    terminal_shape = re.escape(squash(TERMINAL.replace("@STEP@", TERMINAL_STEP))).replace(
        "@OFFSET@", r"(\+1usize)?"
    )
    if not (decoded := re.fullmatch(terminal_shape, terminal)):
        raise ValueError("unsupported GPU trajectory terminal control or decode")
    offset = " + 1" if decoded[1] else ""
    real, imag = ("add" if sign == "+" else "sub" for sign in signs)
    return f"""import Std
namespace NativeTrajectory
def row (output : Nat) (targets : List Nat) : Nat :=
  (targets.zipIdx 0).foldl (fun a (q,j) =>
    a ||| (((output >>> q) &&& 1) <<< j)) 0
def clear (output : Nat) (targets : List Nat) : Nat :=
  targets.foldl (fun a q => a - (((output >>> q) &&& 1) <<< q)) output
def input (column : Nat) (targets : List Nat) (base : Nat) : Nat :=
  (targets.zipIdx 0).foldl (fun a (q,j) => a + (((column >>> j) &&& 1) <<< q)) base
def update {{F : Type}} (add sub mul : F → F → F) (a k v : Prod F F) : Prod F F :=
  (add a.1 ({real} (mul k.1 v.1) (mul k.2 v.2)),
   add a.2 ({imag} (mul k.1 v.2) (mul k.2 v.1)))
def effect {{F : Type}} (len dim index : Nat) (targets : List Nat) (zero : F)
    (add sub mul : F → F → F) (state matrix : Nat → Prod F F) :
    Option (Prod Nat (Prod F F)) :=
  if index < len then
    let p := row index targets
    let base := clear index targets
    some (index, (List.range dim).foldl (fun a c =>
      update add sub mul a (matrix (p*dim+c)) (state (input c targets base))) (zero,zero))
  else none
def normalize {{F : Type}} (len index : Nat) (mul : F → F → F) (scale : F)
    (state : Nat → Prod F F) : Option (Prod Nat (Prod F F)) :=
  if index < len then some (index, (mul (state index).1 scale, mul (state index).2 scale))
  else none
def terminalStep {{F : Type}} (nonPositive : F → Bool) (less : F → F → Bool)
    (sub : F → F → F) (node : Nat) (left right threshold : F) : Prod Nat F :=
  if nonPositive left then (node*2+1,threshold)
  else if nonPositive right || less threshold left then (node*2,threshold)
  else (node*2+1,sub threshold left)
def terminalLeafSlot (len index : Nat) : Nat := len + index
def terminalStart {{F : Type}} (mul : F → F → F) (draw : F) (mass : Nat → F) : Prod Nat F :=
  (1, mul draw (mass 1))
def terminalActive (node len : Nat) : Bool := decide (node < len)
def terminalKey (node len : Nat) : Nat := node - len{offset}
end NativeTrajectory"""


if __name__ == "__main__":
    print(lower(Path(sys.argv[1]).read_text()))
