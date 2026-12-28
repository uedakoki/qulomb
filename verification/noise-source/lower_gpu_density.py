"""Lower the checked CubeCL density cell before compiler/device translation."""

import re
import sys
from pathlib import Path


def extract(text: str, name: str) -> str:
    """Return one brace-balanced audited kernel including its signature."""
    matches = list(
        re.finditer(
            rf"\b(?:pub(?:\(super\))? )?(?:const )?fn {name}"
            rf"(?:<[^<>;{{}}]*(?:<[^<>;{{}}]*>[^<>;{{}}]*)*>)?\(",
            text,
        )
    )
    if len(matches) != 1:
        raise ValueError(f"expected one {name}")
    (opening,) = matches
    start = text.index("{", opening.end())
    balance = 1
    for end in range(start + 1, len(text)):
        balance += (text[end] == "{") - (text[end] == "}")
        if balance == 0:
            return text[opening.start() : end + 1]
    raise ValueError(f"unbalanced {name}")


def squash(text: str) -> str:
    """Ignore only whitespace/comment formatting of the accepted Rust subset."""
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", text))


# Pin the CubeCL entry annotations as well as the code that they wrap.
def dynamic_cube(text: str, name: str) -> str:
    """Require actual dynamic-width launch by the CubeCL macro."""
    declaration = extract(text, name)
    prefix = text[: text.index(declaration)]
    if not squash(prefix).endswith('#[cube(launch_unchecked,address_type="dynamic")]'):
        raise ValueError(f"unsupported {name} CubeCL launch annotation")
    return declaration


# All reads of a shared plane, bounds, loop stops, additions and writes are
# accounted for, including the optional-index guards on padded lanes.
BITS = """fn replace_density_local_bits(
    output_index: usize, local_index: usize, targets: &[u32], arity: usize,
) -> usize {
    let mut input_index = output_index;
    let mut position = 0usize;
    while position < arity {
        let qubit = targets[position] as usize;
        let mask = 1usize << qubit;
        let output_bit = (output_index >> qubit) & 1usize;
        let input_bit = (local_index >> position) & 1usize;
        if output_bit != input_bit { input_index ^= mask; }
        position += 1usize;
    }
    input_index
}"""
BODY = """pub fn kraus_density_kernel<F: Float>(
    input_re: &[F], input_im: &[F], output_re: &mut [F], output_im: &mut [F],
    targets: &[u32], kraus_re: &[F], kraus_im: &[F],
    len: usize, arity: usize, dimension: usize, operator_count: usize, #[comptime] accumulate: bool,
) {
    let index = ABSOLUTE_POS;
    if index >= len * len { terminate!(); }
    let row = index / len;
    let column = index % len;
    let mut local_row = 0usize;
    let mut local_column = 0usize;
    let mut position = 0usize;
    while position < arity {
        let qubit = targets[position] as usize;
        local_row |= ((row >> qubit) & 1usize) << position;
        local_column |= ((column >> qubit) & 1usize) << position;
        position += 1usize;
    }
    let mut sum_re = F::new(0.0_f32);
    let mut sum_im = F::new(0.0_f32);
    let operator_stride = dimension * dimension;
    let mut operator = 0usize;
    while operator < operator_count {
        let operator_offset = operator * operator_stride;
        let mut input_local_row = 0usize;
        while input_local_row < dimension {
            let source_row = replace_density_local_bits(row, input_local_row, targets, arity);
            let left_index = operator_offset + local_row * dimension + input_local_row;
            let left_re = kraus_re[left_index];
            let left_im = kraus_im[left_index];
            let source_row_offset = source_row * len;
            let mut input_local_column = 0usize;
            while input_local_column < dimension {
                let source_column =
                    replace_density_local_bits(column, input_local_column, targets, arity);
                let source_index = source_row_offset + source_column;
                let right_index = operator_offset + local_column * dimension + input_local_column;
                let right_re = kraus_re[right_index];
                let right_im = kraus_im[right_index];
                let product_re =
                    left_re * input_re[source_index] @R@ left_im * input_im[source_index];
                let product_im =
                    left_re * input_im[source_index] @I@ left_im * input_re[source_index];
                sum_re += product_re * right_re @OR@ product_im * right_im;
                sum_im += product_im * right_re @OI@ product_re * right_im;
                input_local_column += 1usize;
            }
            input_local_row += 1usize;
        }
        operator += 1usize;
    }
    if accumulate {
        output_re[index] += sum_re;
        output_im[index] += sum_im;
    } else {
        output_re[index] = sum_re;
        output_im[index] = sum_im;
    }
}"""

DIAGONAL = """pub fn density_diagonal_kernel<F: Float>(
    rho_re: &[F], diagonal: &mut [F], len: usize) {
    let index = ABSOLUTE_POS;
    if index >= len { terminate!(); }
    diagonal[index] = rho_re[index * len + index];
}"""


def lower(text: str) -> str:
    """Produce the parameterized operation, retaining distinct round sites."""
    if squash(extract(text, "replace_density_local_bits")) != squash(BITS):
        raise ValueError("unsupported GPU density target replacement")
    if squash(dynamic_cube(text, "density_diagonal_kernel")) != squash(DIAGONAL):
        raise ValueError("unsupported GPU density diagonal read")
    expr = re.escape(squash(BODY))
    for mark in ("@R@", "@I@", "@OR@", "@OI@"):
        expr = expr.replace(re.escape(mark), r"([+-])")
    match = re.fullmatch(expr, squash(dynamic_cube(text, "kraus_density_kernel")))
    if not match:
        raise ValueError("unsupported GPU density cell source")
    r, i, orr, oi = ("add" if s == "+" else "sub" for s in match.groups())
    return f"""import Std
namespace NativeDensityCell
def update {{F : Type}} (add sub mul : F → F → F)
    (acc left source right : Prod F F) : Prod F F :=
  let intermediateRe := {r} (mul left.1 source.1) (mul left.2 source.2)
  let intermediateIm := {i} (mul left.1 source.2) (mul left.2 source.1)
  (add acc.1 ({orr} (mul intermediateRe right.1) (mul intermediateIm right.2)),
   add acc.2 ({oi} (mul intermediateIm right.1) (mul intermediateRe right.2)))

def extractBits (index : Nat) (targets : List Nat) : Nat :=
  (targets.zipIdx 0).foldl (fun acc (q,j) =>
    acc ||| (((index >>> q) &&& 1) <<< j)) 0

def replaceBits (output localIndex : Nat) (targets : List Nat) : Nat :=
  (targets.zipIdx 0).foldl (fun acc (q,j) =>
    if ((output >>> q) &&& 1) ≠ ((localIndex >>> j) &&& 1)
    then acc ^^^ (1 <<< q) else acc) output

def addresses (len dim index op innerRow innerCol : Nat) (targets : List Nat) :
    Prod Nat (Prod Nat Nat) :=
  let row := index / len
  let col := index % len
  let k := op * (dim * dim)
  (k + extractBits row targets * dim + innerRow,
    replaceBits row innerRow targets * len + replaceBits col innerCol targets,
    k + extractBits col targets * dim + innerCol)

def walk (dim ops : Nat) : List (Prod Nat (Prod Nat Nat)) :=
  (List.range ops).flatMap (fun op => (List.range dim).flatMap (fun r =>
    (List.range dim).map (fun c => (op,r,c))))

def effects {{F : Type}} (len dim ops index : Nat) (targets : List Nat)
    (zero : F) (add sub mul : F → F → F)
    (input kraus : Nat → Prod F F) : Option (Prod Nat (Prod F F)) :=
  if index < len*len then
    some (index,(walk dim ops).foldl (fun acc (op,r,c) =>
      let (l,s,t) := addresses len dim index op r c targets
      update add sub mul acc (kraus l) (input s) (kraus t)) (zero,zero))
  else none

def diagonalRead {{F : Type}} (len index : Nat) (rhoRe : Nat → F) : Option (Prod Nat F) :=
  if index < len then some (index,rhoRe (index*len+index)) else none
end NativeDensityCell"""


if __name__ == "__main__":
    print(lower(Path(sys.argv[1]).read_text()))
