"""Model the current Rust score operands, not generated MSL or vendor arithmetic."""

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from check_source import _body


def _flat(path: Path, name: str) -> str:
    body = re.sub(r"//[^\n]*", "", _body(path, name))
    return "".join(body[body.index("{") + 1 : body.rindex("}")].split())


def _f32(text: str) -> str:
    (represented,) = struct.unpack("<f", struct.pack("<f", float(text.replace("_", ""))))
    ratio = Fraction(represented)
    return f"({ratio.numerator} / {ratio.denominator})"


def _require(body: str, pattern: str, name: str) -> tuple[str, ...]:
    parsed = re.fullmatch(pattern, body)
    if parsed is None:
        raise ValueError(f"unrecognized Rust Metal terminal {name}")
    return parsed.groups()


def _lower(path: Path) -> str:
    # Interpret the exact source shape, including cursor, both plane loads,
    # the same shot and key at the hash and write, and the first/tie policy.
    mix1, mix2 = _require(
        _flat(path, "mix_u32"),
        r"letmutx=value;x=\(x\^\(x>>16\)\)\*(0x[0-9a-f_]+)u32;"
        r"x=\(x\^\(x>>15\)\)\*(0x[0-9a-f_]+)u32;x\^\(x>>16\)",
        "word mix",
    )
    seed_mix, shot_mix, key_mix = _require(
        _flat(path, "pair_random"),
        r"letmutrandom=mix_u32\(seed\^(0x[0-9a-f_]+)u32\);"
        r"random=mix_u32\(random\^shot\^(0x[0-9a-f_]+)u32\);"
        r"random=mix_u32\(random\^index\^(0x[0-9a-f_]+)u32\);"
        r"ifrandom==0\{random=1;\}random",
        "seed / shot / key",
    )
    number = r"([0-9]+\.[0-9_]+)"
    hi, lo, cap = _require(
        _flat(path, "uniform_from_u32"),
        rf"letmutuniform=\(random>>8\)asf32\*{number}\+\(random&0xff\)asf32\*{number};"
        rf"ifuniform>=1\.0\{{uniform={number};\}}uniform",
        "high/low grid and clamp",
    )
    cutoff, c2, c3, c4, c5, c6 = _require(
        _flat(path, "exponential_from_uniform"),
        rf"ifuniform<{number}\{{letsquare=uniform\*uniform;uniform\+square\*\({number}"
        rf"\+uniform\*\({number}\+uniform\*\({number}\+uniform\*\({number}\+uniform\*{number}"
        r"\)\)\)\)\}else\{-(?:\(1\.0-uniform\))\.ln\(\)\}",
        "small clock and log branches",
    )
    score, comparison = _require(
        _flat(path, "sample_counts_kernel"),
        r"ifABSOLUTE_POS>=shots\{terminate!\(\);\}letmutbest_score=0\.0;letmutselected=len-1;"
        r"letfound_support=RuntimeCell::<bool>::new\(false\);"
        r"letcursor=RuntimeCell::<usize>::new\(0\);whilecursor.read\(\)<len\{"
        r"letindex=cursor.read\(\);letreal=re\[index\];letimag=im\[index\];"
        r"letprobability=real\*real\+imag\*imag;ifprobability>0\.0\{"
        r"letrandom=pair_random\(seed,ABSOLUTE_POSasu32,indexasu32\);"
        r"letuniform=uniform_from_u32\(random\);"
        r"letscore=exponential_from_uniform\(uniform\)([/\*])probability;"
        r"if!found_support.read\(\)\|\|score(<=?)best_score\{"
        r"best_score=score;selected=index;found_support.store\(true\);\}\}"
        r"cursor.store\(index\+1\);\}counts\[selected\].fetch_add\(1u32\);",
        "both-plane mass, live score and selection",
    )
    # The stock whole-file and module identities are authenticated by the
    # ordinary compact verifier before this narrow, inspectable projection.
    return f"""import Mathlib.Algebra.Order.Field.Rat

namespace ActualTerminalScore
abbrev Lane := BitVec 32
def mix (v : Lane) : Lane :=
  let a := (v ^^^ (v >>> 16)) * {mix1}
  let b := (a ^^^ (a >>> 15)) * {mix2}
  b ^^^ (b >>> 16)

def word (seed shot key : Lane) : Lane :=
  let a := mix (seed ^^^ {seed_mix})
  let b := mix (a ^^^ shot ^^^ {shot_mix})
  let c := mix (b ^^^ key ^^^ {key_mix})
  if c = 0 then 1 else c

noncomputable def upper : Rat := {_f32(cap)}
noncomputable def split (word : Nat) : Rat :=
  ↑(word / 256) * {_f32(hi)} + ↑(word % 256) * {_f32(lo)}
noncomputable def unit (r : Rat → Rat) (code : Nat) : Rat :=
  let x := r (split code)
  if x ≥ 1 then upper else x

noncomputable def coefficients : List Rat := [{", ".join(map(_f32, (c2, c3, c4, c5)))}]
noncomputable def constant : Rat := {_f32(c6)}
noncomputable def cutoff : Rat := {_f32(cutoff)}
noncomputable def horner (r : Rat → Rat) (x last : Rat) (cs : List Rat) : Rat :=
  cs.foldr (fun c t => r (c + r (x * t))) last
noncomputable def small (r : Rat → Rat) (x : Rat) : Rat :=
  r (x + r (r (x * x) * horner r x constant coefficients))
noncomputable def clock (r log : Rat → Rat) (x : Rat) : Rat :=
  if x < cutoff then small r x else -log (r (1 - x))

def mass (r : Rat → Rat) (x y : Rat) : Rat := r (r (x*x) + r (y*y))
def score (r : Rat → Rat) (clock mass : Rat) : Rat := r (clock {score} mass)
noncomputable def step (best : Option (Prod Nat Rat)) (key : Nat) (p score : Rat) :
    Option (Prod Nat Rat) :=
  if p > 0 then
    match best with
    | none => some (key, score)
    | some previous => if score {comparison} previous.2 then some (key, score) else best
  else best

noncomputable def selected (r log : Rat → Rat) (seed : Lane) (shot len : Nat)
    (re im : Nat → Rat) : Nat :=
  let best := (List.range len).foldl (fun best key =>
    let p := mass r (re key) (im key)
    let u := unit r (word seed (.ofNat 32 shot) (.ofNat 32 key)).toNat
    step best key p (score r (clock r log u) p)) none
  best.map Prod.fst |>.getD (len - 1)
end ActualTerminalScore
"""


if __name__ == "__main__":
    print(_lower(Path(sys.argv[1])), end="")
