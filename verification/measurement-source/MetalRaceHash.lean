import Std

namespace MetalRaceHash
abbrev Lane := BitVec 32

def fold16 (x : Lane) : Lane := x ^^^ (x >>> 16)
def fold15 (x : Lane) : Lane := x ^^^ (x >>> 15)
def unfold15 (x : Lane) : Lane := x ^^^ (x >>> 15) ^^^ (x >>> 30)
def mix (x : Lane) : Lane :=
  fold16 (fold15 (fold16 x * 0x7feb352d) * 0x846ca68b)

def unmix (y : Lane) : Lane :=
  fold16 (unfold15 (fold16 y * 0x43021123) * 0x1d69e2a5)

theorem fold16_inverse (x : Lane) : fold16 (fold16 x) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  have high : 32 ≤ 16 + (16 + i) := by omega
  simp [fold16, BitVec.getLsbD_of_ge x _ high]

theorem shift15_inverse (x : Lane) : unfold15 (fold15 x) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  have high : 32 ≤ 15 + (30 + i) := by omega
  have mid : 15 + (15 + i) = 30 + i := by omega
  simp only [unfold15, fold15, BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight,
    BitVec.getLsbD_of_ge x _ high, mid]
  cases x.getLsbD i <;> cases x.getLsbD (15+i) <;> cases x.getLsbD (30+i) <;> rfl

theorem mix_inverse (x : Lane) : unmix (mix x) = x := by
  have a : (0x7feb352d : Lane) * 0x1d69e2a5 = 1 := by decide
  have b : (0x846ca68b : Lane) * 0x43021123 = 1 := by decide
  have ha (z : Lane) : z * 0x7feb352d * 0x1d69e2a5 = z := by
    rw [BitVec.mul_assoc, a]
    exact BitVec.mul_one z
  have hb (z : Lane) : z * 0x846ca68b * 0x43021123 = z := by
    rw [BitVec.mul_assoc, b]
    exact BitVec.mul_one z
  simp only [mix, unmix, fold16_inverse, hb, shift15_inverse, ha]

def raw (seed shot basis : Lane) : Lane :=
  let round1 := mix (seed ^^^ 0x9e3779b9)
  let round2 := mix (round1 ^^^ shot ^^^ 0x243f6a88)
  mix (round2 ^^^ basis ^^^ 0x85ebca6b)

def code (x : Lane) : Lane := if x = 0 then 1 else x

theorem different_bases_cannot_reuse_raw_code (seed shot i j : Lane)
    (distinct : i ≠ j) : raw seed shot i ≠ raw seed shot j := by
  intro eq
  have both := congrArg unmix eq
  unfold raw at both
  simp only [mix_inverse] at both
  have cancel : ∀ a b c d : Lane, a ^^^ b ^^^ c = a ^^^ d ^^^ c → b = d := by
    intro a b c d e
    exact (BitVec.xor_right_inj a).mp ((BitVec.xor_left_inj c).mp e)
  exact distinct (cancel _ _ _ _ both)

theorem no_joint_equal_code_above_one (seed shot i j v : Lane) (distinct : i ≠ j)
    (notOne : v ≠ 1) :
    ¬ (code (raw seed shot i) = v ∧ code (raw seed shot j) = v) := by
  rintro ⟨left, right⟩
  have rawEq (x : Lane) (h : code x = v) : x = v := by
    unfold code at h
    split at h
    · exact False.elim (notOne h.symm)
    · exact h
  exact different_bases_cannot_reuse_raw_code seed shot i j distinct
    ((rawEq _ left).trans (rawEq _ right).symm)

#print axioms mix_inverse
#print axioms different_bases_cannot_reuse_raw_code
#print axioms no_joint_equal_code_above_one
end MetalRaceHash
