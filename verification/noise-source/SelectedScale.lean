import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace SelectedScale

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def p2 (e : ℤ) : F := (2 : F)^e

local notation "P₂" => p2 (F := F)


private theorem p2_pos (e : ℤ) : 0 < P₂ e := zpow_pos (by norm_num) _

private theorem p2_add (a b : ℤ) : P₂ (a+b) = P₂ a * P₂ b :=
  zpow_add₀ (by norm_num) _ _

private theorem p2_mono : Monotone P₂ :=
  (zpow_right_strictMono₀ (by norm_num : (1 : F) < 2)).monotone

omit [LinearOrder F] [IsStrictOrderedRing F] in
private theorem p2_zero : P₂ 0 = 1 := by simp [p2]
omit [LinearOrder F] [IsStrictOrderedRing F] in
private theorem p2_one : P₂ 1 = 2 := by simp [p2]

-- Positive binary64 payloads. Subnormal significands are allowed at the
-- smallest exponent only. A mathematical root need not be representable.
def Positive64 (x : F) : Prop :=
  ∃ e m : ℤ, -1022 ≤ e ∧ e ≤ 1023 ∧ 0 < m ∧ m < 2^53 ∧
    (e = -1022 ∨ 2^52 ≤ m) ∧ x = (m : F) * P₂ (e-52)

def Nearest64 (x y : F) : Prop :=
  Positive64 y ∧ ∀ z, Positive64 z → |y-x| ≤ |z-x|

def unitRoundoff : F := P₂ (-53)

omit [LinearOrder F] [IsStrictOrderedRing F] in
private theorem p2_nat (n : ℕ) : P₂ (n : ℤ) = (2 : F)^n := zpow_natCast _ _

omit [LinearOrder F] [IsStrictOrderedRing F] in
private theorem castPow (n : ℕ) : P₂ (n : ℤ) = (((2:ℤ)^n : ℤ) : F) := by
  rw [p2_nat,Int.cast_pow,Int.cast_ofNat]

private theorem repr_power (e : ℤ) (lo : -1022 ≤ e) (hi : e ≤ 1023) :
    Positive64 (P₂ e) := by
  refine ⟨e,2^52,lo,hi,by norm_num,by norm_num,Or.inr (by rfl),?_⟩
  have a : P₂ e = P₂ (52+(e-52)) := by congr 1; omega
  calc
    P₂ e = P₂ (52+(e-52)) := a
    _ = P₂ 52 * P₂ (e-52) := p2_add _ _
    _ = (((2 : ℤ)^52 : ℤ) : F) * P₂ (e-52) := by rw [show (52 : ℤ) = (52 : ℕ) by decide,castPow]

theorem represented_bounds {x : F} (h : Positive64 x) :
    P₂ (-1074) ≤ x ∧ x < P₂ 1024 := by
  obtain ⟨e,m,lo,hi,mPos,mHi,_,rfl⟩ := h
  have min : P₂ (-1074) ≤ P₂ (e-52) := p2_mono (by omega)
  have hm : (1 : F) ≤ (m : F) := by exact_mod_cast (show (1 : ℤ) ≤ m by omega)
  have low : P₂ (-1074) ≤ (m : F)*P₂ (e-52) := by
    exact min.trans (by simpa using mul_le_mul_of_nonneg_right hm (p2_pos _).le)
  have max : P₂ (e+1) ≤ P₂ 1024 := p2_mono (by omega)
  have pow : P₂ (e+1) = P₂ 53*P₂ (e-52) := by
    rw [← p2_add]; congr 1; omega
  have mm : (m : F) < P₂ 53 := by
    unfold p2
    rw [show (53 : ℤ) = (53 : ℕ) by norm_num, zpow_natCast]
    exact_mod_cast mHi
  exact ⟨low, ((mul_lt_mul_of_pos_right mm (p2_pos _)).trans_eq pow.symm).trans_le max⟩

private theorem nearest_bracket {lo x hi y : F} (h : Nearest64 x y)
    (l : Positive64 lo) (u : Positive64 hi) (xl : lo ≤ x) (xu : x ≤ hi) :
    lo ≤ y ∧ y ≤ hi := by
  constructor
  · by_contra! bad
    have hl := h.2 _ l
    rw [abs_of_nonpos (by linarith : y-x ≤ 0), abs_of_nonpos (by linarith : lo-x ≤ 0)] at hl
    linarith
  · by_contra! bad
    have hu := h.2 _ u
    rw [abs_of_nonneg (by linarith : 0 ≤ y-x), abs_of_nonneg (by linarith : 0 ≤ hi-x)] at hu
    linarith

-- Same finite dyadic grid argument as CpuDenseRoundoff, but over
-- any ordered field so an ideal positive root need not be rational.
private theorem nearest_nat (n : ℕ) (x : F) (lo : 0 ≤ x) (hi : x ≤ n) :
    ∃ i : ℕ, i ≤ n ∧ |(i : F)-x| ≤ 1/2 := by
  induction n with
  | zero =>
    exact ⟨0,le_rfl,abs_le.mpr (by push_cast at hi ⊢; constructor <;> linarith)⟩
  | succ n ih =>
    by_cases before : x ≤ n
    · obtain ⟨i,small,close⟩ := ih before
      exact ⟨i,small.step,close⟩
    · push_cast at hi ⊢
      by_cases lower : x ≤ (n : F)+1/2
      · exact ⟨n,Nat.le_succ _,abs_le.mpr (by constructor <;> linarith)⟩
      · exact ⟨n+1,le_rfl,abs_le.mpr (by push_cast; constructor <;> linarith)⟩

private theorem cover (a : ℤ) (n : ℕ) {x : F}
    (hlo : P₂ a ≤ x) (hhi : x ≤ P₂ (a+(n : ℤ))) :
    ∃ b : ℤ, a ≤ b ∧ b ≤ a+(n : ℤ) ∧ P₂ b ≤ x ∧ x ≤ P₂ (b+1) := by
  induction n with
  | zero =>
    exact ⟨a,le_rfl,by simp,hlo, (by simpa using hhi : x ≤ P₂ a).trans
      (p2_mono (by omega))⟩
  | succ n ih =>
    by_cases old : x ≤ P₂ (a+(n : ℤ))
    · obtain ⟨b,ba,bb,bl,bh⟩ := ih old
      exact ⟨b,ba,by omega,bl,bh⟩
    · refine ⟨a+(n : ℤ),by omega,by omega,(lt_of_not_ge old).le,?_⟩
      simpa [Int.natCast_succ,add_assoc] using hhi

private theorem nearest_at_binade {b : ℤ} {x y : F}
    (blo : -1022 ≤ b) (bhi : b+1 ≤ 1023)
    (xl : P₂ b ≤ x) (xh : x ≤ P₂ (b+1)) (h : Nearest64 x y) :
    |y-x| ≤ unitRoundoff*x := by
  let d := P₂ (b-52)
  have ds : 0 < d := p2_pos _
  have lower : P₂ b = ((2:ℤ)^52 : ℤ)*d := by
    have a := p2_add (F := F) 52 (b-52)
    have b' : 52+(b-52) = b := by omega
    rw [b'] at a
    rw [show (52 : ℤ) = (52 : ℕ) by decide, castPow] at a
    exact a
  have upper : P₂ (b+1) = ((2:ℤ)^53 : ℤ)*d := by
    have a := p2_add (F := F) 53 (b-52)
    have b' : 53+(b-52) = b+1 := by omega
    rw [b'] at a
    rw [show (53 : ℤ) = (53 : ℕ) by decide, castPow] at a
    exact a
  have dlow : (((2:ℤ)^52 : ℤ) : F) ≤ x/d := (le_div_iff₀ ds).mpr (lower ▸ xl)
  have dhi : x/d ≤ (((2:ℤ)^53 : ℤ) : F) := (div_le_iff₀ ds).mpr (upper ▸ xh)
  let baseline : F := ((2 : ℕ)^52 : ℕ)
  have baselineInt : baseline = (((2 : ℤ)^52 : ℤ) : F) := by simp only [baseline,Nat.cast_pow,Nat.cast_ofNat,Int.cast_pow,Int.cast_ofNat]
  have upperTwice : (((2:ℤ)^53 : ℤ) : F) = baseline + baseline := by
    rw [baselineInt]
    push_cast
    ring
  obtain ⟨i,ilim,inear⟩ := nearest_nat (2^52) (x/d-baseline)
    (by rw [baselineInt]; linarith) (by change x/d-baseline ≤ baseline; linarith)
  let k : ℤ := 2^52 + i
  have klow : (2 : ℤ)^52 ≤ k := by dsimp [k]; omega
  have khi : k ≤ (2 : ℤ)^53 := by dsimp [k]; norm_num at ilim ⊢; omega
  have close : |(k : F)-x/d| ≤ 1/2 := by
    simp only [k, Int.cast_add, Int.cast_natCast]
    rw [← baselineInt, show baseline+(i : F)-x/d = (i : F)-(x/d-baseline) by ring]
    exact inear
  let z := (k : F)*d
  have zrepr : Positive64 z := by
    rcases lt_or_eq_of_le khi with below | equal
    · exact ⟨b,k,blo,by omega,by omega,below,Or.inr klow,rfl⟩
    · have zeq : z = P₂ (b+1) := by rw [upper]; simp [z,equal]
      rw [zeq]
      exact repr_power (b+1) (by omega) bhi
  have zgap : |z-x| ≤ d/2 := by
    have e : z-x = ((k : F)-x/d)*d := by
      dsimp [z]
      rw [sub_mul,div_mul_cancel₀ x ds.ne']
    rw [e,abs_mul,abs_of_pos ds]
    rw [show d/2 = (1/2)*d by ring]
    exact mul_le_mul_of_nonneg_right close ds.le
  have quantum : d/2 = unitRoundoff*P₂ b := by
    have a := p2_add (F := F) (b-53) 1
    have b' : b-53+1 = b-52 := by omega
    rw [b',p2_one] at a
    have c := p2_add (F := F) (-53) b
    have c' : -53+b = b-53 := by omega
    rw [c'] at c
    dsimp [d,unitRoundoff]
    linarith
  rw [quantum] at zgap
  exact ((h.2 _ zrepr).trans zgap).trans (mul_le_mul_of_nonneg_left xl (p2_pos _).le)

private theorem nearest_relative {x y : F}
    (lo : P₂ (-537) ≤ x) (hi : x ≤ P₂ 537) (h : Nearest64 x y) :
    |y-x| ≤ unitRoundoff*x := by
  obtain ⟨b,blo,bhi,xlo,xhi⟩ := cover (-537) 1074 lo (by simpa using hi)
  exact nearest_at_binade (by omega) (by omega) xlo xhi h

private theorem sq_p2 (a : ℤ) : (P₂ a)^2 = P₂ (a+a) := by
  rw [p2_add,pow_two]

private theorem sqrt_bracket {p q : F} (hp : Positive64 p) (hq : 0 ≤ q)
    (square : q^2 = p) : P₂ (-537) ≤ q ∧ q ≤ P₂ 512 := by
  obtain ⟨hlo,hhi⟩ := represented_bounds hp
  have lowSquare : (P₂ (-537))^2 = P₂ (-1074) := by rw [sq_p2]; congr 1
  have highSquare : (P₂ 512)^2 = P₂ 1024 := by rw [sq_p2]; congr 1
  constructor
  · by_contra! h
    have contrary := mul_self_lt_mul_self hq h
    rw [← pow_two,← pow_two,square,lowSquare] at contrary
    exact (not_lt_of_ge hlo) contrary
  · by_contra! h
    have contrary := mul_self_lt_mul_self (p2_pos (F:=F) 512).le h
    rw [← pow_two,← pow_two,square,highSquare] at contrary
    exact (not_lt_of_ge contrary.le) hhi

private theorem reciprocal_inverse (b : ℤ) : 1/P₂ b = P₂ (-b) := by
  have prod : P₂ b*P₂ (-b) = 1 := by rw [← p2_add,add_neg_cancel,p2_zero]
  apply (div_eq_iff (p2_pos b).ne').mpr
  simpa [mul_comm] using prod.symm

private theorem reciprocal_bracket {r : F} (lo : P₂ (-537) ≤ r) (hi : r ≤ P₂ 512) :
    P₂ (-512) ≤ 1/r ∧ 1/r ≤ P₂ 537 := by
  have pos : 0 < r := (p2_pos _).trans_le lo
  have a : 1/P₂ 512 ≤ 1/r := by
    rw [div_le_div_iff₀ (p2_pos _) pos]
    simpa using hi
  have b : 1/r ≤ 1/P₂ (-537) := by
    rw [div_le_div_iff₀ pos (p2_pos _)]
    simpa using lo
  rw [reciprocal_inverse] at a b
  exact ⟨by simpa using a,by simpa using b⟩

-- r is the nearest normal result of sqrt(p); s is the nearest normal
-- reciprocal of that r, not a single rounding of 1/sqrt(p). A correctly
-- rounded target with gradual underflow implies these weaker nearest
-- premises; the inequalities do not depend on tie parity.
theorem normalized_scale {p q r s : F}
    (pRepr : Positive64 p) (qNonneg : 0 ≤ q) (qSquared : q^2=p)
    (root : Nearest64 q r) (recip : Nearest64 (1/r) s) :
    P₂ (-537) ≤ r ∧ r ≤ P₂ 512 ∧
      P₂ (-512) ≤ s ∧ s ≤ P₂ 537 ∧
      |s-1/q| ≤ (2*unitRoundoff/(1-unitRoundoff))/q := by
  have ⟨qlo,qhi⟩ := sqrt_bracket pRepr qNonneg qSquared
  have qpos : 0 < q := (p2_pos _).trans_le qlo
  have ⟨rlo,rhi⟩ := nearest_bracket root (repr_power (-537) (by omega) (by omega))
    (repr_power 512 (by omega) (by omega)) qlo qhi
  have rpos : 0 < r := (p2_pos _).trans_le rlo
  have ⟨ilo,ihi⟩ := reciprocal_bracket rlo rhi
  have ⟨slo,shi⟩ := nearest_bracket recip (repr_power (-512) (by omega) (by omega))
    (repr_power 537 (by omega) (by omega)) ilo ihi
  have er := nearest_relative qlo (qhi.trans (p2_mono (by omega : (512:ℤ) ≤ 537))) root
  have es := nearest_relative ((p2_mono (by omega : (-537:ℤ) ≤ -512)).trans ilo) ihi recip
  have uNonneg : 0 ≤ (unitRoundoff (F := F)) := (p2_pos _).le
  have uSmall : (unitRoundoff (F := F)) < 1 := by
    rw [unitRoundoff,← p2_zero]
    exact zpow_right_strictMono₀ (by norm_num : (1 : F)<2) (by norm_num : (-53:ℤ)<0)
  have lowest : (1-unitRoundoff)*q ≤ r := by
    have b := (abs_le.mp er).1
    change -(unitRoundoff*q) ≤ r-q at b
    nlinarith
  have invNear : |1/r-1/q| ≤ unitRoundoff/r := by
    have ad : |(q-r)/(r*q)| = |q-r|/(r*q) := by
      rw [div_eq_mul_inv,abs_mul,abs_of_pos (inv_pos.mpr (mul_pos rpos qpos))]
      rw [← div_eq_mul_inv]
    rw [div_sub_div 1 1 rpos.ne' qpos.ne', one_mul, mul_one, ad, abs_sub_comm q r]
    apply (div_le_div_of_nonneg_right er (mul_nonneg rpos.le qpos.le)).trans_eq
    rw [div_eq_div_iff (mul_pos rpos qpos).ne' rpos.ne']
    ring
  have room : 0 < (1-unitRoundoff)*q := mul_pos (sub_pos.mpr uSmall) qpos
  refine ⟨rlo,rhi,slo,shi,?_⟩
  calc
    |s-1/q| ≤ |s-1/r|+|1/r-1/q| := by
      rw [show s-1/q = (s-1/r)+(1/r-1/q) by ring]
      exact abs_add_le _ _
    _ ≤ unitRoundoff*(1/r)+unitRoundoff/r := add_le_add es invNear
    _ = 2*unitRoundoff/r := by ring
    _ ≤ 2*unitRoundoff/((1-unitRoundoff)*q) :=
      div_le_div_of_nonneg_left (mul_nonneg (by norm_num) uNonneg) room lowest
    _ = (2*unitRoundoff/(1-unitRoundoff))/q := by rw [div_div]

#print axioms represented_bounds
#print axioms normalized_scale
end SelectedScale
