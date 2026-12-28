import SelectedScale

namespace CpuCollapseSurvivor
open SelectedScale (p2 Positive64 represented_bounds)
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
local notation "P₂" => p2 (F := F)

private theorem pp (n : ℤ) : 0 < P₂ n := zpow_pos (by norm_num) _
private theorem mono₂ : Monotone P₂ :=
  (zpow_right_strictMono₀ (by norm_num : (1 : F) < 2)).monotone
private theorem shift₂ (a b : ℤ) : P₂ (a+b) = P₂ a * P₂ b :=
  zpow_add₀ (by norm_num) _ _
private theorem shiftQuarter (e : ℤ) : P₂ (e+2) = 4*P₂ e := by
  rw [shift₂, (show (P₂ 2 : F) = 4 by norm_num [p2])]
  ring
private theorem sq₂ (e : ℤ) : (P₂ e)^2 = P₂ (e+e) := by rw [shift₂, pow_two]

-- A finite primitive receipt is a local inequality, not an oracle for
-- survival. Both relative coefficient and absolute half-quantum are used.
def Close (u eta x y : F) : Prop := |y-x| ≤ u*|x|+eta
local notation "RN₆₄" => Close (P₂ (-53)) (P₂ (-1075))
local notation "RN₃₂" => Close (P₂ (-24)) (P₂ (-150))

private theorem unsigned_room {u eta x y : F} (h : Close u eta x y)
    (hx : 0 ≤ x) (hu : u ≤ 1/4) (he : eta ≤ x/4) :
    x/2 ≤ y ∧ y ≤ 2*x := by
  have err : |y-x| ≤ x/2 := by
    unfold Close at h
    rw [abs_of_nonneg hx] at h
    linarith [mul_le_mul_of_nonneg_right hu hx]
  have ⟨lo,hi⟩ := abs_le.mp err
  constructor <;> linarith

private theorem magnitude_room {u eta x y : F} (h : Close u eta x y)
    (hu : u ≤ 1/4) (he : eta ≤ |x|/4) : |x|/2 ≤ |y| := by
  have err : |y-x| ≤ |x|/2 := by
    unfold Close at h
    linarith [mul_le_mul_of_nonneg_right hu (abs_nonneg x)]
  have triangle : |x| ≤ |y| + |y-x| := calc
    |x| = |y + (x-y)| := by congr 1; ring
    _ ≤ |y| + |x-y| := abs_add_le _ _
    _ = _ := by rw [abs_sub_comm]
  linarith

private theorem coarse64 {x y : F} (h : RN₆₄ x y) (room : P₂ (-1073) ≤ x) :
    x/2 ≤ y ∧ y ≤ 2*x := by
  apply unsigned_room h (le_trans (pp _).le room)
  · exact (mono₂ (by norm_num : (-53:ℤ) ≤ -2)).trans (by norm_num [p2])
  · have h : (P₂ (-1073) : F) = 4*P₂ (-1075) := by
      simpa only [show (-1075 : ℤ)+2 = -1073 by decide] using shiftQuarter (F := F) (-1075)
    rw [h] at room
    linarith

private theorem stored64 {x y : F} (h : RN₆₄ x y) (room : P₂ (-1073) ≤ |x|) :
    |x|/2 ≤ |y| := by
  apply magnitude_room h
  · exact (mono₂ (by norm_num : (-53:ℤ) ≤ -2)).trans (by norm_num [p2])
  · have h : (P₂ (-1073) : F) = 4*P₂ (-1075) := by
      simpa only [show (-1075 : ℤ)+2 = -1073 by decide] using shiftQuarter (F := F) (-1075)
    rw [h] at room
    linarith

private theorem stored32 {x y : F} (h : RN₃₂ x y) (room : P₂ (-148) ≤ |x|) :
    |x|/2 ≤ |y| := by
  apply magnitude_room h
  · exact (mono₂ (by norm_num : (-24:ℤ) ≤ -2)).trans (by norm_num [p2])
  · have h : (P₂ (-148) : F) = 4*P₂ (-150) := by
      simpa only [show (-150 : ℤ)+2 = -148 by decide] using shiftQuarter (F := F) (-150)
    rw [h] at room
    linarith

-- Widened f32 always uses reciprocal then root. f64 uses the alternative
-- exactly at and below the actual 2^-1024 cutoff.
def tinyRoute (wide : Bool) (p : F) : Bool := wide && decide (p ≤ P₂ (-1024))
inductive ScaleTrace (wide : Bool) (p scale : F) : Prop where
  | normal (inverse root : F) (branch : tinyRoute wide p = false)
      (inv : RN₆₄ (1/p) inverse) (nonneg : 0 ≤ root) (squared : root^2 = inverse)
      (last : RN₆₄ root scale)
  | tiny (root rounded : F) (branch : tinyRoute wide p = true)
      (nonneg : 0 ≤ root) (squared : root^2 = p)
      (first : RN₆₄ root rounded) (last : RN₆₄ (1/rounded) scale)

private theorem half_of_pos {x y : F} (h : 0 < x) (le : x/2 ≤ y) : 0 < y := by linarith

theorem scale_lower {wide : Bool} {p scale q : F} (finite : Positive64 p)
    (qpos : 0 < q) (qSquare : q^2 = p) (route : ScaleTrace wide p scale) :
    0 < scale ∧ 1 ≤ 4*q*scale := by
  have ⟨lo,hi⟩ := represented_bounds finite
  have hp := (pp _).trans_le lo
  have qlo : P₂ (-537) ≤ q := by
    have eq := sq₂ (F := F) (-537)
    norm_num at eq
    nlinarith [sq_nonneg q, pp (F := F) (-537)]
  have qhi : q ≤ P₂ 512 := by
    have eq := sq₂ (F := F) 512
    norm_num at eq
    nlinarith [sq_nonneg q, pp (F := F) 512]
  cases route with
  | normal inv root _ first rootNonneg rootSq last =>
    have invlo : P₂ (-1024) ≤ 1/p := by
      apply (le_div_iff₀ hp).2
      have up := mul_le_mul_of_nonneg_left hi.le (pp (F := F) (-1024)).le
      have one : (P₂ (-1024) : F)*P₂ 1024 = 1 := by rw [← shift₂]; norm_num [p2]
      exact up.trans_eq one
    have ⟨invHalf,_⟩ := coarse64 first ((mono₂ (by norm_num : (-1073:ℤ) ≤ -1024)).trans invlo)
    have invpos : 0 < inv := half_of_pos ((pp _).trans_le invlo) invHalf
    have rootPos : 0 < root := by
      by_contra! bad
      have eq : root = 0 := le_antisymm bad rootNonneg
      simp [eq, ← rootSq] at invpos
    have rootRoom : P₂ (-513) ≤ root := by
      have exactBound : P₂ (-1026) ≤ inv := by
        have eq : (P₂ (-1024) : F) = 4*P₂ (-1026) := by
          simpa only [show (-1026 : ℤ)+2 = -1024 by decide] using shiftQuarter (F := F) (-1026)
        rw [eq] at invlo
        linarith
      have eq := sq₂ (F := F) (-513)
      norm_num at eq
      nlinarith [sq_nonneg root, pp (F := F) (-513)]
    have ⟨lastHalf,_⟩ := coarse64 last ((mono₂ (by norm_num : (-1073:ℤ) ≤ -513)).trans rootRoom)
    have outPos := half_of_pos rootPos lastHalf
    have invBound : (1 : F) ≤ 2*p*inv := by
      have v : 1/p ≤ 2*inv := by linarith
      have v' := mul_le_mul_of_nonneg_left v hp.le
      rw [mul_one_div_cancel (ne_of_gt hp)] at v'
      nlinarith
    have qr : (1 : F) ≤ 2*q*root := by
      have h : (1:F) ≤ 2*(q*root)^2 := by rw [mul_pow,qSquare,rootSq]; linarith
      nlinarith [mul_pos qpos rootPos]
    refine ⟨outPos,?_⟩
    have le := mul_le_mul_of_nonneg_left lastHalf (show 0 ≤ 4*q by linarith)
    nlinarith
  | tiny root r _ nonneg squared first last =>
    have eq : root = q := by nlinarith
    subst root
    have ⟨rootHalf,rootTwice⟩ := coarse64 first
      ((mono₂ (by norm_num : (-1073:ℤ) ≤ -537)).trans qlo)
    have hr := half_of_pos qpos rootHalf
    have invRoom : P₂ (-513) ≤ 1/r := by
      apply (le_div_iff₀ hr).2
      have hh : r ≤ P₂ 513 := by
        have eq : (P₂ 513 : F) = 2*P₂ 512 := by
          rw [show (513 : ℤ) = 1+512 by decide, shift₂]
          norm_num [p2]
        rw [eq]
        linarith
      have up := mul_le_mul_of_nonneg_left hh (pp (F := F) (-513)).le
      have one : (P₂ (-513) : F)*P₂ 513 = 1 := by rw [← shift₂]; norm_num [p2]
      exact up.trans_eq one
    have ⟨lastHalf,_⟩ := coarse64 last ((mono₂ (by norm_num : (-1073:ℤ) ≤ -513)).trans invRoom)
    have outPos := half_of_pos ((pp _).trans_le invRoom) lastHalf
    have b : 1/r ≤ 2*scale := by linarith
    have c := mul_le_mul_of_nonneg_left b hr.le
    rw [mul_one_div_cancel (ne_of_gt hr)] at c
    have d := mul_le_mul_of_nonneg_right rootTwice outPos.le
    exact ⟨outPos, by nlinarith⟩


-- A finite nearest nonnegative square or addition can compare with zero.
-- This relative upper cap remains valid at the subnormal boundary.
def ZeroCompetitor (x y : F) : Prop := 0 ≤ y ∧ |y-x| ≤ |x|

private theorem twice {x y : F} (h : ZeroCompetitor x y) (hx : 0 ≤ x) : y ≤ 2*x := by
  have w := (abs_le.mp h.2).2
  rw [abs_of_nonneg hx] at w
  linarith

structure Row (F : Type) where
  re : F
  im : F
  weight : F

def RoundedRow (r : Row F) : Prop :=
  ∃ reSq imSq, ZeroCompetitor (r.re^2) reSq ∧ ZeroCompetitor (r.im^2) imSq ∧
    ZeroCompetitor (reSq+imSq) r.weight

private theorem row_upper {r : Row F} {m : F} (h : RoundedRow r)
    (hre : |r.re| ≤ m) (him : |r.im| ≤ m) :
    r.weight ≤ 8*m^2 := by
  obtain ⟨a,b,ha,hb,hs⟩ := h
  have la := twice ha (sq_nonneg r.re)
  have lb := twice hb (sq_nonneg r.im)
  have ls := twice hs (add_nonneg ha.1 hb.1)
  have re : r.re^2 ≤ m^2 := by
    have e : |r.re|^2 = r.re^2 := sq_abs _
    nlinarith only [e, mul_le_mul hre hre (abs_nonneg _) ((abs_nonneg _).trans hre)]
  have im : r.im^2 ≤ m^2 := by
    have e : |r.im|^2 = r.im^2 := sq_abs _
    nlinarith only [e, mul_le_mul him him (abs_nonneg _) ((abs_nonneg _).trans him)]
  linarith

private def amplitudes (rows : List (Row F)) : List F := rows.flatMap fun r => [r.re,r.im]

omit [IsStrictOrderedRing F] in
private theorem finite_max (xs : List F) (hne : xs ≠ []) :
    ∃ a ∈ xs, ∀ b ∈ xs, |b| ≤ |a| := by
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    by_cases empty : xs = []
    · subst xs; exact ⟨x,by simp,by simp⟩
    obtain ⟨a,ha,maxa⟩ := ih empty
    by_cases le : |x| ≤ |a|
    · exact ⟨a,by simp [ha],fun b hb => (List.mem_cons.mp hb).elim (· ▸ le) (maxa b)⟩
    · refine ⟨x,by simp,fun b hb => ?_⟩
      rcases List.mem_cons.mp hb with rfl | h
      · exact le_rfl
      · exact (maxa b h).trans (le_of_lt (lt_of_not_ge le))

private theorem mass_upper {rows : List (Row F)} {p : F}
    (n : (rows.length : F) ≤ P₂ 64)
    (boundedMass : p ≤ (3/2) * (rows.map Row.weight).sum)
    (localRound : ∀ r ∈ rows, RoundedRow r)
    {a : F} (maxA : ∀ b ∈ amplitudes rows, |b| ≤ |a|) :
    p ≤ P₂ 68*|a|^2 := by
  have rowCaps : ∀ r ∈ rows, r.weight ≤ 8*|a|^2 := by
    intro r hr
    apply row_upper (localRound r hr)
    · exact maxA _ (List.mem_flatMap.mpr ⟨r,hr,by simp⟩)
    · exact maxA _ (List.mem_flatMap.mpr ⟨r,hr,by simp⟩)
  have sumCap : (rows.map Row.weight).sum ≤ (rows.length:F)*(8*|a|^2) := by
    clear maxA boundedMass n localRound
    induction rows with
    | nil => simp
    | cons r rest ih =>
      have front := rowCaps r (by simp)
      have back := ih (fun t ht => rowCaps t (by simp [ht]))
      simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.cast_add,Nat.cast_one]
      nlinarith only [front,back]
  have maxSum := mul_le_mul_of_nonneg_right n
    (show 0 ≤ 8*|a|^2 by nlinarith only [sq_nonneg |a|])
  have e : (P₂ 68 : F) = 16 * P₂ 64 := by
    rw [show (68:ℤ) = 4+64 by decide, shift₂, (show (P₂ 4 : F) = 16 by norm_num [p2])]
  rw [e]
  nlinarith only [boundedMass,sumCap,maxSum,mul_nonneg (pp (F := F) 64).le (sq_nonneg |a|)]

def stored (wide : Bool) (cast32 : F → F) (w : F) : F := if wide then w else cast32 w

local notation "storedLane" => fun wide cast32 wideMul x => stored wide cast32 (wideMul x)

private theorem positive_replay_row {v u a b rounded : F}
    (h : P₂ (-38) ≤ |v|) (first : RN₆₄ (v^2) a)
    (other : ZeroCompetitor (u^2) b)
    (sum : RN₆₄ (a+b) rounded) :
    0 < rounded := by
  have lo : P₂ (-76) ≤ v^2 := by
    have m := mul_le_mul h h (pp (F := F) (-38)).le (abs_nonneg v)
    have p := sq₂ (F := F) (-38)
    norm_num only [show (-38:ℤ)+(-38) = -76 by decide] at p
    rw [← p, pow_two, ← sq_abs, pow_two]
    exact m
  have ⟨one,_⟩ := coarse64 first ((mono₂ (by norm_num : (-1073:ℤ) ≤ -76)).trans lo)
  have lane : P₂ (-77) ≤ a := by
    have e : (P₂ (-76) : F) = 2*P₂ (-77) := by
      rw [show (-76:ℤ) = 1+(-77) by decide, shift₂, (show (P₂ 1 : F) = 2 by norm_num [p2])]
    rw [e] at lo
    linarith
  have room : P₂ (-1073) ≤ a+b := by
    have lo' := (mono₂ (by norm_num : (-1073:ℤ) ≤ -77)).trans lane
    linarith only [lo',other.1]
  have two := (coarse64 sum room).1
  exact half_of_pos ((pp _).trans_le room) two

/-- The largest represented lane is a witness, not a premise.
    The caller supplies the same admitted selected rows and actual finite
    compensated upper-mass certificate; nothing requires this lane to survive. -/
theorem selected_row_has_positive_replay
    (rows : List (Row F)) (wide : Bool) (p q scale : F)
    (wideMul cast32 square : F → F) (add : F → F → F)
    (n : (rows.length:F) ≤ P₂ 64)
    (sameMass : p ≤ (3/2)*(rows.map Row.weight).sum)
    (valid : Positive64 p) (rootPositive : 0 < q) (rootSquare : q^2 = p)
    (sameScale : ScaleTrace wide p scale)
    (rowsRounded : ∀ r ∈ rows, RoundedRow r)
    (mount : ∀ x ∈ amplitudes rows, RN₆₄ (x*scale) (wideMul x))
    (narrow : wide = false → ∀ x ∈ amplitudes rows, RN₃₂ (wideMul x) (cast32 (wideMul x)))
    (newSquare : ∀ x ∈ amplitudes rows,
      RN₆₄ ((storedLane wide cast32 wideMul x)^2) (square (storedLane wide cast32 wideMul x)) ∧ ZeroCompetitor ((storedLane wide cast32 wideMul x)^2) (square (storedLane wide cast32 wideMul x)))
    (newSquareSum : ∀ r ∈ rows, RN₆₄ (square (storedLane wide cast32 wideMul r.re) + square (storedLane wide cast32 wideMul r.im))
      (add (square (storedLane wide cast32 wideMul r.re)) (square (storedLane wide cast32 wideMul r.im)))) :
    ∃ r ∈ rows, 0 < add (square (storedLane wide cast32 wideMul r.re)) (square (storedLane wide cast32 wideMul r.im)) := by
  obtain ⟨scalePos, inv⟩ := scale_lower valid rootPositive rootSquare sameScale
  have notEmpty : amplitudes rows ≠ [] := by
    intro empty
    cases rows with
    | nil =>
      have hp := (pp _).trans_le (represented_bounds valid).1
      simp at sameMass
      linarith
    | cons r rest => simp [amplitudes] at empty
  obtain ⟨a,member,maxA⟩ := finite_max (amplitudes rows) notEmpty
  have bound := mass_upper n sameMass rowsRounded maxA
  have normCap : q ≤ P₂ 34*|a| := by
    have sq : (P₂ 34*|a|)^2 = P₂ 68*|a|^2 := by rw [mul_pow, sq₂]; rfl
    have pos : 0 ≤ P₂ 34*|a| := mul_nonneg (pp _).le (abs_nonneg _)
    nlinarith only [bound,sq,rootSquare,pos,rootPositive]
  have scaled : P₂ (-36) ≤ |a*scale| := by
    have h := mul_le_mul_of_nonneg_right normCap scalePos.le
    rw [abs_mul, abs_of_pos scalePos]
    have factor : (P₂ (-36) : F)*(4*P₂ 34) = 1 := by
      rw [show (4:F) = P₂ 2 by norm_num [p2], ← shift₂, ← shift₂]
      norm_num [p2]
    have set := (div_le_iff₀ (show 0 < (4*P₂ 34 : F) by
      exact mul_pos (by norm_num) (pp _))).mpr (show |a| * scale * (4*P₂ 34) ≥ 1 by nlinarith)
    rw [show (1 : F)/(4*P₂ 34) = P₂ (-36) from (div_eq_iff (ne_of_gt (mul_pos (by norm_num) (pp _)))).mpr factor.symm] at set
    exact set
  have wideBound : P₂ (-37) ≤ |wideMul a| := by
    have step := stored64 (mount _ member) ((mono₂ (by norm_num : (-1073:ℤ) ≤ -36)).trans scaled)
    have eq : (P₂ (-36) : F) = 2*P₂ (-37) := by
      rw [show (-36:ℤ) = 1+(-37) by decide, shift₂, (show (P₂ 1 : F) = 2 by norm_num [p2])]
    rw [eq] at scaled
    linarith only [step, scaled]
  have kept : P₂ (-38) ≤ |storedLane wide cast32 wideMul a| := by
    -- ret is definitional: no alternative value may witness this condition.
    change P₂ (-38) ≤ |stored wide cast32 (wideMul a)|
    cases wide with
    | true => exact (mono₂ (by norm_num : (-38:ℤ) ≤ -37)).trans wideBound
    | false =>
      simp only [stored, Bool.false_eq_true, ↓reduceIte]
      have step := stored32 (narrow rfl _ member)
        ((mono₂ (by norm_num : (-148:ℤ) ≤ -37)).trans wideBound)
      have eq : (P₂ (-37) : F) = 2*P₂ (-38) := by
        rw [show (-37:ℤ) = 1+(-38) by decide, shift₂, (show (P₂ 1 : F) = 2 by norm_num [p2])]
      rw [eq] at wideBound
      linarith only [step,wideBound]
  obtain ⟨r,hr,which⟩ := List.mem_flatMap.mp member
  refine ⟨r,hr,?_⟩
  have left : r.re ∈ amplitudes rows := List.mem_flatMap.mpr ⟨r,hr,by simp⟩
  have right : r.im ∈ amplitudes rows := List.mem_flatMap.mpr ⟨r,hr,by simp⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at which
  rcases which with rfl | rfl
  · exact positive_replay_row kept (newSquare _ left).1 (newSquare _ right).2 (newSquareSum _ hr)
  · apply positive_replay_row kept (newSquare _ right).1 (newSquare _ left).2
    rw [add_comm]
    exact newSquareSum _ hr

#print axioms scale_lower
#print axioms selected_row_has_positive_replay
end CpuCollapseSurvivor
