namespace PauliReduction
open ScalarAngle

inductive Factor
  | x | y | z
  deriving DecidableEq

structure Masks where
  flip : Nat
  odd : Bool
  ys : Nat

abbrev Word := List (Factor × Nat)
abbrev C := Rat × Rat

-- The input to host indexing is the original basis index, even when another
-- local factor has already moved the target.
def update (s : Nat) (m : Masks) : Factor × Nat → Masks
  | (.x, q) => ⟨m.flip ^^^ (1 <<< q), m.odd, m.ys⟩
  | (.y, q) => ⟨m.flip ^^^ (1 <<< q), m.odd ^^ s.testBit q, m.ys+1⟩
  | (.z, q) => ⟨m.flip, m.odd ^^ s.testBit q, m.ys⟩

def phase (m : Masks) : C :=
  let sign : Rat := if m.odd then -1 else 1
  match m.ys % 4 with
  | 0 => (sign,0)
  | 1 => (0,sign)
  | 2 => (-sign,0)
  | _ => (0,-sign)

def localPhase (source : Nat) : Factor × Nat → C
  | (.x, _) => (1,0)
  | (.y, q) => (0, if source.testBit q then -1 else 1)
  | (.z, q) => (if source.testBit q then -1 else 1,0)

def advance (source : Nat) (acc : Nat × C) : Factor × Nat → Nat × C
  | (f,q) =>
    (if f = .z then acc.1 else acc.1 ^^^ (1 <<< q),
     phaseMul (localPhase source (f,q)) acc.2)

def finish (source : Nat) (m : Masks) : Nat × C :=
  (source ^^^ m.flip, phase m)

private theorem update_agrees (source : Nat) (m : Masks) (f : Factor) (q : Nat) :
    finish source (update source m (f,q)) = advance source (finish source m) (f,q) := by
  have bound : m.ys % 4 < 4 := Nat.mod_lt _ (by decide)
  have mod_cases : m.ys % 4 = 0 ∨ m.ys % 4 = 1 ∨ m.ys % 4 = 2 ∨ m.ys % 4 = 3 := by omega
  rcases m with ⟨flip, odd, ys⟩
  have hn : (ys+1)%4 = ((ys%4)+1)%4 := by omega
  cases f <;> rcases mod_cases with h | h | h | h <;> cases odd <;>
    cases b : source.testBit q <;>
    simp_all [update, finish, advance, phase, localPhase, phaseMul, Nat.xor_assoc] <;> decide +kernel

theorem actions_agree (source : Nat) (m : Masks) (word : Word) :
    finish source (word.foldl (update source) m) =
      word.foldl (advance source) (finish source m) := by
  induction word generalizing m with
  | nil => rfl
  | cons fq rest ih =>
    rw [List.foldl_cons, List.foldl_cons, ← update_agrees source m fq.1 fq.2]
    exact ih (update source m fq)

def contribution (target source phase : C) : Rat :=
  let v := phaseMul phase source
  target.1 * v.1 + target.2 * v.2

theorem contraction (target source phase : C) :
    contribution target source phase = (inner target (phaseMul phase source)).1 := by
  obtain ⟨a,b⟩ := target
  obtain ⟨c,d⟩ := source
  obtain ⟨r,i⟩ := phase
  simp only [contribution, inner, phaseMul]
  grind

theorem cpu_contraction (target source phase : C) :
    sourceCpu target source phase = (inner target (phaseMul phase source)).1 := by
  rw [← contraction]
  rfl

theorem gpu_contraction (target source phase : C) :
    sourceGpu target source phase = (inner target (phaseMul phase source)).1 := by
  rw [← contraction]
  rfl

def term (state : Nat → C) (basis : List Nat) (word : Word) : Rat :=
  (basis.map fun s =>
    let a := word.foldl (advance s) (s,(1,0))
    contribution (state a.1) (state s) a.2).sum

theorem raw_identity (state : Nat → C) (basis : List Nat) :
    term state basis [] = (basis.map (fun s => normSquared (state s))).sum := by
  unfold term
  congr 1
  apply List.map_congr_left
  intro s _
  simp [contribution, phaseMul, normSquared] <;> grind

-- For p and q the exact coordinate products, each rounded product has
-- error ≤ u·|product| + η. Charge the final addition one more relative
-- error in the magnitude bound P=|p|+|q| and one absolute η.
theorem contribution_roundoff {a b p q actual u η P : Rat} (uNonneg : 0 ≤ u)
    (productSum : close (a+b) (p+q) (u*P+2*η))
    (magnitude : a+b ≤ P+(u*P+2*η) ∧ -(a+b) ≤ P+(u*P+2*η))
    (roundedAdd : close actual (a+b)
      (u*(if 0 ≤ a+b then a+b else -(a+b))+η)) :
    close actual (p+q) ((2*u+u*u)*P+(3+2*u)*η) := by
  unfold close at *
  have size : (if 0 ≤ a+b then a+b else -(a+b)) ≤ P+(u*P+2*η) := by
    split <;> grind
  have scaled := Rat.mul_le_mul_of_nonneg_left size uNonneg
  grind

#print axioms contribution_roundoff
#print axioms actions_agree
#print axioms cpu_contraction
#print axioms gpu_contraction
#print axioms raw_identity

-- Pauli uses (UNIT_POS, CUBE_DIM) in one cube. Marginals use
-- (ABSOLUTE_POS, CUBE_COUNT_X) with one unit per cube.
theorem lane_cover (i stride : Nat) (active : 0 < stride) :
    sourceLane (i % stride) stride (i / stride) = i ∧ i % stride < stride ∧
    ∀ lane k, lane < stride → sourceLane lane stride k = i →
      lane = i % stride ∧ k = i / stride := by
  refine ⟨Nat.mod_add_div i stride, Nat.mod_lt i active, ?_⟩
  intro lane k bound eq
  rw [← eq, sourceLane, Nat.add_mul_mod_self_left, Nat.add_mul_div_left _ _ active,
    Nat.mod_eq_of_lt bound, Nat.div_eq_of_lt bound, Nat.zero_add]
  exact ⟨rfl, rfl⟩

-- A rounded leading sum still has the correct residual before rounding
-- the residual itself. The finite error bound lives in RetainedCpuPauli.
theorem residual_identity (a b rounded : Rat) :
    rounded + (if a.abs ≥ b.abs then (a-rounded)+b else (b-rounded)+a) = a+b := by
  split <;> grind

theorem compensated_total (xs : List Rat) (acc : Rat × Rat) :
    let result := xs.foldl sourceStep acc
    result.1 + result.2 = acc.1 + acc.2 + xs.sum := by
  induction xs generalizing acc with
  | nil => simp [Rat.add_zero]
  | cons x xs ih =>
    dsimp only [List.foldl_cons]
    rw [ih]
    simp only [sourceStep, List.sum_cons]
    have := residual_identity acc.1 x (acc.1+x)
    grind

theorem shared_phase (odd : Bool) :
    sourceY (if odd then -1 else 1) = (phase ⟨0, odd, 1⟩).2 := by
  cases odd <;> rfl

theorem complete_basis (n : Nat) : sourceBasis n = List.range n := rfl
#print axioms complete_basis
#print axioms compensated_total
#print axioms lane_cover
#print axioms shared_phase

end PauliReduction
