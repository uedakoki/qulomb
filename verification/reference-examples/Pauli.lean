namespace Pauli

def mulI (z : Int × Int) : Int × Int := (-z.2, z.1)
def mulNegI (z : Int × Int) : Int × Int := (z.2, -z.1)

-- SV-003: for [1, i/2^k], the squared norm exceeds 1 by 1/(2^k)^2.
-- Compare positive denominators in reverse order.
theorem initial_norm_brackets :
    (2 ^ 8) ^ 2 < 10 ^ 5 ∧ 10 ^ 5 < (2 ^ 9) ^ 2 ∧
    (2 ^ 19) ^ 2 < 10 ^ 12 ∧ 10 ^ 12 < (2 ^ 20) ^ 2 := by decide

/-- info: 'Pauli.initial_norm_brackets' does not depend on any axioms -/
#guard_msgs in
#print axioms initial_norm_brackets

private def squared (z : Int × Int) : Int := (1 + z.1) ^ 2 + z.2 ^ 2

-- PE-002: in units of 2⁻⁵⁶, round the excess above 1, then the deficit below 1.
-- For a halfway remainder, increment the quotient only when it is odd.
def roundGrid (step x : Int) : Int :=
  ((x + step / 2 - 1 + (x / step) % 2) / step) * step

theorem z_error (a b : Int) :
    let error := (b - a) - roundGrid 8 (b - roundGrid 16 a)
    (-12) ≤ error ∧ error ≤ 12 := by
  unfold roundGrid
  omega

example : (36 - 9) - roundGrid 8 (36 - roundGrid 16 9) = 11 := by decide

/-- info: 'Pauli.z_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms z_error

-- PE-003: Z₀ terms in units of 2⁻⁵⁶, omitting the zero contribution.
-- Only a + b needs rounding here. Return exact, ordinary and compensated sums.
def zCancellation (a b c : Int) : Int × Int × Int :=
  let next := roundGrid 4 (a + b)
  let correction := if a.natAbs ≥ b.natAbs then (a - next) + b else (b - next) + a
  (a + b + c, next + c, next + c + correction)

theorem z_cancellation :
    let big : Int := (11863283 * 16) ^ 2
    zCancellation big (-1) (-big) = (-1, 0, -1) ∧
    zCancellation 1 (-big) big = (1, 0, 1) := by decide

/-- info: 'Pauli.z_cancellation' does not depend on any axioms -/
#guard_msgs in
#print axioms z_cancellation

-- QURI-PR-001: (|s⟩ + b X₀X₂|s⟩) / √2. Return the two Z weights and
-- the X₀X₂ swap overlap, all with the common denominator 2 omitted.
def rotationObservables (b : Int × Int) : Int × Int × Int :=
  (1, b.1 ^ 2 + b.2 ^ 2, 2 * b.1)

theorem rotation_phase :
    let yOnZero := mulI (1, 0)     -- X₂Y₀|000⟩ = i|101⟩, Y₂X₀|001⟩ = i|100⟩
    let yOnOne := mulNegI (1, 0)  -- X₂Y₀|001⟩ = -i|100⟩
    rotationObservables (mulNegI yOnZero) = (1, 1, 2) ∧  -- +π/2
    rotationObservables (mulI yOnZero) = (1, 1, -2) ∧    -- -π/2
    rotationObservables (mulNegI yOnOne) = (1, 1, -2) := by decide  -- +π/2

/-- info: 'Pauli.rotation_phase' does not depend on any axioms -/
#guard_msgs in
#print axioms rotation_phase

-- QURI-PR-002: true denotes π (−iP), false denotes zero (identity).
-- Starting from |000⟩, return the occupied index and Gaussian amplitude.
theorem independent_rotations :
    let run := fun (xy x : Bool) =>
      let a : Int × Int := (1, 0)
      let (j, b) := if xy then ((2^2 + 2^0 : Nat), mulNegI (mulI a)) else (0, a)
      if x then (j + 2^1, mulNegI b) else (j, b)
    run true false = (5, (1, 0)) ∧ run false true = (2, (0, -1)) := by decide

/-- info: 'Pauli.independent_rotations' does not depend on any axioms -/
#guard_msgs in
#print axioms independent_rotations

-- QURI-PF-001: Z on q swaps (|00⟩ ± |other⟩)/√2 only if bit q is set.
-- Weight the original mixture by 3/4 and the Z branch by 1/4.
def phaseFlip (other q : Nat) (w : Int × Int) : Int × Int :=
  let z := if (other >>> q) % 2 == 1 then (w.2, w.1) else w
  (3 * w.1 + z.1, 3 * w.2 + z.2)

-- P(00), P(other), and the X swap expectation, scaled by twice the denominator.
def phaseObservables (w : Int × Int) : Int × Int × Int :=
  (w.1 + w.2, w.1 + w.2, 2 * (w.1 - w.2))

theorem bell_phase_flip :
    let once := phaseFlip 3 1 (1, 0)
    phaseObservables once = (4, 4, 4) ∧                         -- /8
    phaseObservables (phaseFlip 3 1 once) = (16, 16, 8) := by decide  -- /32

/-- info: 'Pauli.bell_phase_flip' does not depend on any axioms -/
#guard_msgs in
#print axioms bell_phase_flip

-- |00⟩ and |01⟩ are exchanged by X₀; only Z₀ changes the relative sign.
theorem plus_phase_flip :
    phaseObservables (phaseFlip 1 0 (1, 0)) = (4, 4, 4) ∧   -- /8
    phaseObservables (phaseFlip 1 1 (1, 0)) = (4, 4, 8) := by decide  -- /8

/-- info: 'Pauli.plus_phase_flip' does not depend on any axioms -/
#guard_msgs in
#print axioms plus_phase_flip

-- QURI-DT-001: Z₁ changes the sign of i|10⟩ but not |01⟩. Scale ρ and traces by 8.
theorem density_trace :
    let w := phaseFlip 2 1 (1, 0)
    let diag := w.1 + w.2
    let rho12 : Int × Int := (0, w.2 - w.1)
    let rho21 : Int × Int := (0, w.1 - w.2)
    -- XY sends |01⟩ to i|10⟩ and |10⟩ to -i|01⟩; YX reverses both signs.
    let add := fun (a b : Int × Int) => (a.1 + b.1, a.2 + b.2)
    let traces := fun (a b : Int × Int) =>
      (add (mulI a) (mulNegI b), add (mulNegI a) (mulI b))
    diag = 4 ∧ traces rho12 rho21 = ((4, 0), (-4, 0)) ∧
    traces rho21 rho12 = ((-4, 0), (4, 0)) := by decide

/-- info: 'Pauli.density_trace' does not depend on any axioms -/
#guard_msgs in
#print axioms density_trace

private def mul (u v : Int × Int) := (u.1 * v.1 - u.2 * v.2, u.1 * v.2 + u.2 * v.1)
private def rho (u v : Int × Int) := mul u (v.1, -v.2)

-- SV-004: amplitudes scaled by √2, outer products and observations by 2.
theorem global_phase :
    let a : Int × Int := (1, 0)
    let b := mulI a
    let outer := fun u v => (rho u u, rho u v, rho v u, rho v v)
    let observe := fun u v =>
      let (p, r, s, q) := outer u v
      (p.1 + q.1, p.1, q.1, r.1 + s.1, s.2 - r.2)  -- trace, probabilities, X, Y
    b = (0, 1) ∧
    outer b b = outer a a ∧
    observe a a = (2, 1, 1, 2, 0) ∧
    observe a b = (2, 1, 1, 0, 2) := by decide

/-- info: 'Pauli.global_phase' does not depend on any axioms -/
#guard_msgs in
#print axioms global_phase

-- KA-001: all entries of |+⟩⟨+| equal 1/2. For K = diag(a,b)/5,
-- each entry of 50 KρK† is a product of two Gaussian integers.
theorem kraus_adjoint :
    let a : Int × Int := (5, 0)
    let b : Int × Int := (3, 4)
    let p := rho a a
    let q := rho b b
    let r := rho a b
    let s := rho b a
    (p, q) = ((25, 0), (25, 0)) ∧
    (r.1 + s.1, r.2 + s.2) = (30, 0) ∧  -- X
    (s.2 - r.2, r.1 - s.1) = (40, 0) ∧  -- Y
    (p.1 - q.1, p.2 - q.2) = (0, 0) ∧   -- Z
    (mul a a, mul b b) = ((25, 0), (-7, 24)) := by decide  -- KρKᵀ

/-- info: 'Pauli.kraus_adjoint' does not depend on any axioms -/
#guard_msgs in
#print axioms kraus_adjoint

-- KA-003: for K = [[0,a],[b,0]], √2 K|+⟩ = (a,b). Transposition swaps them.
theorem kraus_transpose :
    let observe := fun (a b : Int × Int) =>
      let p := (rho a a).1
      let q := (rho b b).1
      (p + q, p, q, (rho b a).2 - (rho a b).2)  -- twice trace, diagonals and Y
    observe (1, 0) (0, 1) = (2, 1, 1, 2) ∧
    observe (0, 1) (1, 0) = (2, 1, 1, -2) := by decide

/-- info: 'Pauli.kraus_transpose' does not depend on any axioms -/
#guard_msgs in
#print axioms kraus_transpose

-- KA-006: Kⱼ|++⟩ has q0 = j and q1 amplitudes (1,z)/2.
-- In quarters: branch mass, then (key, conditional mass) after S† and H.
theorem kraus_branch_phase :
    let read := fun (j : Nat) (z : Int × Int) =>
      (1 + (rho z z).1, (j, squared (mulNegI z)), (j + 2, squared (mulI z)))
    read 0 (0, 1) = (2, (0, 4), (2, 0)) ∧
    read 1 (0, -1) = (2, (1, 0), (3, 4)) ∧
    read 0 (0, -1) = (2, (0, 0), (2, 4)) ∧  -- conjugated operators
    read 1 (0, 1) = (2, (1, 4), (3, 0)) := by decide

/-- info: 'Pauli.kraus_branch_phase' does not depend on any axioms -/
#guard_msgs in
#print axioms kraus_branch_phase

-- KA-007: the two K|+⟩ vectors with denominator 5√2 omitted.
-- Add their outer products, returning 50 times (trace, P₀, P₁, X, Y).
theorem kraus_mixture :
    let plus : (Int × Int) × (Int × Int) := ((3, 0), (0, 3))
    let minus : (Int × Int) × (Int × Int) := ((4, 0), (0, -4))
    let observe := fun (u v : (Int × Int) × (Int × Int)) =>
      let p := (rho u.1 u.1).1 + (rho v.1 v.1).1
      let q := (rho u.2 u.2).1 + (rho v.2 v.2).1
      let a := rho u.2 u.1
      let b := rho v.2 v.1
      (p + q, p, q, 2 * (a.1 + b.1), 2 * (a.2 + b.2))
    observe plus minus = (50, 25, 25, 0, -14) ∧
    observe minus plus = observe plus minus := by decide

/-- info: 'Pauli.kraus_mixture' does not depend on any axioms -/
#guard_msgs in
#print axioms kraus_mixture

-- KA-008: omit 25√2 from each branch denominator. Return the two branch
-- weights and (trace, P₀, P₁, X, Y, Z), all scaled by 1250.
theorem kraus_representation :
    let observe := fun (a b c d : Int × Int) =>
      let p := (rho a a).1 + (rho c c).1
      let q := (rho b b).1 + (rho d d).1
      let u := rho b a
      let v := rho d c
      (((rho a a).1 + (rho b b).1, (rho c c).1 + (rho d d).1),
       ((p + q, p, q), (2 * (u.1 + v.1), 2 * (u.2 + v.2), p - q)))
    let expected : (Int × Int × Int) × (Int × Int × Int) := ((1250, 1025, 225), (750, 0, 800))
    observe (25, 0) (15, 0) (20, 0) (0, 0) = ((850, 400), expected) ∧
    observe (15, 16) (9, 0) (12, 20) (0, 12) = ((562, 688), expected) := by decide

/-- info: 'Pauli.kraus_representation' does not depend on any axioms -/
#guard_msgs in
#print axioms kraus_representation

-- QURI-CP-001: CNOT leaves |+⟩₁|0⟩₀ unchanged. H₁ maps |±⟩₁ to bits 0/1.
-- The joint channel shares a single flip decision; independent weights multiply.
theorem correlated_pauli :
    let w := fun bit : Nat => if bit = 0 then 3 else 1
    let joint := fun i : Nat => if i / 2 = i % 2 then 4 * w (i % 2) else 0
    let separate := fun i : Nat => w (i / 2) * w (i % 2)
    [0, 1, 2, 3].map joint = [12, 0, 0, 4] ∧
    [0, 1, 2, 3].map separate = [9, 3, 3, 1] := by decide

/-- info: 'Pauli.correlated_pauli' does not depend on any axioms -/
#guard_msgs in
#print axioms correlated_pauli

-- QURI-AD-001: on |+⟩ the no-jump branch is (2, 1)/√8 and the jump
-- contributes 3/8 to |0⟩. Store the real symmetric matrix in eighths.
theorem plus_amplitude_damping :
    let a : Int := 2
    let b : Int := 1
    let ground := a * a + 3
    let excited := b * b
    let coherence := a * b
    (ground, excited, coherence) = (7, 1, 2) ∧
    ground + excited = 8 ∧ ground - excited = 6 ∧ 2 * coherence = 4 := by decide

/-- info: 'Pauli.plus_amplitude_damping' does not depend on any axioms -/
#guard_msgs in
#print axioms plus_amplitude_damping

-- QURI-AD-002: for p = n/d, the next numerator over 16d includes
-- excitation (3/4 × 1/4) and survival (1 − 3/4 × 3/4).
theorem repeated_amplitude_damping :
    let step := fun n d : Nat => 3 * (d - n) + (16 - 3 * 3) * n
    step 0 1 = 3 ∧ step 1 1 = 7 ∧
    step (step 0 1) 16 = 4 * 15 ∧ step (step 1 1) 16 = 4 * 19 ∧
    step 1 4 = 16 := by decide

/-- info: 'Pauli.repeated_amplitude_damping' does not depend on any axioms -/
#guard_msgs in
#print axioms repeated_amplitude_damping

-- QURI-BR-001: K_b = I ⊗ |0⟩⟨b|. Omit √2 from the denominator of
-- the Bell amplitudes and add the two outer products in units of 1/2.
def bellReset (i j : Nat) : Int :=
    let bell := fun i : Nat => if i = 0 ∨ i = 3 then (1 : Int) else 0
    let branch := fun b i : Nat => if i % 2 = 0 then bell (i + b) else 0
    branch 0 i * branch 0 j + branch 1 i * branch 1 j

theorem bell_reset :
    let rho := bellReset
    let p := fun i => rho i i
    (p 0, p 1, p 2, p 3) = (1, 0, 1, 0) ∧
    p 0 - p 1 + p 2 - p 3 = 2 ∧    -- Z₀
    p 0 + p 1 - p 2 - p 3 = 0 ∧    -- Z₁
    2 * (rho 0 3 + rho 1 2) = 0 ∧  -- X₀X₁
    2 * (rho 0 2 + rho 1 3) = 0 := by decide  -- X₁

/-- info: 'Pauli.bell_reset' does not depend on any axioms -/
#guard_msgs in
#print axioms bell_reset

-- QURI-BR-002: diagonal of H₁ ρ H₁ in quarters. The two rows of
-- the unnormalized H are (1, s) for s = +1 and -1 respectively.
theorem bell_reset_h :
    let rho := bellReset
    let p := fun (i : Nat) (s : Int) =>
      rho i i + rho (i + 2) (i + 2) + s * (rho i (i + 2) + rho (i + 2) i)
    (p 0 1, p 1 1, p 0 (-1), p 1 (-1)) = (2, 0, 2, 0) := by decide

/-- info: 'Pauli.bell_reset_h' does not depend on any axioms -/
#guard_msgs in
#print axioms bell_reset_h

end Pauli
