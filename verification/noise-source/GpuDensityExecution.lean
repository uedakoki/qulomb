import Kraus
import Mathlib.Tactic.Ring

namespace GpuDensityExecution

-- Independent complex pair multiplication and conjugation, without rounded intermediates.
def cmul {A : Type} [Ring A] (x y : A × A) : A × A :=
  (x.1*y.1 - x.2*y.2, x.1*y.2 + x.2*y.1)

def cstar {A : Type} [Ring A] (x : A × A) : A × A := (x.1, -x.2)

theorem outer_planes {A : Type} [CommRing A] (a b c d : A) :
    cmul (a,b) (cstar (c,d)) = (a*c + b*d, b*c - a*d) := by
  simp only [cmul, cstar, Prod.mk.injEq]
  constructor <;> ring

theorem basis_outer (i j k : Nat) :
    cmul (if i = k then (1,0) else (0,0) : Int × Int)
      (cstar (if j = k then (1,0) else (0,0))) =
        if i = k ∧ j = k then (1,0) else (0,0) := by
  by_cases hi : i = k <;> by_cases hj : j = k <;> simp [cmul, cstar, hi, hj]

-- Independent 3-qubit regression oracle, spanning cells 0 and 3 after the
-- unitary permutation. PhaseFlip(1/4) multiplies the off-diagonal by 1/2.
theorem complex_fixture :
    let a : Rat × Rat := ((-1)/2, 1/2)
    let b := cmul (3/5, 4/5) (1/2, 1/2)
    let r0 := cmul a (cstar a)
    let r3 := cmul b (cstar b)
    let offDiagonal := cmul (1/2, 0) (cmul a (cstar b))
    (r0.1 + r3.1, 2 * offDiagonal.1, -2 * offDiagonal.2) = (1, 2/5, (-3)/10) := by
  norm_num [cmul, cstar]

-- With a checked row-major span, the separately offset launches address row and column.
theorem row_major (i j d : Nat) (hj : j < d) :
    (i*d+j)/d = i ∧ (i*d+j)%d = j := by
  have hd : 0 < d := by omega
  constructor
  · rw [Nat.mul_comm i d, Nat.mul_add_div hd, Nat.div_eq_of_lt hj, Nat.add_zero]
  · simp [Nat.mod_eq_of_lt hj]

theorem gate_axes (n i j q : Nat) (column : j < 2^n) (target : q < n) :
    (i * 2^n + j).testBit (q+n) = i.testBit q ∧
    (i * 2^n + j).testBit q = j.testBit q := by
  obtain ⟨hr, hc⟩ := row_major i j (2^n) column
  refine ⟨by rw [Nat.testBit_add, hr], ?_⟩
  have h := congrArg (fun x => x.testBit q) hc
  simpa only [Nat.testBit_mod_two_pow, target, decide_true, Bool.true_and] using h

variable {I R C E S : Type} [CommSemiring R]
abbrev Mat := Kraus.Mat
def rows (basis : List I) (u rho : Mat I R) (i j : I) : R :=
  Kraus.total basis (fun r => u i r * rho r j)
def columns (basis : List I) (u rho : Mat I R) (i j : I) : R :=
  Kraus.total basis (fun c => u j c * rho i c)
def conjugate (star : R → R) (rho : Mat I R) (i j : I) : R := star (rho i j)

theorem total_star {A : Type} (xs : List A) (f : A → R) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a + b) = star a + star b) :
    star (Kraus.total xs f) = Kraus.total xs (fun x => star (f x)) := by
  induction xs with
  | nil => exact z
  | cons x xs ih => simp only [Kraus.total, List.foldr_cons, add] at ih ⊢; rw [ih]

-- Conjugate the active imaginary plane after each gate pass, not the old scratch.
theorem gate_conjugations (basis : List I) (u rho : Mat I R) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (inv : ∀ a, star (star a) = a) :
    conjugate star (columns basis u (conjugate star (rows basis u rho))) =
      Kraus.branch basis star u rho := by
  funext i j
  simp only [conjugate, rows, columns, Kraus.branch, total_star _ _ _ z add, mul, inv,
    mul_comm (star (u j _))]

theorem phase_cancels (star : R → R) (mul : ∀ a b, star (a*b) = star a * star b)
    (v : I → R) (phase : R) (unit : phase * star phase = 1) :
    Kraus.outer star (fun i => phase * v i) = Kraus.outer star v := by
  funext i j
  simp only [Kraus.outer, mul]
  calc
    _ = (phase * star phase) * (v i * star (v j)) := by ac_rfl
    _ = _ := by rw [unit, one_mul]

-- Source loop consumes the consecutive tag==boundary prefix before the gate.
-- A valid placement is represented by one group for each boundary (including terminal).
def drain (boundary : Nat) (xs : List (Nat × C)) : List C × List (Nat × C) :=
  match xs with
  | [] => ([], [])
  | x :: rest =>
      if x.1 = boundary then
        let (ys, tail) := drain boundary rest
        (x.2 :: ys, tail)
      else ([], xs)

theorem drain_boundary (xs : List C) (rest : List (Nat × C)) (boundary : Nat)
    (h : ∀ x ∈ rest, x.1 ≠ boundary) :
    drain boundary (xs.map (boundary, ·) ++ rest) = (xs, rest) := by
  induction xs with
  | nil =>
    cases rest with
    | nil => rfl
    | cons x tail => simp [drain, h x (by simp)]
  | cons x xs ih => simp [drain, ih]

def place (boundary : Nat) : List (List C) → List (Nat × C)
  | [] => []
  | xs :: tail => xs.map (boundary, ·) ++ place (boundary+1) tail

theorem placed_lower (groups : List (List C)) (b : Nat) (x : Nat × C)
    (hx : x ∈ place b groups) : b ≤ x.1 := by
  induction groups generalizing b with
  | nil => simp [place] at hx
  | cons xs rest ih =>
    simp only [place, List.mem_append, List.mem_map] at hx
    rcases hx with ⟨c, _, rfl⟩ | hx
    · exact Nat.le_refl _
    · exact Nat.le_trans (by omega) (ih _ hx)

-- Every admitted sorted, bounded queue can be represented by the boundary groups.
theorem drain_split (b : Nat) (queue : List (Nat × C)) :
    (drain b queue).1.map (b, ·) ++ (drain b queue).2 = queue := by
  induction queue with
  | nil => rfl
  | cons x rest ih =>
    rcases x with ⟨tag, x⟩
    by_cases h : tag = b
    · subst tag
      simp [drain, ih]
    · simp [drain, h]

theorem drain_remaining (b : Nat) (queue : List (Nat × C))
    (sorted : queue.Pairwise (fun x y => x.1 ≤ y.1))
    (lower : ∀ x ∈ queue, b ≤ x.1) :
    (drain b queue).2.Pairwise (fun x y => x.1 ≤ y.1) ∧
    (∀ x ∈ (drain b queue).2, b+1 ≤ x.1) := by
  induction queue with
  | nil => simp [drain]
  | cons x rest ih =>
    rcases x with ⟨tag, x⟩
    have hx := lower (tag,x) (by simp)
    by_cases h : tag = b
    · simp only [drain, h, ite_true]
      exact ih (List.pairwise_cons.mp sorted).2
        (fun x hx => lower x (List.mem_cons_of_mem _ hx))
    · simp only [drain, h, ite_false]
      exact ⟨sorted, fun y hy => by
        rcases List.mem_cons.mp hy with rfl | hy
        · omega
        · have := (List.pairwise_cons.mp sorted).1 y hy
          omega⟩

theorem place_complete (slots b : Nat) (queue : List (Nat × C))
    (sorted : queue.Pairwise (fun x y => x.1 ≤ y.1))
    (within : ∀ x ∈ queue, b ≤ x.1 ∧ x.1 < b+slots) :
    ∃ groups : List (List C), groups.length = slots ∧ place b groups = queue := by
  induction slots generalizing b queue with
  | zero =>
    cases queue with
    | nil => exact ⟨[], rfl, rfl⟩
    | cons x rest =>
      have h := within x (by simp)
      omega
  | succ slots ih =>
    have h := drain_remaining b queue sorted (fun x hx => (within x hx).1)
    have split := drain_split b queue
    obtain ⟨groups, n, eq⟩ := ih (b+1) (drain b queue).2 h.1 (fun x hx => by
      refine ⟨h.2 x hx, ?_⟩
      have original : x ∈ queue := split ▸ List.mem_append_right _ hx
      have := (within x original).2
      omega)
    exact ⟨(drain b queue).1 :: groups, by simp [n], by simp [place, eq, split]⟩

def visit (gate : Nat → S → S) (channel : S → C → S) (scan : List (List C))
    (b : Nat) (queue : List (Nat × C)) (s : S) : S :=
  match scan with
  | [] => s
  | _ :: rest =>
    let (group, queue') := drain b queue
    let s' := group.foldl channel s
    if rest.isEmpty then s' else visit gate channel rest (b+1) queue' (gate b s')

def placedSpec (gate : Nat → S → S) (channel : S → C → S) : List (List C) → Nat → S → S
  | [], _, s => s
  | xs :: rest, b, s =>
    let s' := xs.foldl channel s
    if rest.isEmpty then s' else placedSpec gate channel rest (b+1) (gate b s')

theorem placement_refines (gate : Nat → S → S) (channel : S → C → S)
    (groups : List (List C)) (b : Nat) (s : S) :
    visit gate channel groups b (place b groups) s = placedSpec gate channel groups b s := by
  induction groups generalizing b s with
  | nil => rfl
  | cons xs rest ih =>
    have h (x : Nat × C) (hx : x ∈ place (b+1) rest) : x.1 ≠ b := by
      have := placed_lower rest (b+1) x hx
      omega
    simp [visit, placedSpec, place, drain_boundary xs _ _ h, ih]

-- Connect the real schedule to the existing Kraus executor and Pauli readout.
-- A valid native GlobalPhase is the none case (phase_cancels above).
theorem final_observable (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b) (inv : ∀ a, star (star a) = a)
    (v : I → R) (observable : Mat I R) (gates : Nat → Option (Mat I R))
    (groups : List (List (List (Mat I R)))) (boundary : Nat) :
    let nativeGate := fun b (rho : Mat I R) => match gates b with
      | none => rho
      | some u => conjugate star (columns basis u (conjugate star (rows basis u rho)))
    let specGate := fun b (rho : Mat I R) => match gates b with
      | none => rho
      | some u => Kraus.branch basis star u rho
    let channel := fun (rho : Mat I R) ks => Kraus.channel basis star ks rho
    Kraus.observe basis observable
      (visit nativeGate channel groups boundary (place boundary groups) (Kraus.outer star v)) =
    Kraus.observe basis observable
      (placedSpec specGate channel groups boundary (Kraus.outer star v)) := by
  dsimp
  rw [placement_refines]
  congr 2
  funext b rho
  cases h : gates b with
  | none => simp
  | some u => simpa [h] using gate_conjugations basis u rho star z add mul inv

def run (step : S → C → Except E S) (s : S) (xs : List C) : Except E S :=
  match xs with
  | [] => .ok s
  | x :: rest => match step s x with
    | .ok s' => run step s' rest
    | .error e => .error e

theorem first_observed_error (step : S → C → Except E S) (s ready : S)
    (before suffix : List C) (failed : C) (err : E)
    (hPrefix : run step s before = .ok ready) (hFail : step ready failed = .error err) :
    run step s (before ++ failed :: suffix) = .error err := by
  induction before generalizing s with
  | nil => simp [run] at hPrefix; subst ready; simp [run, hFail]
  | cons x xs ih =>
    cases h : step s x with
    | error _ => simp [run, h] at hPrefix
    | ok s' =>
      simp only [run, h] at hPrefix
      simpa [run, h] using ih s' hPrefix

#print axioms outer_planes
#print axioms complex_fixture
#print axioms row_major
#print axioms gate_axes
#print axioms gate_conjugations
#print axioms phase_cancels
#print axioms place_complete
#print axioms placement_refines
#print axioms final_observable
#print axioms first_observed_error
end GpuDensityExecution
