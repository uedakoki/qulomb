import NativeTrajectory
import MidSamplingLaw

namespace FiniteTree

open MidFloat (distance)
open MidSamplingLaw (gridCount rounded_grid_error threshold_error)

/-- All masses and residuals use the same integer scale, including the
    denominator of the random grid. The target interval is independent
    of the stored heap. Only reached nodes need a residual bound. -/
structure Band (x lo hi e t : Nat) (hit : Prop) : Prop where
  inside : lo + e ≤ x → x + e < hi → hit
  outside : hit → lo ≤ x + e ∧ x < hi + e
  residual : hit → distance (lo + t) x ≤ e

theorem root {d s q ticks stored computed em et ed : Nat}
    (range : q < d) (positive : 0 < s)
    (cast : ticks ≤ d) (castError : distance ticks q ≤ ed)
    (total : distance stored s ≤ et)
    (product : distance (d*computed) (ticks*stored) ≤ em) :
    Band (q*s) 0 (d*s) (em + d*et + ed*s) (d*computed) True := by
  have h := Nat.mul_lt_mul_of_pos_right range positive
  exact ⟨fun _ _ => trivial, fun _ => by omega,
    fun _ => by simpa using threshold_error cast castError total product⟩

def step (sub : Nat → Nat → Nat) (n a b t : Nat) :=
  NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun x y => decide (x < y))
    sub n a b t

/-- Split one interval, even if a stored child vanished or the draw rounded
    up to one. No comparison margin or independence across levels is needed. -/
theorem split_band {x lo l r e t a b m u n : Nat} {hit : Prop}
    (parent : Band x lo (lo+l+r) e t hit)
    (left : distance a l ≤ m) (right : distance b r ≤ m)
    (sub : Nat → Nat → Nat)
    (localSub : hit → 0 < a → 0 < b → a ≤ t → distance (sub t a) (t-a) ≤ u) :
    let next := step sub n a b t
    Band x lo (lo+l) (e+m+u) next.2 (hit ∧ next.1 = n*2) ∧
    Band x (lo+l) (lo+l+r) (e+m+u) next.2 (hit ∧ next.1 = n*2+1) := by
  obtain ⟨inside, outside, residual⟩ := parent
  unfold distance at *
  simp only [step, NativeTrajectory.terminalStep, Bool.or_eq_true, decide_eq_true_eq]
  split
  all_goals try split
  all_goals
    constructor <;> constructor
  all_goals
    first
    | intro low high
      have h := inside (by omega) (by omega)
      have ht := residual h
      exact ⟨h, by omega⟩
    | rintro ⟨h, key⟩
      have ht := residual h
      have bounds := outside h
      try unfold distance
      first | omega | have hs := localSub h (by omega) (by omega) (by omega); omega

/-- Iterate the extracted step on the actual heap, independently of the
    ideal interval of any particular target. -/
def walk (read : Nat → Nat) (sub : Nat → Nat → Nat) (initial : Nat → Nat)
    (q : Nat) : Nat → Nat × Nat
  | 0 => (1, initial q)
  | k+1 =>
    let (n,t) := walk read sub initial q k
    step sub n (read (2*n)) (read (2*n+1)) t

/-- Ideal partition along one target path. No random outcomes occur in
    this certificate. Both siblings have a local mass allowance. -/
inductive Path (read : Nat → Nat) (total start u : Nat) :
    Nat → Nat → Nat → Nat → Nat → Prop
  | root : Path read total start u 0 1 0 total start
  | child {k n lo l r e m} (right : Bool)
      (parent : Path read total start u k n lo (lo+l+r) e)
      (a : distance (read (2*n)) l ≤ m) (b : distance (read (2*n+1)) r ≤ m) :
      Path read total start u (k+1) (if right then n*2+1 else n*2)
        (if right then lo+l else lo) (if right then lo+l+r else lo+l) (e+m+u)

theorem walk_band {read initial : Nat → Nat} {total start u k n lo hi e x q : Nat}
    (sub : Nat → Nat → Nat) (path : Path read total start u k n lo hi e)
    (startBand : Band x 0 total start (initial q) True)
    (localSub : ∀ j, j < k →
      let (node,t) := walk read sub initial q j
      let a := read (2*node)
      0 < a → 0 < read (2*node+1) → a ≤ t → distance (sub t a) (t-a) ≤ u) :
    let result := walk read sub initial q k
    Band x lo hi e result.2 (result.1 = n) := by
  induction path with
  | root => simpa [walk] using startBand
  | @child j node low l r err m dir parent a b ih =>
    have prev := ih (fun i h => localSub i (by omega))
    have hs := localSub j (by omega)
    simp only [walk] at prev hs ⊢
    generalize walk read sub initial q j = p at prev hs ⊢
    obtain ⟨i,t⟩ := p
    dsimp only at prev hs ⊢
    by_cases same : i = node
    · subst i
      have parts := split_band (n := node) prev a b sub (fun _ => hs)
      cases dir
      · simpa using parts.1
      · simpa using parts.2
    · obtain ⟨inside,_,_⟩ := prev
      have miss : ¬ (low+err ≤ x ∧ x+err < low+l+r) := fun h => same (inside h.1 h.2)
      cases dir <;> simp only [Bool.false_eq_true, ↓reduceIte, step,
        NativeTrajectory.terminalStep] <;> split <;> try split
      all_goals constructor <;> intros <;> omega

theorem frequency {d s lo hi e : Nat} (positive : 0 < s)
    (order : lo ≤ hi) (extent : hi ≤ d*s) (actual : Nat → Bool)
    (path : ∀ q, q < d → ∃ t, Band (q*s) lo hi e t (actual q = true)) :
    let count := gridCount d actual
    count*s < hi-lo + 2*e + s ∧ hi-lo < count*s + 2*e + s := by
  have bound := rounded_grid_error (el := e) (eu := e) positive order extent actual
    (fun q h => (path q h).choose_spec.inside)
    (fun q h => (path q h).choose_spec.outside)
  dsimp at *
  omega

/-- A nearest f32 cast cannot be worse than either adjacent multiple
    of 2^-24. This comparison alone allows the upper endpoint. -/
theorem cast53 {q ticks : Nat} (range : q < 2^53)
    (nearest : ∀ j : Nat, j ≤ 2^24 → distance ticks q ≤ distance (j * 2^29) q) :
    distance ticks q ≤ 2^28 := by
  have l := nearest (q / 2^29) (by omega)
  have r := nearest (q / 2^29 + 1) (by omega)
  unfold distance at *
  omega

theorem depth (read initial : Nat → Nat) (sub : Nat → Nat → Nat) (j q : Nat) :
    let n := (walk read sub initial q j).1
    2^j ≤ n ∧ n < 2^(j+1) := by
  induction j with
  | zero => simp [walk]
  | succ j ih =>
    simp only [walk,step,NativeTrajectory.terminalStep,Nat.pow_succ] at *
    split <;> first | omega | split <;> omega

theorem key_frequency {read initial : Nat → Nat} {d s start u k n lo hi e : Nat}
    (sub : Nat → Nat → Nat) (path : Path read (d*s) start u k n lo hi e)
    (positive : 0 < s) (order : lo ≤ hi) (extent : hi ≤ d*s)
    (starts : ∀ q, q < d → Band (q*s) 0 (d*s) start (initial q) True)
    (subtract : ∀ q, q < d → ∀ j, j < k →
      let (node,t) := walk read sub initial q j
      let a := read (2*node)
      0 < a → 0 < read (2*node+1) → a ≤ t → distance (sub t a) (t-a) ≤ u) :
    let actual := fun q => decide (NativeTrajectory.terminalKey
      (walk read sub initial q k).1 (2^k) = n - 2^k)
    let count := gridCount d actual
    count*s < hi-lo + 2*e + s ∧ hi-lo < count*s + 2*e + s := by
  have lower : 2^k ≤ n := by
    clear subtract order extent
    induction path with
    | root => simp
    | child dir _ _ _ ih => cases dir <;> simp [Nat.pow_succ] <;> omega
  apply frequency positive order extent
  intro q h
  have eq : NativeTrajectory.terminalKey (walk read sub initial q k).1 (2^k) = n - 2^k ↔
      (walk read sub initial q k).1 = n := by
    have := (depth read initial sub k q).1
    unfold NativeTrajectory.terminalKey
    omega
  refine ⟨(walk read sub initial q k).2, ?_⟩
  simpa only [decide_eq_true_eq, eq] using walk_band sub path (starts q h) (subtract q h)

theorem support {n a b t : Nat} (sub : Nat → Nat → Nat) (someMass : 0 < a+b) :
    let next := step sub n a b t
    (next.1 = n*2 → 0 < a) ∧ (next.1 = n*2+1 → 0 < b) := by
  simp only [step, NativeTrajectory.terminalStep, Bool.or_eq_true, decide_eq_true_eq]
  split <;> first | omega | split <;> omega

-- Units of 2^-60 represent both the tiny leaf and every input tick.
-- For a cast to binary32 the predecessor of 1 is 1 - 2^-24.
-- Nearest rounding misses by at most half this gap, with ties to even.
structure EndpointCast (cast : Nat → Nat) : Prop where
  gap : ∀ q, q < 2^53 → cast q = 2^60 ∨ cast q ≤ 2^60 - 2^36
  nearest : ∀ q, q < 2^53 → distance (cast q) (q * 128) ≤ 2^35
  even : cast (2^53 - 2^28) = 2^60

-- [1, 2^-30] and [1, 0] both have stored total 1, so multiplying
-- the cast by the stored total is exact. Only the right leaf differs.
def rightHit (cast : Nat → Nat) (right q : Nat) :=
  decide ((step Nat.sub 1 (2^60) right (cast q)).1 = 3)

theorem endpoint {cast : Nat → Nat} (c : EndpointCast cast) (q : Nat) (h : q < 2^53) :
    (rightHit cast 1 q = true ↔ 2^53 - 2^28 ≤ q) ∧ rightHit cast 0 q = false := by
  have gap := c.gap q h
  have near := c.nearest q h
  have tie := c.even
  unfold distance at near
  simp only [rightHit, step, NativeTrajectory.terminalStep, Bool.or_eq_true,
    decide_eq_true_eq, show ¬ (2:Nat)^60 ≤ 0 by decide, show ¬ (1:Nat) ≤ 0 by decide,
    Nat.le_refl, true_or, false_or, ↓reduceIte]
  split <;> simp only [decide_eq_false_iff_not, Nat.reduceMul, Nat.reduceAdd,
    Nat.reduceEqDiff, not_false_eq_true, and_true, true_iff, false_iff]
  all_goals by_cases eq : q = 2^53 - 2^28 <;> first | omega | subst q; omega

private theorem suffix_count (p : Nat → Bool) (a b : Nat)
    (hit : ∀ q, q < a+b → (p q = true ↔ a ≤ q)) :
    gridCount (a+b) p = b := by
  rw [gridCount, List.range_add, List.countP_append, List.countP_map]
  have before : (List.range a).countP p = 0 := by
    apply List.countP_eq_zero.mpr
    intro q h
    have := List.mem_range.mp h
    rw [hit q (by omega)]
    omega
  rw [before, Nat.zero_add]
  exact ((List.countP_eq_length (l := List.range b) (p := p ∘ (a + ·))).mpr (by
    intro q h
    have := List.mem_range.mp h
    exact (hit (a+q) (by omega)).mpr (by omega))).trans List.length_range

theorem endpoint_count {cast : Nat → Nat} (c : EndpointCast cast) :
    gridCount (2^53) (rightHit cast 1) = 2^28 ∧
    gridCount (2^53) (rightHit cast 0) = 0 := by
  constructor
  · have size : 2^53 - 2^28 + 2^28 = (2:Nat)^53 := by decide
    have hits := suffix_count (rightHit cast 1) (2^53 - 2^28) (2^28)
    rw [size] at hits
    exact hits fun q h => (endpoint c q h).1
  · have empty (n : Nat) (p : Nat → Bool) (miss : ∀ q, q < n → p q = false) :
        gridCount n p = 0 := by
      apply List.countP_eq_zero.mpr
      intro q h
      rw [miss q (List.mem_range.mp h)]
      decide
    exact empty (2^53) (rightHit cast 0) fun q h => (endpoint c q h).2

-- A coarse nearest grid witnesses consistency of the endpoint conditions.
-- It need not approximate binary32 spacing away from the endpoint.
example : EndpointCast (fun q => ((q + 2^28) / 2^29) * 2^36) := by
  constructor
  · intro q h
    omega
  · intro q h
    unfold distance
    omega
  · decide

theorem endpoint_bias {cast : Nat → Nat} (c : EndpointCast cast) :
    let share := (gridCount (2^53) (rightHit cast 1) : Rat) / (2^53 : Nat)
    share = 1 / (2^25 : Nat) ∧ 1 / ((2^60 + 1 : Nat) : Rat) < share := by
  dsimp only
  rw [(endpoint_count c).1]
  decide +kernel

#print axioms endpoint_bias
#print axioms endpoint_count

-- A lost positive leaf need not retain its ideal frequency.
example : gridCount 4 (fun q => decide ((step Nat.sub 1 0 3 q).1 = 2)) = 0 ∧
    gridCount 4 (fun q => decide (q < 1)) = 1 := by decide

-- On a tie the upper interval owns the tick. A rounded endpoint still
-- selects the sole positive child, even when the other child is last.
example : step Nat.sub 1 2 2 2 = (3,0) ∧ step Nat.sub 1 4 0 4 = (2,4) := by decide

#print axioms root
#print axioms split_band
#print axioms frequency
#print axioms cast53
#print axioms key_frequency
#print axioms support
end FiniteTree
