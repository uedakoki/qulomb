import NativeTrajectorySelector
import NativeCpuTrajectory
import MidSamplingLaw

namespace HostScan
open MidFloat (distance)
open MidSamplingLaw (gridCount rounded_grid_error)
open NativeTrajectorySelector

-- Arbitrary nonnegative masses, in a common unit fine enough for all
-- reached dyadic values (including the draw denominator). No unit norm.
structure Bin where
  ideal : Nat
  stored : Nat
  rounding : Nat

def cost (b : Bin) := distance b.stored b.ideal + b.rounding
def budget (bs : List Bin) := (bs.map cost).sum
def mass (bs : List Bin) := (bs.map Bin.ideal).sum

-- t is the remaining threshold on CPU/CUDA, the original threshold on
-- Metal. c is zero on CPU/CUDA and the cumulative sum on Metal.
structure Scan where
  metal : Bool
  op : Nat → Nat → Nat

def cut (s : Scan) (c w : Nat) := if s.metal then s.op c w else w
def advance (s : Scan) (t c w : Nat) :=
  if s.metal then (t, s.op c w) else (s.op t w, 0)

def first (s : Scan) (t c : Nat) : List Nat → Option Nat
  | [] => none
  | w :: ws =>
    if 0 < w ∧ t < cut s c w then some 0 else
      let next := advance s t c w
      (first s next.1 next.2 ws).map Nat.succ

theorem residual_source (op : Nat → Nat → Nat) (ws : List Nat) (t : Nat) :
    let pos := fun w : Nat => decide (0 < w)
    let lt := fun a b : Nat => decide (a < b)
    first ⟨false,op⟩ t 0 ws = cudaFirst op pos lt t ws ∧
    first ⟨false,op⟩ t 0 ws =
      NativeCpuTrajectory.first op pos lt (fun a b => decide (a ≤ b)) t ws := by
  induction ws generalizing t with
  | nil => exact ⟨rfl,rfl⟩
  | cons w ws ih =>
    obtain ⟨a,b⟩ := ih (op t w)
    simp [first,cut,advance,cudaFirst,NativeCpuTrajectory.first,← a,← b]

theorem prefix_source (op : Nat → Nat → Nat) (ws : List Nat) (t c : Nat) :
    first ⟨true,op⟩ t c ws =
      metalFirst op (fun w => decide (0 < w)) (fun a b => decide (a < b)) t c ws := by
  induction ws generalizing c with
  | nil => rfl
  | cons w ws ih => simp [first,cut,advance,metalFirst,ih]

-- Only additions and missed subtractions actually executed need a bound.
def Local (s : Scan) (t c : Nat) : List Bin → Prop
  | [] => True
  | b :: bs =>
    (if s.metal then distance (s.op c b.stored) (c+b.stored) ≤ b.rounding ∧
        (b.stored = 0 → s.op c b.stored = c)
     else c = 0 ∧ (b.stored ≤ t → distance (s.op t b.stored) (t-b.stored) ≤ b.rounding)) ∧
    (¬(0 < b.stored ∧ t < cut s c b.stored) →
      let next := advance s t c b.stored
      Local s next.1 next.2 bs)

def Near (x lo e t c : Nat) := c ≤ t ∧ distance (lo+t) (x+c) ≤ e

private theorem turn {s : Scan} {x lo e t c : Nat} {b : Bin} {bs : List Bin}
    (near : Near x lo e t c) (ops : Local s t c (b::bs)) :
    let next := advance s t c b.stored
    if 0 < b.stored ∧ t < cut s c b.stored then x < lo+b.ideal+(e+cost b)
    else Near x (lo+b.ideal) (e+cost b) next.1 next.2 := by
  obtain ⟨mode,op⟩ := s
  cases mode <;> simp only [Local, cut, advance, Bool.false_eq_true, ↓reduceIte,
    Near, cost, distance] at *
  all_goals
    obtain ⟨⟨a,h⟩,_⟩ := ops
    split
    · omega
    · first | omega | specialize h (by omega); omega

theorem window (s : Scan) (pre post : List Bin) (b : Bin) {x lo e t c : Nat}
    (near : Near x lo e t c) (ops : Local s t c (pre ++ b :: post)) :
    let a := lo + mass pre
    let u := e + budget pre + cost b
    let hit := first s t c ((pre ++ b :: post).map Bin.stored) = some pre.length
    (a+u ≤ x → x+u < a+b.ideal → hit) ∧
      (hit → a ≤ x+u ∧ x < a+b.ideal+u) := by
  induction pre generalizing lo e t c with
  | nil =>
    have h := turn near ops
    simp only [List.nil_append,List.length_nil,List.map_cons,first,mass,budget,
      List.map_nil,List.sum_nil,Nat.add_zero]
    unfold Near at near
    split <;> rename_i branch
    · rw [ite_eq_left branch] at h
      unfold distance at near
      exact ⟨fun _ _ => rfl, fun _ => by omega⟩
    · rw [ite_eq_right branch] at h
      simp only [Near,distance] at h
      constructor
      · intro _ _; omega
      · simp
  | cons p pre ih =>
    have h := turn near ops
    simp only [List.cons_append,List.map_cons,List.length_cons,first]
    have hm : mass (p::pre) = p.ideal + mass pre := rfl
    have he : budget (p::pre) = cost p + budget pre := rfl
    rw [hm,he]
    split <;> rename_i branch
    · rw [ite_eq_left branch] at h
      constructor
      · intro _ _; omega
      · simp
    · rw [ite_eq_right branch] at h
      have tail := ih h (ops.2 branch)
      simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using tail

theorem missed (s : Scan) (bs : List Bin) {x lo e t c : Nat}
    (near : Near x lo e t c) (ops : Local s t c bs)
    (noneHit : first s t c (bs.map Bin.stored) = none) :
    lo + mass bs ≤ x + (e + budget bs) := by
  induction bs generalizing lo e t c with
  | nil => simp [mass,budget]; unfold Near distance at near; omega
  | cons b bs ih =>
    have h := turn near ops
    simp only [List.map_cons,first] at noneHit
    split at noneHit
    · contradiction
    · rename_i branch
      rw [ite_eq_right branch] at h
      have tail := ih h (ops.2 branch) (Option.map_eq_none_iff.mp noneHit)
      change lo + (b.ideal + mass bs) ≤ x + (e + (cost b + budget bs))
      omega

-- A fallback can add at most one key on a missed draw. Keep the count
-- of such draws separate instead of assuming a first crossing exists.
private theorem fallback (d i : Nat) (pick : Nat → Option Nat) (last : Option Nat) :
    let hits := gridCount d (fun q => decide (pick q = some i))
    let returned := gridCount d (fun q => decide ((pick q <|> last) = some i))
    hits ≤ returned ∧ returned ≤ hits + gridCount d (fun q => (pick q).isNone) := by
  induction d with
  | zero => simp [gridCount]
  | succ d ih =>
    simp only [gridCount,List.range_succ,List.countP_append,List.countP_singleton] at *
    cases h : pick d with
    | none => simp at ih ⊢; split <;> omega
    | some k => simp at ih ⊢; omega

theorem frequency (s : Scan) (pre post : List Bin) (b : Bin) (last : Option Nat)
    {d total e : Nat} (positive : 0 < total)
    (whole : mass (pre ++ b::post) = d*total) (start : Nat → Nat)
    (draw : ∀ q, q < d → distance (start q) (q*total) ≤ e)
    (ops : ∀ q, q < d → Local s (start q) 0 (pre ++ b::post)) :
    let pick := fun q => first s (start q) 0 ((pre ++ b::post).map Bin.stored)
    let count := gridCount d (fun q => decide ((pick q <|> last) = some pre.length))
    let u := e + budget pre + cost b
    let v := e + budget (pre ++ b::post)
    count * total < b.ideal + 2*u + v + 2*total ∧
    b.ideal < count * total + 2*u + total := by
  intro pick count u v
  have near (q) (h : q < d) : Near (q*total) 0 e (start q) 0 :=
    ⟨by omega, by simpa using draw q h⟩
  have band (q) (h : q < d) := window s pre post b (near q h) (ops q h)
  have extent : mass pre + b.ideal ≤ d*total := by
    simp only [mass,List.map_append,List.map_cons,List.sum_append,List.sum_cons] at *
    omega
  have hits := rounded_grid_error (a := mass pre) (b := mass pre + b.ideal)
    (el := u) (eu := u) positive (by omega) extent
    (fun q => decide (pick q = some pre.length))
    (fun q h l r => decide_eq_true ((band q h).1 (by simpa [u] using l) (by simpa [u] using r)))
    (fun q h eq => by simpa [u] using (band q h).2 (of_decide_eq_true eq))
  have misses := rounded_grid_error (a := d*total) (b := d*total) (el := v) (eu := 0)
    positive (Nat.le_refl _) (Nat.le_refl _) (fun q => (pick q).isNone) (by intros; omega)
    (by
      intro q h noneHit
      have low := missed s _ (near q h) (ops q h) (Option.isNone_iff_eq_none.mp noneHit)
      rw [Nat.zero_add,whole] at low
      exact ⟨low, by simpa using Nat.mul_lt_mul_of_pos_right h positive⟩)
  obtain ⟨lower,upper⟩ := fallback d pre.length pick last
  have le := Nat.mul_le_mul_right total lower
  have ge := Nat.mul_le_mul_right total upper
  rw [Nat.add_mul] at ge
  dsimp only at hits misses
  unfold count
  omega

-- A one-unit perturbation preserves total mass but changes a boundary hit.
example : first ⟨false,Nat.sub⟩ 5 0 [5,0,5] = some 2 ∧
    first ⟨false,Nat.sub⟩ 5 0 [6,0,4] = some 0 := by decide

#print axioms frequency
#print axioms residual_source
#print axioms prefix_source
#print axioms window
#print axioms missed
end HostScan
