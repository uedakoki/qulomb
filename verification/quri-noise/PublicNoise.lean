import Lean.Elab.Command
import Lean.Util.CollectAxioms
import NoiseAdmission
import Schedule
import Kraus
import NativeCpuTrajectory

namespace PublicNoise
open Schedule Kraus Lean.Grind
variable {G N I R : Type}

-- A gate consumes the current boundary. A channel at that boundary cannot follow it.
private theorem different (k : Nat) (g : G) (a b : List (G ⊕ N)) (n : N) :
    lower k (.inl g :: a) ≠ lower k (.inr n :: b) := by
  intro h
  have same := congrArg Prod.snd h
  simp only [lower] at same
  have le := lower_ge (k+1) a (k,n) (by rw [same]; simp)
  exact Nat.not_succ_le_self k le

theorem unique_trace (k : Nat) (a b : List (G ⊕ N)) (same : lower k a = lower k b) :
    a = b := by
  induction a generalizing b k with
  | nil =>
    cases b with
    | nil => rfl
    | cons y b => cases y <;> simp [lower] at same
  | cons x a ih =>
    cases b with
    | nil => cases x <;> simp [lower] at same
    | cons y b =>
      cases x <;> cases y
      · simp [lower] at same
        rw [same.1.1, ih (k+1) b (Prod.ext same.1.2 same.2)]
      · exact False.elim (different _ _ _ _ _ same)
      · exact False.elim (different _ _ _ _ _ same.symm)
      · simp [lower] at same
        rw [same.2.1, ih k b (Prod.ext same.1 same.2.2)]

-- The exact scheduled payload at each boundary goes to the matching occurrence,
-- including repeated owners and distinct target orders at the same boundary.
theorem native_entry {M : Type} (tail : List (List Nat × Nat))
    (steps : List (GateStep G (List Nat × Nat))) (lookup : Nat → M)
    (i k owner : Nat) (targets : List Nat)
    (atSource : (lower 0 (source tail steps)).2[i]? = some (k,targets,owner)) :
    (NoiseAdmission.nativePlacements (plan 0 tail steps) lookup)[i]? =
      some (k,targets,lookup owner) := by
  rw [placement] at atSource
  exact NoiseAdmission.placement_at _ _ _ _ _ _ atSource

-- The decoder includes the ordered targets of each occurrence. A gate has one Kraus operator.
theorem ordered_observation [CommSemiring R] (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (gate : G → Mat I R) (channelAt : N → List (Mat I R))
    (tail : List N) (steps : List (GateStep G N)) (executed : List (G ⊕ N))
    (inputs : lower 0 executed = (native steps, plan 0 tail steps))
    (states : List (I → R)) (observable : Mat I R) :
    let decode := Sum.elim (fun g => [gate g]) channelAt
    observe basis observable ((executed.map decode).foldl
      (fun rho ks => channel basis star ks rho) (mix star states)) =
    total (((source tail steps).map decode).foldl (fun xs ks => paths basis ks xs) states)
      (fun v => observe basis observable (outer star v)) := by
  dsimp only
  rw [unique_trace 0 executed (source tail steps) (inputs.trans (placement 0 tail steps).symm),
      sequence_mix basis star z add mul, observe_mix]

open NativeCpuTrajectory

-- Each reached shot uses its own schedule/draws but starts at the same source state.
theorem reset_and_count {S E : Type} (initial : S)
    (execute : Nat → S → Except E S) (read : Nat → S → Except E Nat)
    (shots : List Nat) (rows : List Nat) (keys : List Nat)
    (done : collect (fun i => shot (execute i) (read i) (.ok initial))
      (fun acc key => .ok (key :: acc)) rows shots = .ok keys) :
    keys = (shots.filterMap fun i => ((execute i initial).bind (read i)).toOption).reverse ++ rows ∧
    keys.length = shots.length + rows.length := by
  induction shots generalizing rows with
  | nil => simp [collect] at done; simp [done]
  | cons i rest ih =>
    cases h : execute i initial with
    | error e => simp [collect, shot, h, Bind.bind, Except.bind] at done
    | ok s =>
      cases r : read i s with
      | error e => simp [collect, shot, h, r, Bind.bind, Except.bind] at done
      | ok key =>
        simp [collect, shot, h, r, Bind.bind, Except.bind] at done
        obtain ⟨order, len⟩ := ih (key :: rows) done
        constructor
        · simpa [h, r, Bind.bind, Except.bind, Except.toOption] using order
        · simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using len

-- Even if rounded subtraction misses every interval, fallback is a positive branch.
private theorem scan_member (p : Scanner) (ws : List Rat) (t : Rat) (i j : Nat)
    (last : Option Nat) (hit : scan p ws t i last = some j) :
    last = some j ∨ ∃ k w, ws[k]? = some w ∧ i + k = j ∧ p.positive w = true := by
  induction ws generalizing t i last with
  | nil => exact .inl hit
  | cons w ws ih =>
    rw [scan] at hit
    split at hit
    · rename_i h
      exact .inr ⟨0,w,rfl,Option.some.inj hit,(Bool.and_eq_true_iff.mp h).1⟩
    · rcases ih _ _ _ hit with prev | ⟨k,x,atK,pos,yes⟩
      · split at prev
        · exact .inr ⟨0,w,rfl,Option.some.inj prev,by assumption⟩
        · exact .inl prev
      · exact .inr ⟨k+1,x,by simpa using atK,by omega,yes⟩

theorem positive_selected (p : Scanner) (ws : List Rat) (threshold : Rat) (j : Nat)
    (positive : ∀ x, p.positive x = true → 0 < x)
    (hit : scan p ws threshold 0 none = some j) :
    ∃ w, ws[j]? = some w ∧ 0 < w := by
  rcases scan_member p ws threshold 0 j none hit with bad | ⟨k,w,h,eq,yes⟩
  · contradiction
  · exact ⟨w,by simpa [← eq] using h,positive w yes⟩

-- The scale law concerns the mass of the re-applied state, not the preview.
theorem normalized_contribution [CommSemiring R] {E : Type} (star : R → R)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (reapply : Nat → Except E ((I → R) × R))
    (normalize : (I → R) → R → Except E (I → R)) (j : Nat) (v out : I → R)
    (mass scale : R) (unit : mass * scale * star scale = 1)
    (produced : reapply j = .ok (v,mass))
    (scaled : normalize v mass = .ok (fun i => scale * v i))
    (done : collapse reapply normalize (.ok j) = .ok out) (r c : I) :
    mass * outer star out r c = outer star v r c := by
  simp [collapse, Bind.bind, Except.bind, produced, scaled] at done
  rw [← done]
  exact weighted_outer star mul mass scale unit v r c

-- Neither a partial histogram nor a later error replaces the first failure.
theorem first_failure {E Rows : Type} (perform : Nat → Except E Nat)
    (insert : Rows → Nat → Except E Rows) (start before : Rows)
    (front pending : List Nat) (i : Nat) (err : E)
    (prior : collect perform insert start front = .ok before)
    (failed : perform i = .error err ∨
      ∃ key, perform i = .ok key ∧ insert before key = .error err) :
    collect perform insert start (front ++ i :: pending) = .error err := by
  induction front generalizing start with
  | nil =>
    have : start = before := Except.ok.inj prior
    subst start
    rcases failed with h | ⟨key,h,bad⟩ <;> simp_all [collect, Bind.bind, Except.bind]
  | cons a tail ih =>
    cases h : perform a with
    | error e => simp [collect,h,Bind.bind,Except.bind] at prior
    | ok key =>
      cases ins : insert start key with
      | error e => simp [collect,h,ins,Bind.bind,Except.bind] at prior
      | ok next =>
        simp [collect,h,ins,Bind.bind,Except.bind] at prior ⊢
        exact ih next prior

end PublicNoise

run_cmd do
  for decl in [``PublicNoise.unique_trace, ``PublicNoise.native_entry,
      ``PublicNoise.ordered_observation, ``PublicNoise.reset_and_count,
      ``PublicNoise.positive_selected, ``PublicNoise.normalized_contribution,
      ``PublicNoise.first_failure] do
    for axiomName in ← Lean.collectAxioms decl do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains axiomName do
        Lean.throwError m!"unexpected axiom {axiomName} in {decl}"
