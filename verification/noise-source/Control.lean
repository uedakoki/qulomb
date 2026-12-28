import Noise.Funs
import Schedule
import Kraus
open Aeneas Aeneas.Std Noise.simulator.density
namespace Schedule
set_option maxHeartbeats 1000000
variable {G A E B S : Type}
def event : G ⊕ A → Scheduled G A
  | .inl g => .Gate g
  | .inr a => .Channel a

def visit (op : S → Scheduled G A → core.result.Result Unit E × S) (s : S) :
    List (G ⊕ A) → core.result.Result Unit E × S
  | [] => (.Ok (), s)
  | x :: xs =>
    match op s (event x) with
    | (.Ok (), next) => visit op next xs
    | (.Err err, next) => (.Err err, next)

theorem replayLower
    (read : core.ops.function.Fn B A Usize)
    (call : core.ops.function.FnMut S (Scheduled G A) (core.result.Result Unit E))
    (k : A → Usize) (b : B) (bound : ∀ a, read.call b a = .ok (k a))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (leaf : ∀ s x, call.call_mut s x = .ok (op s x))
    (gates : Slice G) (apps : Slice A) (initial : S)
    (trace : List (G ⊕ A))
    (hg : gates.val = (lower 0 trace).1)
    (ha : apps.val.map (fun a => ((k a).val, a)) = (lower 0 trace).2) :
    try_schedule read call gates apps b initial ⦃ out => out = visit op initial trace ⦄ := by
  let expect := visit op initial trace
  let inv : S × Usize × Usize → Prop := fun (s,i,j) =>
    i.val ≤ gates.val.length ∧ j.val ≤ apps.val.length ∧
    ∃ rest, gates.val.drop i.val = (lower i.val rest).1 ∧
      (apps.val.drop j.val).map (fun a => ((k a).val, a)) = (lower i.val rest).2 ∧
      visit op s rest = expect
  let measure := fun (x : S × Usize × Usize) =>
    gates.val.length - x.2.1.val + (apps.val.length - x.2.2.val)
  unfold try_schedule try_schedule_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨s,i,j⟩ ⟨hi,hj,rest,hg',ha',hv⟩
    unfold try_schedule_loop.body
    cases rest with
    | nil =>
      have ig : i.val = gates.val.length := by simpa [lower, Nat.le_antisymm_iff, hi] using hg'
      have ja : j.val = apps.val.length := by simpa [lower, Nat.le_antisymm_iff, hj] using ha'
      have ag : ¬ i < Slice.len gates := by scalar_tac
      have aj : ¬ j < Slice.len apps := by scalar_tac
      simp [aj, ag, visit] at hv ⊢
      exact hv
    | cons e rest =>
      cases e with
      | inr a =>
        have hj' : j.val < apps.val.length := by
          by_contra hn
          rw [List.drop_eq_nil_of_le (by omega)] at ha'
          simp [lower] at ha'
        have aj : j < Slice.len apps := by scalar_tac
        rw [List.drop_eq_getElem_cons hj'] at ha'
        simp only [lower,List.map_cons,List.cons.injEq,Prod.mk.injEq] at ha'
        simp only [aj, ↓reduceIte]
        step
        subst t
        have same : k a = i := by
          have hk := ha'.1.1
          rw [ha'.1.2] at hk
          scalar_tac
        rw [bound]
        simp [same,ha'.1.2]
        rw [leaf]
        rcases hop : op s (.Channel a) with ⟨result,next⟩
        cases result with
        | Ok u =>
          cases u
          simp [visit,event,hop,core.result.Result.Insts.CoreOpsTry.branch] at hv ⊢
          step
          refine ⟨⟨hi, by omega, rest, hg', ?_, hv⟩, ?_⟩
          · rw [app1_post]; exact ha'.2
          · simp only [measure]; omega
        | Err err =>
          simpa [visit,event,hop,core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
            core.convert.FromSame,core.convert.FromSame.from] using hv
      | inl g =>
        have hi' : i.val < gates.val.length := by
          by_contra hn
          rw [List.drop_eq_nil_of_le (by omega)] at hg'
          simp [lower] at hg'
        have ig : i < Slice.len gates := by scalar_tac
        rw [List.drop_eq_getElem_cons hi'] at hg'
        simp only [lower,List.cons.injEq] at hg'
        simp only [lower] at ha'
        by_cases hj' : j.val < apps.val.length
        case' pos =>
          have aj : j < Slice.len apps := by scalar_tac
          have diff : k (apps.val[j.val]'hj') ≠ i := by
            have ge := lower_ge (i.val+1) rest ((k (apps.val[j.val]'hj')).val,apps.val[j.val]'hj')
            rw [← ha', List.drop_eq_getElem_cons hj'] at ge
            have lt := ge (by rw [List.map_cons]; exact List.mem_cons_self)
            simp only at lt
            scalar_tac
          simp only [aj, ↓reduceIte]
          step
          subst t
          rw [bound]
          simp [diff,ig]
        case' neg =>
          have aj : ¬ j < Slice.len apps := by scalar_tac
          simp only [aj,ig, ↓reduceIte]
        all_goals
          step
          subst_vars
          rw [hg'.1, leaf]
          rcases hop : op s (.Gate g) with ⟨result,next⟩
          cases result with
          | Ok u =>
            cases u
            simp [visit,event,hop,core.result.Result.Insts.CoreOpsTry.branch] at hv ⊢
            step
            refine ⟨⟨by omega, hj, rest, ?_, ?_, hv⟩, ?_⟩
            · rw [gate1_post]; exact hg'.2
            · rw [gate1_post]; exact ha'
            · simp only [measure]; omega
          | Err err =>
            simpa [visit,event,hop,core.result.Result.Insts.CoreOpsTry.branch,
              core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
              core.convert.FromSame,core.convert.FromSame.from] using hv
  · exact ⟨by simp, by simp, trace, by simpa, by simpa, rfl⟩

theorem replay
    (read : core.ops.function.Fn B A Usize)
    (call : core.ops.function.FnMut S (Scheduled G A) (core.result.Result Unit E))
    (k : A → Usize) (b : B) (bound : ∀ a, read.call b a = .ok (k a))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (leaf : ∀ s x, call.call_mut s x = .ok (op s x))
    (gates : Slice G) (apps : Slice A) (initial : S)
    (tail : List A) (steps : List (GateStep G A))
    (hg : gates.val = native steps)
    (ha : apps.val.map (fun a => ((k a).val, a)) = plan 0 tail steps) :
    try_schedule read call gates apps b initial ⦃ out => out = visit op initial (source tail steps) ⦄ := by
  apply replayLower read call k b bound op leaf gates apps initial (source tail steps)
  · simpa [placement] using hg
  · simpa [placement] using ha

-- Exact-model composition. The actual numerical leaves must separately justify
-- their refinement (including rounding); this theorem does not assume success.
theorem visit_mixture {I R : Type} [Lean.Grind.CommSemiring R]
    (basis : List I) (star : R → R) (z : star 0 = 0)
    (add : ∀ a b, star (a+b) = star a + star b) (mul : ∀ a b, star (a*b) = star a * star b)
    (ops : G ⊕ A → List (Kraus.Mat I R))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (decode : S → Kraus.Mat I R)
    (step_ok : ∀ s e t, op s (event e) = (.Ok (), t) →
      decode t = Kraus.channel basis star (ops e) (decode s))
    (trace : List (G ⊕ A)) (s t : S) (vs : List (I → R))
    (init : decode s = Kraus.mix star vs) (ok : visit op s trace = (.Ok (), t)) :
    decode t = Kraus.mix star
      ((trace.map ops).foldl (fun xs ks => Kraus.paths basis ks xs) vs) := by
  rw [← Kraus.sequence_mix basis star z add mul, ← init]
  clear init vs
  induction trace generalizing s with
  | nil =>
    simp [visit] at ok
    subst t
    rfl
  | cons e rest ih =>
    rcases h : op s (event e) with ⟨result,next⟩
    cases result with
    | Err err => simp [visit,h] at ok
    | Ok u =>
      cases u
      simp [visit,h] at ok
      rw [ih next ok,step_ok s e next h]
      rfl

/-- info: 'Schedule.replay' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms replay
/-- info: 'Schedule.visit_mixture' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms visit_mixture
end Schedule

namespace CpuTrajectorySchedule
variable {G A S E : Type}

-- We identify the first reached typed error by a successful prior prefix
-- and the actual failing callback. For this result no callback premise
-- at all is required of the unvisited suffix.
def StopsAt (op : S → Scheduled G A → core.result.Result Unit E × S)
    (start after : S) (err : E) (trace : List (G ⊕ A)) : Prop :=
  ∃ front item tail before, trace = front ++ item :: tail ∧
    Schedule.visit op start front = (.Ok (),before) ∧
    op before (Schedule.event item) = (.Err err,after)

theorem visit_error (op : S → Scheduled G A → core.result.Result Unit E × S)
    (trace : List (G ⊕ A)) (start after : S) (e : E)
    (failed : Schedule.visit op start trace = (.Err e,after)) :
    StopsAt op start after e trace := by
  induction trace generalizing start with
  | nil => simp [Schedule.visit] at failed
  | cons item tail ih =>
    rcases callback : op start (Schedule.event item) with ⟨ret,s⟩
    cases ret with
    | Err err =>
      simp [Schedule.visit,callback] at failed
      obtain ⟨rfl,rfl⟩ := failed
      exact ⟨[],item,tail,start,rfl,rfl,callback⟩
    | Ok u =>
      cases u
      have failedTail : Schedule.visit op s tail = (.Err e,after) := by
        simpa [Schedule.visit,callback] using failed
      obtain ⟨front,bad,unvisited,before,split,successful,broke⟩ := ih s failedTail
      refine ⟨item::front,bad,unvisited,before,by simp [split],?_,broke⟩
      simpa [Schedule.visit,callback] using successful

end CpuTrajectorySchedule
