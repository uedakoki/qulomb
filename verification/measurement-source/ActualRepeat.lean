import TryEachShot.Funs

open Aeneas Aeneas.Std
open Qulomb_try_each_shot.simulator.cpu.sampling

namespace ActualRepeat

def replay {S E : Type} (shot : S → core.result.Result Unit E × S) : Nat → S → core.result.Result Unit E × S
  | 0, state => (.Ok (), state)
  | n+1, state =>
    match shot state with
    | (.Ok (), next) => replay shot n next
    | (.Err error, next) => (.Err error, next)

theorem repeat_source_loop {S E : Type}
    (inst : core.ops.function.FnMut S Unit (core.result.Result Unit E))
    (stepShot : S → core.result.Result Unit E × S)
    (leaf : ∀ state, inst.call_mut state () ⦃ out => out = stepShot state ⦄)
    (shots start : Usize) (initial : S) (valid : start.val ≤ shots.val) :
    try_each_shot_loop inst shots initial start
      ⦃ out => out = replay stepShot (shots.val - start.val) initial ⦄ := by
  let expected := replay stepShot (shots.val - start.val) initial
  let inv : S × Usize → Prop := fun (state, n) =>
    n.val ≤ shots.val ∧ replay stepShot (shots.val-n.val) state = expected
  let measure := fun (pair : S × Usize) => shots.val-pair.2.val
  unfold try_each_shot_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨state, n⟩ ⟨hn, ih⟩
    unfold try_each_shot_loop.body
    by_cases inBounds : n.val < shots.val
    · have index : n < shots := by scalar_tac
      simp only [index, ↓reduceIte]
      apply WP.spec_bind (leaf state)
      rintro _ rfl
      have cnt : shots.val - n.val = (shots.val - (n.val+1)) + 1 := by omega
      rw [cnt] at ih
      rcases ht : stepShot state with ⟨r,next⟩
      cases r with
      | Ok u =>
        cases u
        simp [replay, ht, core.result.Result.Insts.CoreOpsTry.branch] at ih ⊢
        step
        refine ⟨⟨by omega, ?_⟩, ?_⟩
        · rw [completed1_post]; exact ih
        · change shots.val-completed1.val < shots.val-n.val
          omega
      | Err error =>
        simp [replay, ht, core.result.Result.Insts.CoreOpsTry.branch] at ih ⊢
        simpa [ht, core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame, core.convert.FromSame.from] using ih
    · have index : ¬ n < shots := by scalar_tac
      simp only [index, ↓reduceIte]
      rw [show shots.val - n.val = 0 by omega] at ih
      simpa [replay] using ih
  · exact ⟨valid, rfl⟩

theorem repeated_source_exact {S E : Type}
    (inst : core.ops.function.FnMut S Unit (core.result.Result Unit E))
    (stepShot : S → core.result.Result Unit E × S)
    (leaf : ∀ state, inst.call_mut state () = .ok (stepShot state))
    (shots : Usize) (initial : S) :
    try_each_shot inst shots initial ⦃ out => out = replay stepShot shots.val initial ⦄ := by
  unfold try_each_shot
  simpa using repeat_source_loop inst stepShot (fun s => by rw [leaf, WP.spec_ok]) shots 0#usize initial (by simp)

theorem replay_add {S E : Type} (shot : S → core.result.Result Unit E × S)
    (a b : Nat) (initial : S) :
    replay shot (a+b) initial =
      match replay shot a initial with
      | (.Ok (), next) => replay shot b next
      | (.Err error, next) => (.Err error, next) := by
  induction a generalizing initial with
  | zero => simp [replay]
  | succ a ih =>
    rw [show a+1+b = (a+b)+1 by omega]
    rcases ht : shot initial with ⟨tag, next⟩
    cases tag with
    | Ok a => cases a; simp [replay, ht, ih]
    | Err error => simp [replay, ht]

theorem repeated_source_first_failure {S E : Type}
    (inst : core.ops.function.FnMut S Unit (core.result.Result Unit E))
    (stepShot : S → core.result.Result Unit E × S)
    (leaf : ∀ state, inst.call_mut state () = .ok (stepShot state))
    (shots : Usize) (initial before after : S) (done : Nat) (err : E)
    (notLast : done < shots.val) (prior : replay stepShot done initial = (.Ok (), before))
    (failed : stepShot before = (.Err err, after)) :
    try_each_shot inst shots initial ⦃ out => out = (.Err err, after) ⦄ := by
  apply WP.spec_mono (repeated_source_exact inst stepShot leaf shots initial)
  intro out ho
  rw [ho, show shots.val = done + (shots.val - done) by omega, replay_add, prior]
  rw [show shots.val - done = (shots.val - (done+1)) + 1 by omega]
  simp [replay, failed]

#print axioms repeated_source_exact
#print axioms repeated_source_first_failure
end ActualRepeat
