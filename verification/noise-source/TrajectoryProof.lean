import Block.Funs
open Aeneas Aeneas.Std Block.simulator.trajectory
namespace NoiseTrajectory

def finish {W S E : Type} (pick : List W → core.result.Result Usize E)
    (collapse : S → Nat → core.result.Result W E × S) (ws : List W) (s : S) :
    core.result.Result Unit E × List W × S :=
  match pick ws with
  | .Err e => (.Err e, ws, s)
  | .Ok selected =>
    match collapse s selected.val with
    | (.Err e, after) => (.Err e, ws, after)
    | (.Ok _, after) => (.Ok (), ws, after)

def protocol {W S E : Type} (pick : List W → core.result.Result Usize E)
    (weigh collapse : S → Nat → core.result.Result W E × S) (ws : List W) (s : S) :
    List Nat → core.result.Result Unit E × List W × S
  | [] => finish pick collapse ws s
  | i :: rest =>
    match weigh s i with
    | (.Err e, next) => (.Err e, ws,next)
    | (.Ok w, next) => protocol pick weigh collapse (ws.set i w) next rest

theorem actual_protocol {W S E P : Type}
    (select : core.ops.function.FnOnce P (Slice W) (core.result.Result Usize E))
    (perform : core.ops.function.FnMut S BranchVisit (core.result.Result W E))
    (pick : List W → core.result.Result Usize E)
    (weigh collapse : S → Nat → core.result.Result W E × S)
    (branch : P)
    (chosen : ∀ ws, select.call_once branch ws = .ok (pick ws.val))
    (weight : ∀ s (i : Usize), perform.call_mut s (.Weight i) = .ok (weigh s i.val))
    (commit : ∀ s (i : Usize), perform.call_mut s (.Collapse i) = .ok (collapse s i.val))
    (weights : Slice W) (initial : S) :
    select_and_collapse select perform weights branch initial ⦃ out =>
      (out.1,out.2.1.val,out.2.2) = protocol pick weigh collapse weights.val initial (List.range' 0 weights.val.length) ⦄ := by
  let remainder (ws : Slice W) (i : Usize) := List.range' i.val (ws.val.length-i.val)
  let expect := protocol pick weigh collapse weights.val initial (List.range' 0 weights.val.length)
  let inv : Slice W × S × Usize → Prop := fun (ws,s,i) =>
    i.val ≤ ws.val.length ∧ protocol pick weigh collapse ws.val s (remainder ws i) = expect
  let measure : Slice W × S × Usize → Nat := fun (ws,_,i) => ws.val.length-i.val
  unfold select_and_collapse select_and_collapse_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨ws,s,i⟩ ⟨hi,he⟩
    unfold select_and_collapse_loop.body
    by_cases h : i.val < ws.val.length
    · have hc : i < Slice.len ws := by scalar_tac
      simp only [hc,↓reduceIte]
      rw [weight]
      have zs : remainder ws i = i.val :: List.range' (i.val+1) (ws.val.length-(i.val+1)) := by
        unfold remainder
        have hn : ws.val.length-i.val = ws.val.length-(i.val+1)+1 := by omega
        rw [hn,List.range'_succ]
      rw [zs] at he
      rcases hw : weigh s i.val with ⟨result,state⟩
      cases result with
      | Ok value =>
        simp [protocol,hw,core.result.Result.Insts.CoreOpsTry.branch] at he ⊢
        step
        step
        case hbound =>
          rw [index_mut_back_post]
          simp only [Slice.set,Slice.setAtNat_length]
          exact h
        step
        have same : (index_mut_back t).val = ws.val := by
          simp [index_mut_back_post,t_post,Slice.set,Slice.setAtNat,List.set_getElem_self]
        have vals : s.val = ws.val.set i.val value := by
          simp [s_post,Slice.set,Slice.setAtNat,same]
        have length : s.val.length = ws.val.length := by simp [vals]
        refine ⟨⟨by scalar_tac, ?_⟩, by simp [measure,length]; scalar_tac⟩
        simpa [remainder,vals,length,show operator1.val = i.val+1 by scalar_tac] using he
      | Err e =>
        simpa [protocol,hw,core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame,core.convert.FromSame.from] using he
    · have hc : ¬i < Slice.len ws := by scalar_tac
      simp only [hc,↓reduceIte]
      rw [chosen]
      have zs : remainder ws i = [] := by
        have z : ws.val.length-i.val = 0 := by omega
        simp [remainder,z]
      rw [zs] at he
      cases hp : pick ws.val with
      | Err e =>
        simpa [protocol,finish,hp,core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame,core.convert.FromSame.from] using he
      | Ok index =>
        simp [core.result.Result.Insts.CoreOpsTry.branch]
        rw [commit]
        rcases hd : collapse s index.val with ⟨result,next⟩
        cases result <;>
          simpa [protocol,finish,hp,hd,core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
            core.convert.FromSame,core.convert.FromSame.from] using he
  · exact ⟨by simp,by simp [remainder,expect]⟩

/-- info: 'NoiseTrajectory.actual_protocol' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_protocol
end NoiseTrajectory
