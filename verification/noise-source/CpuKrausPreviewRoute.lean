import CpuKrausSelectedEndpoint
import Lean.Util.CollectAxioms
import Lean.Elab.Command

open Aeneas Aeneas.Std SelectedNative CollapseRoute PickedTail
open simulator.trajectory

namespace CpuKrausPreviewRoute

-- A Weight event uses the same operator and live pair in either precision.
-- Only the represented producer is an opaque leaf. The emitted worker keeps
-- both live planes even when that worker returns its original typed error.
theorem weight32 (re im sr si r i : Slice F32) (channel : Channel) (slot : Usize)
    (outcome : Outcome)
    (produced : apply_kraus_f32 re im sr si channel slot = .ok (outcome,r,i)) :
    controlView32.call_mut (re,im,sr,si,channel) (.Weight slot) =
      .ok (outcome,(re,im,r,i,channel)) := by
  cases outcome <;> simp [controlView32, workerView, NativeSelectedRegistration.worker32,
    apply_channel.closure_2.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    observe, produced, core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    apply_channel.closure_2, Std.bind_ok]

theorem weight64 (re im sr si r i : Slice F64) (channel : Channel) (slot : Usize)
    (outcome : Outcome)
    (produced : apply_kraus_f64 re im sr si channel slot = .ok (outcome,r,i)) :
    controlView64.call_mut (re,im,sr,si,channel) (.Weight slot) =
      .ok (outcome,(re,im,r,i,channel)) := by
  cases outcome <;> simp [controlView64, workerView, NativeSelectedRegistration.worker64,
    apply_channel.closure_3.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    observe, produced, core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    apply_channel.closure_3, Std.bind_ok]

-- Order and publication spec independent of the emitted loop and slice API:
-- visit increasing original operator indices, write the matching slot once,
-- and stop at the first failed preview, before handing off to the picker.
def previewThen {S : Type} (weigh : S → Nat → Outcome × S)
    (selected : List F64 → S → core.result.Result Unit error.CoreError × S) :
    List Nat → List F64 → S → core.result.Result Unit error.CoreError × List F64 × S
  | [], ws, st => let (out,after) := selected ws st; (out,ws,after)
  | j::js, ws, st =>
    match weigh st j with
    | (.Ok value, after) => previewThen weigh selected js (ws.set j value) after
    | (.Err why, after) => (.Err why,ws,after)

def finish {S : Type} (pick : List F64 → Selection) (collapse : S → Nat → Outcome × S)
    (ws : List F64) (state : S) : core.result.Result Unit error.CoreError × S :=
  match pick ws with
  | .Err why => (.Err why,state)
  | .Ok slot =>
    let (out,after) := collapse state slot.val
    match out with
    | .Ok _ => (.Ok (),after)
    | .Err why => (.Err why,after)

-- The emitted full loop, not merely the final iteration. This is the formal
-- adapter view of the selected closures; it is not the external Rust ABI.
theorem emitted_preview_route {W : Type}
    (worker : core.ops.function.FnMut (Frame W) BranchVisit Outcome)
    (weigh collapse : Frame W → Nat → Outcome × Frame W)
    (word : U64) (pick : List F64 → Selection)
    (view : core.ops.function.FnOnce U64 (Slice F64) Selection)
    (weight : ∀ st (j : Usize), worker.call_mut st (.Weight j) = .ok (weigh st j.val))
    (commit : ∀ st (j : Usize), worker.call_mut st (.Collapse j) = .ok (collapse st j.val))
    (picked : ∀ ws : Slice F64, view.call_once word ws = .ok (pick ws.val))
    (weights : Slice F64) (initial : Frame W) :
    select_and_collapse view worker weights word initial ⦃ out =>
      (out.1,out.2.1.val,out.2.2) =
        previewThen weigh (finish pick collapse) (List.range weights.val.length) weights.val initial ⦄ := by
  let rest (ws : Slice F64) (i : Usize) := List.range' i.val (ws.val.length-i.val)
  let expect := previewThen weigh (finish pick collapse) (List.range weights.val.length) weights.val initial
  let inv : Slice F64 × Frame W × Usize → Prop := fun (ws,s,i) =>
    i.val ≤ ws.val.length ∧ previewThen weigh (finish pick collapse) (rest ws i) ws.val s = expect
  let remaining : Slice F64 × Frame W × Usize → Nat := fun (ws,_,i) => ws.val.length-i.val
  unfold select_and_collapse select_and_collapse_loop
  apply loop.spec_decr_nat remaining inv
  · rintro ⟨ws,s,i⟩ ⟨hi,he⟩
    by_cases inBounds : i.val < ws.val.length
    · have bounded : i < Slice.len ws := by scalar_tac
      simp only [select_and_collapse_loop.body, bounded, ↓reduceIte]
      rw [weight]
      have tail : rest ws i = i.val :: List.range' (i.val+1) (ws.val.length-(i.val+1)) := by
        unfold rest
        have size : ws.val.length-i.val = ws.val.length-(i.val+1)+1 := by omega
        rw [size,List.range'_succ]
      rw [tail] at he
      rcases leaf : weigh s i.val with ⟨result,after⟩
      cases result with
      | Ok value =>
        simp [previewThen,leaf,core.result.Result.Insts.CoreOpsTry.branch] at he ⊢
        step
        step
        case hbound =>
          rw [index_mut_back_post]
          simp only [Slice.set,Slice.setAtNat_length]
          exact inBounds
        step
        have same : (index_mut_back t).val = ws.val := by
          simp [index_mut_back_post,t_post]
        have vals : s.val = ws.val.set i.val value := by
          simp [s_post,Slice.set,Slice.setAtNat,same]
        have size : s.val.length = ws.val.length := by simp [vals]
        refine ⟨⟨by scalar_tac, ?_⟩, by simp [remaining,size]; scalar_tac⟩
        simpa [rest,vals,size,show operator1.val = i.val+1 by scalar_tac] using he
      | Err why =>
        simpa [previewThen,leaf,core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
          core.convert.FromSame,core.convert.FromSame.from] using he
    · have idx : i = Slice.len ws := by scalar_tac
      simp only [idx]
      rw [tail_uses_picker, picked]
      have nil : rest ws i = [] := by
        have size : ws.val.length-i.val = 0 := by omega
        simp [rest,size]
      rw [nil] at he
      cases hp : pick ws.val with
      | Err why => simpa [previewThen,finish,hp] using he
      | Ok slot =>
        simp only [Std.bind_ok]
        rw [commit]
        rcases hc : collapse s slot.val with ⟨result,after⟩
        cases result <;> simpa [previewThen,finish,hp,hc] using he
  · exact ⟨by simp,by simp [rest,expect,List.range_eq_range']⟩

-- A represented worker determines only the two scratch planes and its
-- result. The preview cannot replace the original live pair or channel.
def sameLive {W : Type}
    (produce : Frame W → Nat → Outcome × Slice W × Slice W)
    (st : Frame W) (j : Nat) : Outcome × Frame W :=
  let (tag,r,i) := produce st j
  (tag,(st.1,st.2.1,r,i,st.2.2.2.2))

theorem source_preview32
    (produce : Frame F32 → Nat → Outcome × Slice F32 × Slice F32)
    (collapse : Frame F32 → Nat → Outcome × Frame F32)
    (atWeight : ∀ (r i sr si : Slice F32) channel (j : Usize),
      apply_kraus_f32 r i sr si channel j = .ok (produce (r,i,sr,si,channel) j.val))
    (atCollapse : ∀ st (j : Usize), controlView32.call_mut st (.Collapse j) = .ok (collapse st j.val))
    (word : U64) (pick : List F64 → Selection)
    (view : core.ops.function.FnOnce U64 (Slice F64) Selection)
    (picked : ∀ ws : Slice F64, view.call_once word ws = .ok (pick ws.val))
    (weights : Slice F64) (initial : Frame F32) :
    select_and_collapse view controlView32 weights word initial ⦃ out =>
      (out.1,out.2.1.val,out.2.2) =
        previewThen (sameLive produce) (finish pick collapse)
          (List.range weights.val.length) weights.val initial ⦄ := by
  refine emitted_preview_route controlView32 (sameLive produce) collapse word pick view
    ?_ atCollapse picked weights initial
  rintro ⟨r,i,sr,si,channel⟩ j
  rcases step : produce (r,i,sr,si,channel) j.val with ⟨tag,re,im⟩
  have produced := (atWeight r i sr si channel j).trans (congrArg Result.ok step)
  simpa [sameLive,step] using weight32 r i sr si re im channel j tag produced

theorem source_preview64
    (produce : Frame F64 → Nat → Outcome × Slice F64 × Slice F64)
    (collapse : Frame F64 → Nat → Outcome × Frame F64)
    (atWeight : ∀ (r i sr si : Slice F64) channel (j : Usize),
      apply_kraus_f64 r i sr si channel j = .ok (produce (r,i,sr,si,channel) j.val))
    (atCollapse : ∀ st (j : Usize), controlView64.call_mut st (.Collapse j) = .ok (collapse st j.val))
    (word : U64) (pick : List F64 → Selection)
    (view : core.ops.function.FnOnce U64 (Slice F64) Selection)
    (picked : ∀ ws : Slice F64, view.call_once word ws = .ok (pick ws.val))
    (weights : Slice F64) (initial : Frame F64) :
    select_and_collapse view controlView64 weights word initial ⦃ out =>
      (out.1,out.2.1.val,out.2.2) =
        previewThen (sameLive produce) (finish pick collapse)
          (List.range weights.val.length) weights.val initial ⦄ := by
  refine emitted_preview_route controlView64 (sameLive produce) collapse word pick view
    ?_ atCollapse picked weights initial
  rintro ⟨r,i,sr,si,channel⟩ j
  rcases step : produce (r,i,sr,si,channel) j.val with ⟨tag,re,im⟩
  have produced := (atWeight r i sr si channel j).trans (congrArg Result.ok step)
  simpa [sameLive,step] using weight64 r i sr si re im channel j tag produced

-- This consumer keeps the original failure, not an arbitrary error. The
-- continuation (which would do the draw and selected operation) is unused.
theorem first_bad_preview {S : Type} (weigh : S → Nat → Outcome × S)
    (finishSelected : List F64 → S → core.result.Result Unit error.CoreError × S)
    (front pending : List Nat) (weights prior : List F64) (initial ready after : S)
    (j : Nat) (why : error.CoreError)
    (priorOk : previewThen weigh (fun _ st => (.Ok (),st)) front weights initial =
      (.Ok (),prior,ready))
    (bad : weigh ready j = (.Err why,after)) :
    previewThen weigh finishSelected (front ++ j::pending) weights initial =
      (.Err why,prior,after) := by
  induction front generalizing weights initial with
  | nil =>
    cases priorOk
    simp [previewThen,bad]
  | cons i tail ih =>
    rcases leaf : weigh initial i with ⟨out,reached⟩
    cases out with
    | Err error => simp [previewThen,leaf] at priorOk
    | Ok value =>
      simp only [previewThen,leaf] at priorOk
      simpa [previewThen,leaf] using ih (weights.set i value) reached priorOk

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound,
    ``apply_kraus_f32, ``apply_kraus_f64, ``normalize_f32, ``normalize_f64,
    ``F32.Insts.CoreCloneClone.clone, ``F64.Insts.CoreCloneClone.clone]
  for checked in #[``source_preview32, ``source_preview64, ``first_bad_preview] do
    let extra := (← Lean.collectAxioms checked).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected axiom in CPU Kraus preview endpoint {checked}: {extra.toList}"

end CpuKrausPreviewRoute
