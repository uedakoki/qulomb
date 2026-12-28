import NativeSelectedRegistration

open Aeneas Aeneas.Std SelectedNative
namespace CollapseRoute

abbrev Channel := simulator.density.KrausChannel
abbrev Outcome := core.result.Result F64 error.CoreError
abbrev Frame (W : Type) := Slice W × Slice W × Slice W × Slice W × Channel
abbrev Back (W : Type) := Frame W → Frame W
abbrev Returned (W : Type) := Outcome × Frame W × Back W × Back W × Back W × Back W

-- The same four positions used by the active call site for its backward
-- reborrows, kept separately from the directly returned closure environment.
def observe {W : Type} (run : Result (Returned W)) : Result (Outcome × Frame W × Frame W) :=
  Aeneas.Std.bind run fun (result,next,putR,putI,putScratchR,putScratchI) =>
    let channel := next.2.2.2.2
    let re := (putR next).1
    let im := (putI next).2.1
    let scratchR := (putScratchR next).2.2.1
    let scratchI := (putScratchI next).2.2.2.1
    .ok (result,next,(re,im,scratchR,scratchI,channel))

local notation "f32Callback" =>
  simulator.trajectory.apply_channel.closure_2.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut
local notation "f64Callback" =>
  simulator.trajectory.apply_channel.closure_3.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut

theorem collapse32_commits
    (re im beforeRe beforeIm freshRe freshIm : Slice F32) (channel : Channel)
    (slot : Usize) (p : F64) (outRe outIm : Slice F32)
    (producer : simulator.trajectory.apply_kraus_f32 re im beforeRe beforeIm channel slot =
      .ok (.Ok p,freshRe,freshIm))
    (norm : simulator.trajectory.normalize_f32 freshRe freshIm p =
      .ok (.Ok (),outRe,outIm))
    (reLength : re.len = outRe.len) (imLength : im.len = outIm.len) :
    observe (f32Callback (re,im,beforeRe,beforeIm,channel) (.Collapse slot)) =
      .ok (.Ok p,(outRe,outIm,outRe,outIm,channel),(outRe,outIm,outRe,outIm,channel)) := by
  simp [observe,simulator.trajectory.apply_channel.closure_2.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    producer,norm,core.result.Result.Insts.CoreOpsTry.branch,
    core.slice.Slice.copy_from_slice,reLength,imLength]
  simp [simulator.trajectory.apply_channel.closure_2, Aeneas.Std.bind_ok]

theorem collapse32_producer_error
    (re im beforeRe beforeIm freshRe freshIm : Slice F32) (channel : Channel)
    (slot : Usize) (e : error.CoreError)
    (producer : simulator.trajectory.apply_kraus_f32 re im beforeRe beforeIm channel slot =
      .ok (.Err e,freshRe,freshIm)) :
    observe (f32Callback (re,im,beforeRe,beforeIm,channel) (.Collapse slot)) =
      .ok (.Err e,(re,im,freshRe,freshIm,channel),(re,im,freshRe,freshIm,channel)) := by
  simp [observe,simulator.trajectory.apply_channel.closure_2.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    producer,core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  simp [simulator.trajectory.apply_channel.closure_2, Aeneas.Std.bind_ok]

theorem collapse32_norm_error
    (re im beforeRe beforeIm freshRe freshIm : Slice F32) (channel : Channel)
    (slot : Usize) (p : F64) (afterRe afterIm : Slice F32) (e : error.CoreError)
    (producer : simulator.trajectory.apply_kraus_f32 re im beforeRe beforeIm channel slot =
      .ok (.Ok p,freshRe,freshIm))
    (norm : simulator.trajectory.normalize_f32 freshRe freshIm p =
      .ok (.Err e,afterRe,afterIm)) :
    observe (f32Callback (re,im,beforeRe,beforeIm,channel) (.Collapse slot)) =
      .ok (.Err e,(re,im,afterRe,afterIm,channel),(re,im,afterRe,afterIm,channel)) := by
  simp [observe,simulator.trajectory.apply_channel.closure_2.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    producer,norm,core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  simp [simulator.trajectory.apply_channel.closure_2, Aeneas.Std.bind_ok]


theorem collapse64_commits
    (re im beforeRe beforeIm freshRe freshIm : Slice F64) (channel : Channel)
    (slot : Usize) (p : F64) (outRe outIm : Slice F64)
    (producer : simulator.trajectory.apply_kraus_f64 re im beforeRe beforeIm channel slot =
      .ok (.Ok p,freshRe,freshIm))
    (norm : simulator.trajectory.normalize_f64 freshRe freshIm p =
      .ok (.Ok (),outRe,outIm))
    (reLength : re.len = outRe.len) (imLength : im.len = outIm.len) :
    observe (f64Callback (re,im,beforeRe,beforeIm,channel) (.Collapse slot)) =
      .ok (.Ok p,(outRe,outIm,outRe,outIm,channel),(outRe,outIm,outRe,outIm,channel)) := by
  simp [observe,simulator.trajectory.apply_channel.closure_3.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    producer,norm,core.result.Result.Insts.CoreOpsTry.branch,
    core.slice.Slice.copy_from_slice,reLength,imLength]
  simp [simulator.trajectory.apply_channel.closure_3, Aeneas.Std.bind_ok]

theorem collapse64_producer_error
    (re im beforeRe beforeIm freshRe freshIm : Slice F64) (channel : Channel)
    (slot : Usize) (e : error.CoreError)
    (producer : simulator.trajectory.apply_kraus_f64 re im beforeRe beforeIm channel slot =
      .ok (.Err e,freshRe,freshIm)) :
    observe (f64Callback (re,im,beforeRe,beforeIm,channel) (.Collapse slot)) =
      .ok (.Err e,(re,im,freshRe,freshIm,channel),(re,im,freshRe,freshIm,channel)) := by
  simp [observe,simulator.trajectory.apply_channel.closure_3.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    producer,core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  simp [simulator.trajectory.apply_channel.closure_3, Aeneas.Std.bind_ok]

theorem collapse64_norm_error
    (re im beforeRe beforeIm freshRe freshIm : Slice F64) (channel : Channel)
    (slot : Usize) (p : F64) (afterRe afterIm : Slice F64) (e : error.CoreError)
    (producer : simulator.trajectory.apply_kraus_f64 re im beforeRe beforeIm channel slot =
      .ok (.Ok p,freshRe,freshIm))
    (norm : simulator.trajectory.normalize_f64 freshRe freshIm p =
      .ok (.Err e,afterRe,afterIm)) :
    observe (f64Callback (re,im,beforeRe,beforeIm,channel) (.Collapse slot)) =
      .ok (.Err e,(re,im,afterRe,afterIm,channel),(re,im,afterRe,afterIm,channel)) := by
  simp [observe,simulator.trajectory.apply_channel.closure_3.Insts.CoreOpsFunctionFnMutTupleBranchVisitResultF64CoreError.call_mut,
    producer,norm,core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  simp [simulator.trajectory.apply_channel.closure_3, Aeneas.Std.bind_ok]


end CollapseRoute

open Aeneas Aeneas.Std SelectedNative
namespace SelectedOwners
open statevector

theorem lens32 (re im : alloc.vec.Vec F32) :
    StateVector.parts_mut ⟨.F32 re im⟩ =
      .ok (.F32 re.deref im.deref, fun
        | .F32 r i => ⟨.F32 ⟨r⟩ ⟨i⟩⟩
        | .F64 .. => ⟨.F32 re im⟩) := by
  simp [StateVector.parts_mut, alloc.vec.Vec.deref, alloc.vec.Vec.deref_mut,
    alloc.vec.Vec.val, Slice.val_from, Std.lift, bind_ok]
  funext result
  cases result <;> rfl

theorem lens64 (re im : alloc.vec.Vec F64) :
    StateVector.parts_mut ⟨.F64 re im⟩ =
      .ok (.F64 re.deref im.deref, fun
        | .F64 r i => ⟨.F64 ⟨r⟩ ⟨i⟩⟩
        | .F32 .. => ⟨.F64 re im⟩) := by
  simp [StateVector.parts_mut, alloc.vec.Vec.deref, alloc.vec.Vec.deref_mut,
    alloc.vec.Vec.val, Slice.val_from, Std.lift, bind_ok]
  funext result
  cases result <;> rfl

end SelectedOwners

open Aeneas Aeneas.Std SelectedNative CollapseRoute
open simulator.trajectory
namespace PickedTail

abbrev Selection := core.result.Result Usize error.CoreError

local notation "rawPicker" => NativeSelectedRegistration.picker
local notation "rawPickBody" =>
  apply_channel.closure_1.Insts.CoreOpsFunctionFnMutTupleShared6SliceF64ResultUsizeCoreError.call_mut

-- Existing emitted picker relates its reason/result and advanced word to the
-- leaf call. This does not supply a new semantics for that numeric leaf.
theorem picker_result_and_word (weights : Slice F64) (word : U64) :
    rawPicker word weights = select_branch weights word := by
  unfold NativeSelectedRegistration.picker
    apply_channel.closure_1.Insts.CoreOpsFunctionFnOnceTupleShared6SliceF64ResultUsizeCoreError.call_once
    apply_channel.closure_1.Insts.CoreOpsFunctionFnMutTupleShared6SliceF64ResultUsizeCoreError.call_mut
  rw [Std.bind_assoc]
  conv => rhs; rw [← Std.bind_pure (select_branch weights word)]
  congr 1
  funext out
  cases out
  simp

-- An explicitly lossy view for the existing generic proof, NOT the emitted
-- Rust registration. The real picker word is retained above, not in FnOnce.
noncomputable def pickView : core.ops.function.FnOnce U64 (Slice F64) Selection where
  call_once word ws := do
    let (chosen, _) ← rawPicker word ws
    .ok chosen

-- Explicitly use the four independently returned backward projections.
noncomputable def workerView {W : Type}
    (once : Frame W → BranchVisit → Result Outcome)
    (actual : Frame W → BranchVisit → Result (Returned W)) :
    core.ops.function.FnMut (Frame W) BranchVisit Outcome where
  FnOnceInst := ⟨once⟩
  call_mut frame visit := do
    let (out,_,captured) ← observe (actual frame visit)
    .ok (out,captured)

local notation "done" => ControlFlow.done

-- The emitted tail passes the picker-returned slot straight to the worker.
-- This also allows a checked observation of the numeric picker, without
-- inventing a semantics for the actual machine callback ABI.
theorem tail_uses_picker {W : Type}
    (pick : core.ops.function.FnOnce U64 (Slice F64) Selection)
    (worker : core.ops.function.FnMut (Frame W) BranchVisit Outcome)
    (word : U64) (weights : Slice F64) (initial : Frame W) :
    select_and_collapse_loop.body pick worker word weights initial (Slice.len weights) =
      (do
        let selected ← pick.call_once word weights
        match selected with
        | .Err e => .ok (done (.Err e,weights,initial))
        | .Ok slot =>
          let (op,newFrame) ← worker.call_mut initial (.Collapse slot)
          match op with
          | .Err e => .ok (done (.Err e,weights,newFrame))
          | .Ok _ => .ok (done (.Ok (),weights,newFrame))) := by
  simp only [select_and_collapse_loop.body, lt_irrefl, ↓reduceIte]
  apply congrArg (Std.bind (pick.call_once word weights))
  funext selection
  cases selection with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
  | Ok slot =>
    simp [core.result.Result.Insts.CoreOpsTry.branch]
    apply congrArg (Std.bind (worker.call_mut initial (.Collapse slot)))
    funext event
    rcases event with ⟨op,_⟩
    cases op <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]

theorem selected_result_is_used {W : Type}
    (once : Frame W → BranchVisit → Result Outcome)
    (actual : Frame W → BranchVisit → Result (Returned W))
    (word : U64) (weights : Slice F64) (initial : Frame W) :
    select_and_collapse_loop.body pickView (workerView once actual)
      word weights initial (Slice.len weights) =
      (do
        let (selected, _) ← rawPicker word weights
        match selected with
        | .Err e => .ok (done (.Err e,weights,initial))
        | .Ok slot =>
          let (op,_,newFrame) ← observe (actual initial (.Collapse slot))
          match op with
          | .Err e => .ok (done (.Err e,weights,newFrame))
          | .Ok _ => .ok (done (.Ok (),weights,newFrame))) := by
  rw [tail_uses_picker]
  simp only [pickView, workerView, Std.bind_assoc]
  apply congrArg (Std.bind (rawPicker word weights))
  funext pair
  rcases pair with ⟨selection,rng⟩
  cases selection with
  | Err e => simp
  | Ok slot =>
    simp
    apply congrArg (Std.bind (observe (actual initial (.Collapse slot))))
    funext r
    rcases r with ⟨op,ignored,newFrame⟩
    simp

local notation "single32" => NativeSelectedRegistration.once32
local notation "worker32" => NativeSelectedRegistration.worker32

noncomputable def controlView32 : core.ops.function.FnMut (Frame F32) BranchVisit Outcome :=
  workerView (fun frame visit => do
    let (out,_,_,_,_) ← single32 frame visit
    .ok out) worker32

theorem commit_picked32
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si freshRe freshIm outRe outIm : Slice F32) (channel : Channel) (p : F64)
    (chosen : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f32 re im sr si channel slot = .ok (.Ok p,freshRe,freshIm))
    (norm : normalize_f32 freshRe freshIm p = .ok (.Ok (),outRe,outIm))
    (reLen : re.len = outRe.len) (imLen : im.len = outIm.len) :
    rawPicker word weights = .ok (.Ok slot,nextWord) ∧
    select_and_collapse_loop.body pickView controlView32
      word weights (re,im,sr,si,channel) (Slice.len weights) =
      .ok (done (.Ok (),weights,(outRe,outIm,outRe,outIm,channel))) := by
  refine ⟨(picker_result_and_word weights word).trans chosen,?_⟩
  unfold controlView32
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp [collapse32_commits _ _ _ _ _ _ _ _ _ _ _ make norm reLen imLen]

theorem picked_producer_error32
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si afterRe afterIm : Slice F32) (channel : Channel) (e : error.CoreError)
    (chosen : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f32 re im sr si channel slot = .ok (.Err e,afterRe,afterIm)) :
    select_and_collapse_loop.body pickView controlView32
      word weights (re,im,sr,si,channel) (Slice.len weights) =
      .ok (done (.Err e,weights,(re,im,afterRe,afterIm,channel))) := by
  unfold controlView32
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp [collapse32_producer_error _ _ _ _ _ _ _ _ _ make]

theorem picked_normalize_error32
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si freshRe freshIm afterRe afterIm : Slice F32) (channel : Channel) (p : F64) (e : error.CoreError)
    (chosen : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f32 re im sr si channel slot = .ok (.Ok p,freshRe,freshIm))
    (norm : normalize_f32 freshRe freshIm p = .ok (.Err e,afterRe,afterIm)) :
    select_and_collapse_loop.body pickView controlView32
      word weights (re,im,sr,si,channel) (Slice.len weights) =
      .ok (done (.Err e,weights,(re,im,afterRe,afterIm,channel))) := by
  unfold controlView32
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp [collapse32_norm_error _ _ _ _ _ _ _ _ _ _ _ _ make norm]


local notation "single64" => NativeSelectedRegistration.once64
local notation "worker64" => NativeSelectedRegistration.worker64

noncomputable def controlView64 : core.ops.function.FnMut (Frame F64) BranchVisit Outcome :=
  workerView (fun frame visit => do
    let (out,_,_,_,_) ← single64 frame visit
    .ok out) worker64

theorem commit_picked64
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si freshRe freshIm outRe outIm : Slice F64) (channel : Channel) (p : F64)
    (chosen : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f64 re im sr si channel slot = .ok (.Ok p,freshRe,freshIm))
    (norm : normalize_f64 freshRe freshIm p = .ok (.Ok (),outRe,outIm))
    (reLen : re.len = outRe.len) (imLen : im.len = outIm.len) :
    rawPicker word weights = .ok (.Ok slot,nextWord) ∧
    select_and_collapse_loop.body pickView controlView64
      word weights (re,im,sr,si,channel) (Slice.len weights) =
      .ok (done (.Ok (),weights,(outRe,outIm,outRe,outIm,channel))) := by
  refine ⟨(picker_result_and_word weights word).trans chosen,?_⟩
  unfold controlView64
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp [collapse64_commits _ _ _ _ _ _ _ _ _ _ _ make norm reLen imLen]

theorem picked_producer_error64
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si afterRe afterIm : Slice F64) (channel : Channel) (e : error.CoreError)
    (chosen : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f64 re im sr si channel slot = .ok (.Err e,afterRe,afterIm)) :
    select_and_collapse_loop.body pickView controlView64
      word weights (re,im,sr,si,channel) (Slice.len weights) =
      .ok (done (.Err e,weights,(re,im,afterRe,afterIm,channel))) := by
  unfold controlView64
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp [collapse64_producer_error _ _ _ _ _ _ _ _ _ make]

theorem picked_normalize_error64
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si freshRe freshIm afterRe afterIm : Slice F64) (channel : Channel) (p : F64) (e : error.CoreError)
    (chosen : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f64 re im sr si channel slot = .ok (.Ok p,freshRe,freshIm))
    (norm : normalize_f64 freshRe freshIm p = .ok (.Err e,afterRe,afterIm)) :
    select_and_collapse_loop.body pickView controlView64
      word weights (re,im,sr,si,channel) (Slice.len weights) =
      .ok (done (.Err e,weights,(re,im,afterRe,afterIm,channel))) := by
  unfold controlView64
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp [collapse64_norm_error _ _ _ _ _ _ _ _ _ _ _ _ make norm]

theorem picker_error_stops_before_commit {W : Type}
    (once : Frame W → BranchVisit → Result Outcome)
    (actual : Frame W → BranchVisit → Result (Returned W))
    (weights : Slice F64) (word nextWord : U64) (initial : Frame W) (e : error.CoreError)
    (chosen : select_branch weights word = .ok (.Err e,nextWord)) :
    rawPicker word weights = .ok (.Err e,nextWord) ∧
    select_and_collapse_loop.body pickView (workerView once actual)
      word weights initial (Slice.len weights) =
      .ok (done (.Err e,weights,initial)) := by
  refine ⟨(picker_result_and_word weights word).trans chosen,?_⟩
  erw [selected_result_is_used, picker_result_and_word, chosen]
  simp

#print axioms picker_result_and_word
#print axioms selected_result_is_used
#print axioms commit_picked32
#print axioms commit_picked64
#print axioms picked_producer_error32
#print axioms picked_normalize_error32
#print axioms picked_producer_error64
#print axioms picked_normalize_error64
#print axioms picker_error_stops_before_commit
end PickedTail

open Aeneas Aeneas.Std SelectedNative CollapseRoute SelectedOwners
open simulator.trajectory

namespace CpuSelectedEndpoint

-- The typed final-body observation supplies the views to the original two
-- owner lenses. This is a composed endpoint, not emitted apply_channel.

noncomputable def reconstructWith32 (weights : Slice F64) (word : U64)
    (re im sr si : alloc.vec.Vec F32) (channel : Channel)
    (view : core.ops.function.FnOnce U64 (Slice F64) PickedTail.Selection) :
    Result (core.result.Result Unit error.CoreError × Slice F64 ×
      statevector.StateVector × statevector.StateVector) := do
  let (live, putLive) ← statevector.StateVector.parts_mut ⟨.F32 re im⟩
  let (scratch, putScratch) ← statevector.StateVector.parts_mut ⟨.F32 sr si⟩
  match live,scratch with
  | .F32 r i, .F32 s t =>
    let checked ← select_and_collapse_loop.body view PickedTail.controlView32
      word weights (r,i,s,t,channel) (Slice.len weights)
    match checked with
    | .done (result,ws,(oldRe,oldIm,newRe,newIm,_)) =>
      .ok (result,ws,putLive (.F32 oldRe oldIm),putScratch (.F32 newRe newIm))
    | .cont _ => .fail .panic
  | _,_ => .fail .panic

noncomputable abbrev reconstruct32 (weights : Slice F64) (word : U64)
    (re im sr si : alloc.vec.Vec F32) (channel : Channel) :=
  reconstructWith32 weights word re im sr si channel PickedTail.pickView

theorem reconstructs_returned32 (weights ws : Slice F64) (word : U64)
    (re im sr si : alloc.vec.Vec F32) (channel : Channel)
    (result : core.result.Result Unit error.CoreError) (a b c d : Slice F32)
    (pickedTail : select_and_collapse_loop.body PickedTail.pickView PickedTail.controlView32
      word weights (re.deref,im.deref,sr.deref,si.deref,channel) (Slice.len weights) =
      .ok (.done (result,ws,(a,b,c,d,channel)))) :
    reconstruct32 weights word re im sr si channel =
      .ok (result,ws,⟨.F32 ⟨a⟩ ⟨b⟩⟩,⟨.F32 ⟨c⟩ ⟨d⟩⟩) := by
  simp [reconstruct32,reconstructWith32,lens32,pickedTail]

theorem picked_commit_rebuilds32 (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si : alloc.vec.Vec F32) (channel : Channel) (p : F64)
    (freshRe freshIm outRe outIm : Slice F32)
    (choose : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f32 re.deref im.deref sr.deref si.deref channel slot =
      .ok (.Ok p,freshRe,freshIm))
    (norm : normalize_f32 freshRe freshIm p = .ok (.Ok (),outRe,outIm))
    (lenR : re.deref.len = outRe.len) (lenI : im.deref.len = outIm.len) :
    reconstruct32 weights word re im sr si channel =
      .ok (.Ok (),weights,⟨.F32 ⟨outRe⟩ ⟨outIm⟩⟩,⟨.F32 ⟨outRe⟩ ⟨outIm⟩⟩) := by
  apply reconstructs_returned32
  exact (PickedTail.commit_picked32 weights word nextWord slot re.deref im.deref sr.deref si.deref
    freshRe freshIm outRe outIm channel p choose make norm lenR lenI).2

theorem picked_error_rebuilds32
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si : alloc.vec.Vec F32) (channel : Channel) (failure : error.CoreError)
    (afterRe afterIm : Slice F32)
    (choose : select_branch weights word = .ok (.Ok slot,nextWord))
    (fault :
      apply_kraus_f32 re.deref im.deref sr.deref si.deref channel slot =
        .ok (.Err failure,afterRe,afterIm) ∨
      ∃ (p : F64) (freshRe freshIm : Slice F32),
        apply_kraus_f32 re.deref im.deref sr.deref si.deref channel slot =
          .ok (.Ok p,freshRe,freshIm) ∧
        normalize_f32 freshRe freshIm p = .ok (.Err failure,afterRe,afterIm)) :
    reconstruct32 weights word re im sr si channel =
      .ok (.Err failure,weights,⟨.F32 re im⟩,⟨.F32 ⟨afterRe⟩ ⟨afterIm⟩⟩) := by
  apply Eq.trans (reconstructs_returned32 weights weights word re im sr si channel (.Err failure)
    re.deref im.deref afterRe afterIm ?_)
  · cases re
    cases im
    simp [alloc.vec.Vec.deref,alloc.vec.Vec.val,Slice.val_from]
  · rcases fault with make | ⟨p,freshRe,freshIm,make,norm⟩
    · exact PickedTail.picked_producer_error32 weights word nextWord slot re.deref im.deref sr.deref si.deref
        afterRe afterIm channel failure choose make
    · exact PickedTail.picked_normalize_error32 weights word nextWord slot re.deref im.deref sr.deref si.deref
        freshRe freshIm afterRe afterIm channel p failure choose make norm

#print axioms picked_commit_rebuilds32
#print axioms picked_error_rebuilds32

noncomputable def reconstructWith64 (weights : Slice F64) (word : U64)
    (re im sr si : alloc.vec.Vec F64) (channel : Channel)
    (view : core.ops.function.FnOnce U64 (Slice F64) PickedTail.Selection) :
    Result (core.result.Result Unit error.CoreError × Slice F64 ×
      statevector.StateVector × statevector.StateVector) := do
  let (live, putLive) ← statevector.StateVector.parts_mut ⟨.F64 re im⟩
  let (scratch, putScratch) ← statevector.StateVector.parts_mut ⟨.F64 sr si⟩
  match live,scratch with
  | .F64 r i, .F64 s t =>
    let checked ← select_and_collapse_loop.body view PickedTail.controlView64
      word weights (r,i,s,t,channel) (Slice.len weights)
    match checked with
    | .done (result,ws,(oldRe,oldIm,newRe,newIm,_)) =>
      .ok (result,ws,putLive (.F64 oldRe oldIm),putScratch (.F64 newRe newIm))
    | .cont _ => .fail .panic
  | _,_ => .fail .panic

noncomputable abbrev reconstruct64 (weights : Slice F64) (word : U64)
    (re im sr si : alloc.vec.Vec F64) (channel : Channel) :=
  reconstructWith64 weights word re im sr si channel PickedTail.pickView

theorem reconstructs_returned64 (weights ws : Slice F64) (word : U64)
    (re im sr si : alloc.vec.Vec F64) (channel : Channel)
    (result : core.result.Result Unit error.CoreError) (a b c d : Slice F64)
    (pickedTail : select_and_collapse_loop.body PickedTail.pickView PickedTail.controlView64
      word weights (re.deref,im.deref,sr.deref,si.deref,channel) (Slice.len weights) =
      .ok (.done (result,ws,(a,b,c,d,channel)))) :
    reconstruct64 weights word re im sr si channel =
      .ok (result,ws,⟨.F64 ⟨a⟩ ⟨b⟩⟩,⟨.F64 ⟨c⟩ ⟨d⟩⟩) := by
  simp [reconstruct64,reconstructWith64,lens64,pickedTail]

theorem picked_commit_rebuilds64 (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si : alloc.vec.Vec F64) (channel : Channel) (p : F64)
    (freshRe freshIm outRe outIm : Slice F64)
    (choose : select_branch weights word = .ok (.Ok slot,nextWord))
    (make : apply_kraus_f64 re.deref im.deref sr.deref si.deref channel slot =
      .ok (.Ok p,freshRe,freshIm))
    (norm : normalize_f64 freshRe freshIm p = .ok (.Ok (),outRe,outIm))
    (lenR : re.deref.len = outRe.len) (lenI : im.deref.len = outIm.len) :
    reconstruct64 weights word re im sr si channel =
      .ok (.Ok (),weights,⟨.F64 ⟨outRe⟩ ⟨outIm⟩⟩,⟨.F64 ⟨outRe⟩ ⟨outIm⟩⟩) := by
  apply reconstructs_returned64
  exact (PickedTail.commit_picked64 weights word nextWord slot re.deref im.deref sr.deref si.deref
    freshRe freshIm outRe outIm channel p choose make norm lenR lenI).2

theorem picked_error_rebuilds64
    (weights : Slice F64) (word nextWord : U64) (slot : Usize)
    (re im sr si : alloc.vec.Vec F64) (channel : Channel) (failure : error.CoreError)
    (afterRe afterIm : Slice F64)
    (choose : select_branch weights word = .ok (.Ok slot,nextWord))
    (fault :
      apply_kraus_f64 re.deref im.deref sr.deref si.deref channel slot =
        .ok (.Err failure,afterRe,afterIm) ∨
      ∃ (p : F64) (freshRe freshIm : Slice F64),
        apply_kraus_f64 re.deref im.deref sr.deref si.deref channel slot =
          .ok (.Ok p,freshRe,freshIm) ∧
        normalize_f64 freshRe freshIm p = .ok (.Err failure,afterRe,afterIm)) :
    reconstruct64 weights word re im sr si channel =
      .ok (.Err failure,weights,⟨.F64 re im⟩,⟨.F64 ⟨afterRe⟩ ⟨afterIm⟩⟩) := by
  apply Eq.trans (reconstructs_returned64 weights weights word re im sr si channel (.Err failure)
    re.deref im.deref afterRe afterIm ?_)
  · cases re
    cases im
    simp [alloc.vec.Vec.deref,alloc.vec.Vec.val,Slice.val_from]
  · rcases fault with make | ⟨p,freshRe,freshIm,make,norm⟩
    · exact PickedTail.picked_producer_error64 weights word nextWord slot re.deref im.deref sr.deref si.deref
        afterRe afterIm channel failure choose make
    · exact PickedTail.picked_normalize_error64 weights word nextWord slot re.deref im.deref sr.deref si.deref
        freshRe freshIm afterRe afterIm channel p failure choose make norm

#print axioms picked_commit_rebuilds64
#print axioms picked_error_rebuilds64

end CpuSelectedEndpoint
