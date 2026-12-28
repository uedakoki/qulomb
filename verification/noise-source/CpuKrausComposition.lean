import TrajectoryProof
import CpuTrajectorySeeded
import CpuKrausPreview

/-! The checked generic CPU channel loop and its conditional Kraus event result.
    Specialized closure, binary floating operations and ABI are not established here. -/

open Aeneas Aeneas.Std Block.simulator.trajectory

namespace OwnedKrausCallback

-- Distinct roles of the two admitted owned views (each view has its real
-- and imaginary planes). Rust's physical allocations are a source seam,
-- not something proved by these two value fields.
structure Frame (S : Type) where
  live : S
  scratch : S

abbrev Apply (S W E : Type) := S → S → Nat → (core.result.Result W E × S)
abbrev Normalize (S W E : Type) := S → W → (core.result.Result Unit E × S)

def visit {S W E : Type} (apply : Apply S W E) (normalize : Normalize S W E)
    (commit : Bool) (before : Frame S) (i : Nat) : core.result.Result W E × Frame S :=
  let (out,scratch) := apply before.live before.scratch i
  match out with
  | .Err e => (.Err e,⟨before.live,scratch⟩)
  | .Ok p =>
    if commit then
      let (normalized,planes) := normalize scratch p
      match normalized with
      | .Err e => (.Err e,⟨before.live,planes⟩)
      | .Ok () => (.Ok p,⟨planes,planes⟩)
    else (.Ok p,⟨before.live,scratch⟩)

theorem preview_preserves_live {S W E : Type} (apply : Apply S W E) (normalize : Normalize S W E)
    (before : Frame S) (i : Nat) : (visit apply normalize false before i).2.live = before.live := by
  rcases h : apply before.live before.scratch i with ⟨result,scratch⟩
  cases result <;> simp [visit,h]

theorem selected_returns_both {S W E : Type} (apply : Apply S W E) (normalize : Normalize S W E)
    (before : Frame S) (i : Nat) (p : W) (fresh planes : S)
    (applied : apply before.live before.scratch i = (.Ok p,fresh))
    (normalized : normalize fresh p = (.Ok (),planes)) :
    visit apply normalize true before i = (.Ok p,⟨planes,planes⟩) := by
  simp [visit,applied,normalized]

-- This is the real generic compiler-emitted loop; the two laws equating
-- the real specialized captured closure to visit are explicit seams.
theorem source_protocol {S W E P : Type}
    (select : core.ops.function.FnOnce P (Slice W) (core.result.Result Usize E))
    (perform : core.ops.function.FnMut (Frame S) BranchVisit (core.result.Result W E))
    (pick : List W → core.result.Result Usize E) (branch : P)
    (apply : Apply S W E) (normalize : Normalize S W E)
    (chosen : ∀ ws, select.call_once branch ws = .ok (pick ws.val))
    (weigh : ∀ s (i : Usize), perform.call_mut s (.Weight i) =
      .ok (visit apply normalize false s i.val))
    (commit : ∀ s (i : Usize), perform.call_mut s (.Collapse i) =
      .ok (visit apply normalize true s i.val))
    (weights : Slice W) (before : Frame S) :
    select_and_collapse select perform weights branch before ⦃ out =>
      (out.1,out.2.1.val,out.2.2) =
        NoiseTrajectory.protocol pick (visit apply normalize false) (visit apply normalize true)
          weights.val before (List.range' 0 weights.val.length) ⦄ := by
  exact NoiseTrajectory.actual_protocol select perform pick _ _ branch chosen weigh commit weights before

end OwnedKrausCallback

open Aeneas Aeneas.Std Block.simulator.trajectory
open TrajectorySpec CpuKrausSelect TrajectoryBranchLive

namespace CpuKrausComposition

-- Exactly the already verified loop prefix before FnOnce::call_once.
-- Keep partial scratch and weights on typed failure, not hypothetical rollback.
def previewPrefix {S W E : Type}
    (weigh : S → Nat → core.result.Result W E × S) (weights : List W) (s : S) :
    List Nat → core.result.Result Unit E × List W × S
  | [] => (.Ok (),weights,s)
  | i::rest =>
    match weigh s i with
    | (.Err e,changed) => (.Err e,weights,changed)
    | (.Ok w,changed) => previewPrefix weigh (weights.set i w) changed rest

theorem prefix_actual {S W E : Type}
    (pick : List W → core.result.Result Usize E)
    (weigh commit : S → Nat → core.result.Result W E × S) (ws : List W) (s : S) (ids : List Nat) :
    NoiseTrajectory.protocol pick weigh commit ws s ids =
      match previewPrefix weigh ws s ids with
      | (.Err e,weights,after) => (.Err e,weights,after)
      | (.Ok (),weights,after) => NoiseTrajectory.finish pick commit weights after := by
  induction ids generalizing ws s with
  | nil => rfl
  | cons i rest ih =>
    simp only [previewPrefix,NoiseTrajectory.protocol]
    rcases r : weigh s i with ⟨result,after⟩
    cases result with
    | Err e => rfl
    | Ok w => exact ih _ _

theorem first_preview_error {S W E : Type}
    (weigh : S → Nat → core.result.Result W E × S)
    (ws : List W) (s : S) (front pending : List Nat) (i : Nat)
    (e : E) (prior : List W) (ready after : S)
    (prev : previewPrefix weigh ws s front = (.Ok (),prior,ready))
    (bad : weigh ready i = (.Err e,after)) :
    previewPrefix weigh ws s (front ++ i::pending) = (.Err e,prior,after) := by
  induction front generalizing ws s with
  | nil => cases prev; simp [previewPrefix,bad]
  | cons j rest ih =>
    rcases h : weigh s j with ⟨result,state⟩
    cases result with
    | Err e => simp [previewPrefix,h] at prev
    | Ok w =>
      have prefix' : previewPrefix weigh (ws.set j w) state rest = (.Ok (),prior,ready) := by
        simpa [previewPrefix,h] using prev
      simpa [previewPrefix,h] using ih _ _ prefix'

-- The admitted scratch length supplies the exact iteration domain.
-- This proves equality of the whole buffer handed to the selector;
-- it doesn't assume separately supplied "actual weights" agree.
theorem prefix_populates {S W E : Type} {m : Nat}
    (weigh : S → Nat → core.result.Result W E × S) (expected : Fin m → W)
    (live : S → A) (original : A) (ws : List W) (s : S)
    (start count : Nat) (size : ws.length = m) (ends : start+count = m)
    (kept : live s = original)
    (prior : ∀ j (h : j < ws.length), j < start →
      ws[j] = expected ⟨j,size ▸ h⟩)
    (step : ∀ before, live before = original → ∀ i : Fin m,
      (weigh before i.val).1 = .Ok (expected i) ∧ (live (weigh before i.val).2 = original)) :
    ∃ after, previewPrefix weigh ws s (List.range' start count) = (.Ok (),List.ofFn expected,after) ∧
      live after = original := by
  induction count generalizing ws s start with
  | zero =>
    have arity : ws.length = (List.ofFn expected).length := by simp [size]
    have all : ws = List.ofFn expected := by
      apply List.ext_getElem arity
      intro i hi hj
      rw [List.getElem_ofFn]
      exact prior i hi (by omega)
    exact ⟨s,by simp [previewPrefix,all],kept⟩
  | succ count ih =>
    have idx : start < m := by omega
    let j : Fin m := ⟨start,idx⟩
    obtain ⟨ok,unchanged⟩ := step s kept j
    rcases ran : weigh s start with ⟨out,middle⟩
    rw [show j.val = start by rfl,ran] at ok unchanged
    change out = .Ok (expected j) at ok
    change live middle = original at unchanged
    subst out
    have size' : (ws.set start (expected j)).length = m := by simpa using size
    have prior' : ∀ i (h : i < (ws.set start (expected j)).length), i < start+1 →
        (ws.set start (expected j))[i] = expected ⟨i,size' ▸ h⟩ := by
      intro i hi hi'
      by_cases same : i = start
      · subst i
        simp [j]
      · have other : i < start := by omega
        simp only [List.getElem_set,ite_eq_right (Ne.symm same)]
        exact prior i (by simpa using hi) other
    obtain ⟨after,complete,same⟩ := ih (ws.set start (expected j)) middle (start+1) size'
      (by omega) unchanged prior'
    exact ⟨after,by simpa [List.range'_succ,previewPrefix,ran] using complete,same⟩

section
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def coreResult {V E : Type} (result : Except E V) : core.result.Result V E :=
  match result with
  | .ok v => .Ok v
  | .error e => .Err e

-- The normalized source loop has no other callback between its two stores.
def ownApply {S W E : Type} (reapply : S → S → Nat → Except E (S × W)) :
    OwnedKrausCallback.Apply S W E :=
  fun live scratch i =>
    match reapply live scratch i with
    | .ok (next,w) => (.Ok w,next)
    | .error e => (.Err e,scratch)

def ownNormalize {S W E : Type} (normalize : S → W → Except E S) :
    OwnedKrausCallback.Normalize S W E :=
  fun scratch p =>
    match normalize scratch p with
    | .ok planes => (.Ok (),planes)
    | .error e => (.Err e,scratch)

-- Preview error scratch is left abstract in the real callback proof above;
-- ownApply's failure image is used ONLY for successfully certified previews.
theorem modeled_finish {S W E : Type} (reapply : S → S → Nat → Except E (S × W))
    (normalize : S → W → Except E S) (ready : OwnedKrausCallback.Frame S)
    (pick : Except E Usize) (weights : List W) (out : S)
    (success : NativeCpuTrajectory.collapse (reapply ready.live ready.scratch) normalize (pick.map UScalar.val) =
      .ok out) :
    NoiseTrajectory.finish (fun _ => coreResult pick)
      (OwnedKrausCallback.visit (ownApply reapply) (ownNormalize normalize) true)
      weights ready = (.Ok (),weights,⟨out,out⟩) := by
  cases pick with
  | error e =>
    simp [NativeCpuTrajectory.collapse,Except.map,Bind.bind,Except.bind] at success
  | ok j =>
    cases run : reapply ready.live ready.scratch j.val with
    | error e => simp [NativeCpuTrajectory.collapse,run,Except.map,Bind.bind,Except.bind] at success
    | ok row =>
      rcases row with ⟨fresh,p⟩
      have normalized : normalize fresh p = .ok out := by
        simpa [NativeCpuTrajectory.collapse,run,Except.map,Bind.bind,Except.bind] using success
      have v := OwnedKrausCallback.selected_returns_both (ownApply reapply) (ownNormalize normalize)
        ready j.val p fresh out (by simp [ownApply,run]) (by simp [ownNormalize,normalized])
      simp [NoiseTrajectory.finish,coreResult,v]

-- Row-major coefficient and ordered column reads of the supplied live view.
-- Primitive conversions/arithmetic stay explicit; this is not a Rust IEEE proof.
def liveRow {V : Type} {n : Nat} (place : Nat → Nat → Nat) (dim : Nat)
    (zero : V) (encode : F → V) (add : V → V → V)
    (multiply : (V × V) → (V × V) → (V × V)) (coeff : CpuKrausOrderedCommit.Frame V)
    (live : State n F) (base row : Nat) : V × V :=
  (List.range dim).foldl (fun accum col =>
    let i := place base col
    let input := if h : i < n then (encode (live ⟨i,h⟩).1, encode (live ⟨i,h⟩).2) else (zero,zero)
    let product := multiply (coeff (row*dim+col)) input
    (add accum.1 product.1, add accum.2 product.2)) (zero,zero)

def reapplyAt {V E : Type} {n dim : Nat} {targets : List Nat} {place : Nat → Nat → Nat}
    (ks : List (Matrix n F)) (v : State n F)
    (preview : ∀ i : Fin ks.length, Preview V (act ks[i] v) dim targets place)
    (rowAt : State n F → Fin ks.length → Nat → Nat → V × V)
    (decode : V → F) (invalid : E) (late : CpuKrausOrderedCommit.Frame V) (live : State n F)
    (i : Nat) : Except E (State n F × F) :=
  if h : i < ks.length then
    reapplyPreview (preview ⟨i,h⟩) (rowAt live ⟨i,h⟩) late decode invalid
  else .error invalid

-- Each callback re-evaluates the same row on the still-unchanged live view.
-- Initial row certificates need not hold on unrelated states.
theorem projected_populates {V E : Type} {n dim : Nat} {targets : List Nat} {place : Nat → Nat → Nat}
    (ks : List (Matrix n F)) (initial : OwnedKrausCallback.Frame (State n F))
    (preview : ∀ i : Fin ks.length, Preview V (act ks[i] initial.live) dim targets place)
    (rowAt : State n F → Fin ks.length → Nat → Nat → V × V)
    (evalMatches : ∀ i, (preview i).eval = rowAt initial.live i)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n))
    (decode : V → F) (invalid : E) (rawScratch : State n F → CpuKrausOrderedCommit.Frame V)
    (normalize : State n F → F → Except E (State n F)) (weights : List F)
    (sized : weights.length = ks.length)
    (nonnegative : ∀ i, 0 ≤ (preview i).stored) :
    let visit := OwnedKrausCallback.visit
      (ownApply fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live)
      (ownNormalize normalize)
    ∃ ready, previewPrefix (visit false) weights initial (List.range' 0 weights.length) =
      (.Ok (),List.ofFn (fun i => (preview i).stored),ready) ∧ ready.live = initial.live := by
  let apply := ownApply fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live
  let norm := ownNormalize normalize
  have step (before : OwnedKrausCallback.Frame (State n F)) (kept : before.live = initial.live)
      (i : Fin ks.length) :
      (OwnedKrausCallback.visit apply norm false before i.val).1 = .Ok (preview i).stored ∧
        (OwnedKrausCallback.visit apply norm false before i.val).2.live = initial.live := by
    have actual := reapply_same_preview (preview i) (rawScratch before.scratch) decode invalid
      cover (nonnegative i)
    have ret : reapplyAt ks initial.live preview rowAt decode invalid (rawScratch before.scratch) before.live i.val =
      .ok ((preview i).decodeLanes decode,(preview i).stored) := by
        simp only [reapplyAt,dite_eq_left i.isLt,kept,← evalMatches i]
        exact actual
    exact ⟨by simp [OwnedKrausCallback.visit,apply,ownApply,ret],
      (OwnedKrausCallback.preview_preserves_live apply norm before i.val).trans kept⟩
  exact prefix_populates (OwnedKrausCallback.visit apply norm false) (fun i => (preview i).stored)
    OwnedKrausCallback.Frame.live initial.live weights initial 0 weights.length sized
    (by simp [sized]) rfl (by intros; omega) step

def normGuard {E : Type} {n : Nat} (finite : F → Bool) (invalid : E)
    (rootAt recipAt : F → F) (mulCast : F → F → F) (cells : State n F) (norm : F) : Except E (State n F) :=
  if !finite norm || !decide (0 < norm) then .error invalid
  else .ok (fun i => NativeCpuTrajectory.lanes mulCast (recipAt (rootAt norm)) (cells i))

def usizePick {E : Type} (invalid : E) (choice : Except E Nat) : Except E Usize :=
  choice.bind fun i => if h : i < 2^UScalarTy.Usize.numBits then .ok (Usize.ofNatCore i h)
    else .error invalid

theorem usizePick_sound {E : Type} (invalid : E) (choice : Except E Nat) {i : Nat}
    (found : choice = .ok i) (fits : i < 2^UScalarTy.Usize.numBits) :
    (usizePick invalid choice).map UScalar.val = choice := by
  subst choice
  simp only [usizePick,Except.bind,dite_eq_left fits,Except.map]
  rfl

def decodeTick (tick : CpuTrajectorySeeded.Tick) : F := (tick : F)/(2^53 : F)

-- The actual guards are evaluated before next_random. Exact source
-- decoding into F can be made only for reached finite machine arithmetic.
def checkReady {S E : Type} (finite : F → Bool) (total : List F → F) (invalid : E)
    (prep : core.result.Result Unit E × List F × S) : core.result.Result (List F) E × S :=
  match prep with
  | (.Err e,_,s) => (.Err e,s)
  | (.Ok (),weights,s) =>
    if rejectsBranch finite total weights then (.Err invalid,s) else (.Ok weights,s)

def afterDraw {S E : Type} (total : List F → F) (mul sub : F → F → F)
    (invalid : E) (fallback : List F → Except E Nat)
    (commit : S → Nat → core.result.Result F E × S)
    (atState : S) (weights : List F) (tick : CpuTrajectorySeeded.Tick) :
    core.result.Result Unit E × S :=
  let pick := firstOr .cuda sub (mul (decodeTick tick) (total weights)) fallback weights
  let result := NoiseTrajectory.finish (fun _ => coreResult (usizePick invalid pick)) commit weights atState
  (result.1,result.2.2)

def seededChannel {S E : Type} (finite : F → Bool) (total : List F → F) (mul sub : F → F → F)
    (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S)
    (weights : List F) (initial : S) (seed : CpuTrajectorySeeded.Word) :
    core.result.Result Unit E × (S × CpuTrajectorySeeded.Word) :=
  let prep := previewPrefix weigh weights initial (List.range' 0 weights.length)
  CpuTrajectorySeeded.onDraw (checkReady finite total invalid prep)
    (afterDraw total mul sub invalid fallback commit) seed

-- Same staged proof handles the failure before selector and collapse.
omit [IsStrictOrderedRing F] in
theorem seeded_first_preview_error {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S)
    (weights : List F) (initial : S) (seed : CpuTrajectorySeeded.Word)
    (front pending : List Nat) (i : Nat) (e : E) (prior : List F) (ready after : S)
    (split : List.range' 0 weights.length = front ++ i::pending)
    (prev : previewPrefix weigh weights initial front = (.Ok (),prior,ready))
    (bad : weigh ready i = (.Err e,after)) :
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (.Err e,(after,seed)) := by
  simp [seededChannel,split,first_preview_error weigh weights initial front pending i e prior ready after
    prev bad,checkReady,CpuTrajectorySeeded.onDraw]

omit [IsStrictOrderedRing F] in
theorem seeded_failed_guard {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S) (weights : List F) (initial ready : S)
    (seed : CpuTrajectorySeeded.Word) (a : List F)
    (prep : previewPrefix weigh weights initial (List.range' 0 weights.length) = (.Ok (),a,ready))
    (rejected : a.any (fun w => !finite w || !decide (0 ≤ w)) = true ∨
      (!finite (total a) || !decide (0 < total a)) = true) :
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (.Err invalid,(ready,seed)) := by
  rcases rejected with h | h
  · simp [seededChannel,prep,checkReady,rejectsBranch,h,CpuTrajectorySeeded.onDraw]
  · simp [seededChannel,prep,checkReady,rejectsBranch,h,CpuTrajectorySeeded.onDraw]

omit [IsStrictOrderedRing F] in
theorem seeded_after_prepared {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S) (weights : List F) (initial ready : S)
    (seed : CpuTrajectorySeeded.Word) (a : List F)
    (prep : previewPrefix weigh weights initial (List.range' 0 weights.length) = (.Ok (),a,ready))
    (previewAccepted : ∀ x ∈ a, finite x = true ∧ 0 ≤ x)
    (totalAccepted : finite (total a) = true ∧ 0 < total a) :
    let (out,after) := afterDraw total mul sub invalid fallback commit ready a (NativeCpuSeed.sourceTick seed)
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (out,(after,NativeCpuSeed.sourceAdvance seed)) := by
  simp [seededChannel,prep,checkReady,acceptsBranch finite total a previewAccepted totalAccepted,
    CpuTrajectorySeeded.onDraw]

omit [IsStrictOrderedRing F] in
theorem seeded_first_post_draw_error {S E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (weigh commit : S → Nat → core.result.Result F E × S) (weights : List F)
    (initial ready after : S) (seed : CpuTrajectorySeeded.Word) (a : List F) (e : E)
    (prep : previewPrefix weigh weights initial (List.range' 0 weights.length) = (.Ok (),a,ready))
    (previewAccepted : ∀ x ∈ a, finite x = true ∧ 0 ≤ x)
    (totalAccepted : finite (total a) = true ∧ 0 < total a)
    (failed :
      let threshold := mul (decodeTick (NativeCpuSeed.sourceTick seed)) (total a)
      let picked := coreResult (usizePick invalid (firstOr .cuda sub threshold fallback a))
      (picked = .Err e ∧ after = ready) ∨
        ∃ j, picked = .Ok j ∧ (commit ready j.val).1 = .Err e ∧ (commit ready j.val).2 = after) :
    seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
      (.Err e,(after,NativeCpuSeed.sourceAdvance seed)) := by
  have progressed := seeded_after_prepared finite total mul sub invalid fallback weigh commit
    weights initial ready seed a prep previewAccepted totalAccepted
  let tick := NativeCpuSeed.sourceTick seed
  let picked := coreResult (usizePick invalid (firstOr .cuda sub (mul (decodeTick tick) (total a)) fallback a))
  change (picked = .Err e ∧ after = ready) ∨
    (∃ j, picked = .Ok j ∧ (commit ready j.val).1 = .Err e ∧ (commit ready j.val).2 = after) at failed
  have exactFailure : afterDraw total mul sub invalid fallback commit ready a tick = (.Err e,after) := by
    change ((NoiseTrajectory.finish (fun _ => picked) commit a ready).1,
      (NoiseTrajectory.finish (fun _ => picked) commit a ready).2.2) = _
    rcases failed with ⟨hp,rfl⟩ | ⟨j,hp,result,state⟩
    · simp [NoiseTrajectory.finish,hp]
    · rcases h : commit ready j.val with ⟨ret,next⟩
      cases show ret = .Err e from (congrArg Prod.fst h).symm.trans result
      cases show next = after from (congrArg Prod.snd h).symm.trans state
      simp [NoiseTrajectory.finish,hp,h]
  rw [exactFailure] at progressed
  exact progressed

omit [IsStrictOrderedRing F] in
theorem guarded_choice_eq {E : Type} (finite : F → Bool) (total : List F → F)
    (mul sub : F → F → F) (invalid : E) (fallback : List F → Except E Nat)
    (a : List F) (draw : F)
    (previewAccepted : ∀ x ∈ a, finite x = true ∧ 0 ≤ x)
    (totalAccepted : finite (total a) = true ∧ 0 < total a) :
    branch finite total mul sub invalid fallback draw a =
      firstOr .cuda sub (mul draw (total a)) fallback a := by
  simp [branch,acceptsBranch finite total a previewAccepted totalAccepted]

-- Join the exact preview domain, the conditional independent Born branch
-- and stored lanes, and the input used by the typed owned loop. Neither
-- selection, normalization success nor the final live state is a premise.
theorem conditional_selected_event {V E : Type} {n dim : Nat}
    {targets : List Nat} {place : Nat → Nat → Nat}
    (ks : List (Matrix n F)) (initial : OwnedKrausCallback.Frame (State n F)) (j : Fin ks.length)
    (preview : ∀ i : Fin ks.length, Preview V (act ks[i] initial.live) dim targets place)
    (rowAt : State n F → Fin ks.length → Nat → Nat → V × V)
    (evalMatches : ∀ i, (preview i).eval = rowAt initial.live i)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n))
    (decode : V → F) (invalid : E) (rawScratch : State n F → CpuKrausOrderedCommit.Frame V)
    (weights : List F)
    (sized : weights.length = ks.length) (width : ks.length ≤ 2^UScalarTy.Usize.numBits)
    (seed : CpuTrajectorySeeded.Word) (rest : List F)
    (finite : F → Bool) (total : List F → F) (mul sub : F → F → F)
    (fallback : List F → Except E Nat)
    (comparison : let a := List.ofFn fun i => (preview i).stored
      let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
      CheckedComparison .cuda sub a (TrajectorySpec.weights ks initial.live) draw (mul draw (total a)) j.val)
    (previewAccepted : ∀ i, finite (preview i).stored = true ∧ 0 ≤ (preview i).stored)
    (totalAccepted : let a := List.ofFn fun i => (preview i).stored
      finite (total a) = true ∧ 0 < total a)
    (mulCast : F → F → F)
    (p q floor sqrtErr recipErr : F) (rootAt recipAt : F → F)
    (normIdeal : p^2 = mass (act ks[j] initial.live)) (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (posFloor : 0 < floor)
    (ample : floor^2+comparison.weightError ≤ mass (act ks[j] initial.live))
    (actualNorm : q^2 = (preview j).stored)
    (sqrtLocal : |rootAt (q^2)-q| ≤ sqrtErr) (sqrtRoom : sqrtErr ≤ floor/2)
    (recipLocal : |recipAt (rootAt (q^2))-1/rootAt (q^2)| ≤ recipErr)
    (actionErr mag mulErr : F)
    (action : ∀ i, TrajectoryNormalizationBound.close actionErr ((preview j).decodeLanes decode i)
      (act ks[j] initial.live i))
    (fits : ∀ i, |(act ks[j] initial.live i).1| ≤ mag ∧ |(act ks[j] initial.live i).2| ≤ mag)
    (roundedStore : ∀ i, let (re,im) := (preview j).decodeLanes decode i
      let s := recipAt (rootAt (q^2))
      |mulCast re s-re*s| ≤ mulErr ∧ |mulCast im s-im*s| ≤ mulErr) :
    let a := List.ofFn fun i => (preview i).stored
    let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
    let apply := ownApply fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live
    let norm := ownNormalize (normGuard finite invalid rootAt recipAt mulCast)
    let weigh := OwnedKrausCallback.visit apply norm false
    let commit := OwnedKrausCallback.visit apply norm true
    let pick := fun ws => coreResult (usizePick invalid (branch finite total mul sub invalid fallback draw ws))
    ∃ (ready : OwnedKrausCallback.Frame (State n F)) (out next : State n F),
      previewPrefix weigh weights initial (List.range' 0 weights.length) = (.Ok (),a,ready) ∧
      ready.live = initial.live ∧
      NoiseTrajectory.protocol pick weigh commit weights initial (List.range' 0 weights.length) =
        (.Ok (),a,⟨out,out⟩) ∧
      seededChannel finite total mul sub invalid fallback weigh commit weights initial seed =
        (.Ok (), (⟨out,out⟩, NativeCpuSeed.sourceAdvance seed)) ∧
      Step (.inr ks) (draw::rest,initial.live) (rest,next) ∧
      ∀ i, TrajectoryNormalizationBound.close
        (mulErr+((recipErr+2*sqrtErr/floor^2)+1/floor)*actionErr+
          mag*((recipErr+2*sqrtErr/floor^2)+comparison.weightError/(2*floor^3)))
        (out i) (next i) := by
  let a := List.ofFn fun i => (preview i).stored
  let draw : F := decodeTick (NativeCpuSeed.sourceTick seed)
  let reapply := fun live s => reapplyAt ks initial.live preview rowAt decode invalid (rawScratch s) live
  let norm := normGuard (n := n) finite invalid rootAt recipAt mulCast
  let weigh := OwnedKrausCallback.visit (ownApply reapply) (ownNormalize norm) false
  let commit := OwnedKrausCallback.visit (ownApply reapply) (ownNormalize norm) true
  let pick := fun ws => coreResult (usizePick invalid (branch finite total mul sub invalid fallback draw ws))
  obtain ⟨ready,prepared,live⟩ := projected_populates ks initial preview rowAt evalMatches cover decode invalid rawScratch
    norm weights sized (fun i => (previewAccepted i).2)
  let out : State n F := fun i =>
    NativeCpuTrajectory.lanes mulCast (recipAt (rootAt (q^2))) ((preview j).decodeLanes decode i)
  obtain ⟨native,next,step,bound⟩ := selected_event ks initial.live j preview cover (rawScratch ready.scratch)
    decode draw rest finite total mul sub invalid fallback comparison previewAccepted totalAccepted mulCast
    p q floor sqrtErr recipErr rootAt recipAt normIdeal pNonneg qNonneg posFloor ample actualNorm sqrtLocal
    sqrtRoom recipLocal actionErr mag mulErr action fits roundedStore
  have accepted : ∀ x ∈ a, finite x = true ∧ 0 ≤ x := by
    intro x hx
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
    exact previewAccepted i
  let choice := branch finite total mul sub invalid fallback draw a
  have selected := branch_hits finite total mul sub invalid fallback draw a
    (TrajectorySpec.weights ks initial.live) j.val comparison accepted totalAccepted
  have cast := usizePick_sound invalid choice selected (j.isLt.trans_le width)
  have numeric : NativeCpuTrajectory.collapse (reapply ready.live ready.scratch) norm choice = .ok out := by
    have same : reapply ready.live ready.scratch = fun i =>
        if h : i < ks.length then
          reapplyPreview (preview ⟨i,h⟩) (preview ⟨i,h⟩).eval (rawScratch ready.scratch) decode invalid
        else .error invalid := by
      funext i
      by_cases inside : i < ks.length
      · simp only [reapply, reapplyAt, dite_eq_left inside, live, ← evalMatches ⟨i,inside⟩]
      · simp only [reapply, reapplyAt, dite_eq_right inside]
    rw [same]
    exact native
  have finished := modeled_finish reapply norm ready (usizePick invalid choice) a out (by rw [cast]; exact numeric)
  have one := seeded_after_prepared finite total mul sub invalid fallback weigh commit weights initial ready
    seed a prepared accepted totalAccepted
  have drawPhase : afterDraw total mul sub invalid fallback commit ready a (NativeCpuSeed.sourceTick seed) =
      (.Ok (),⟨out,out⟩) := by
    unfold afterDraw
    rw [← guarded_choice_eq finite total mul sub invalid fallback a draw accepted totalAccepted]
    change ((NoiseTrajectory.finish (fun _ => coreResult (usizePick invalid choice)) commit a ready).1,
      (NoiseTrajectory.finish (fun _ => coreResult (usizePick invalid choice)) commit a ready).2.2) = _
    rw [finished]
  refine ⟨ready,out,next,prepared,live,?_,?_,step,bound⟩
  · change NoiseTrajectory.protocol pick weigh commit weights initial (List.range' 0 weights.length) = _
    rw [prefix_actual, (show previewPrefix weigh weights initial (List.range' 0 weights.length) =
      (.Ok (),a,ready) from prepared)]
    change NoiseTrajectory.finish (fun _ => coreResult (usizePick invalid choice)) commit a ready = _
    exact finished
  · change seededChannel finite total mul sub invalid fallback weigh commit weights initial seed = _
    rw [drawPhase] at one
    exact one



end

#print axioms prefix_actual
#print axioms first_preview_error
#print axioms prefix_populates
#print axioms modeled_finish
#print axioms projected_populates
#print axioms usizePick_sound
#print axioms seeded_first_preview_error
#print axioms seeded_failed_guard
#print axioms seeded_after_prepared
#print axioms seeded_first_post_draw_error
#print axioms conditional_selected_event

end CpuKrausComposition
