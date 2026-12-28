import ArrayJoin
import GpuShotRestore

-- Preserve the initial-state error and the first conversion failure before
-- touching the outer stream. Local replies cannot supply a replacement row,
-- target list, operator, boundary or application count.
namespace MixedInput
open QuriTrajectoryBridge (Application)
open DistributionCuda.Entry (Native)

inductive Buffer where
  | channels | boundaries | operators (i : Nat) | plane (i j : Nat) (imag : Bool) | applications

-- ABI sizes, primitive allocation replies, and the shape and finite tags
-- of the same readonly complex128 view. No callback chooses a CoreError.
structure Checks where
  channelSize : Nat
  operatorSize : Nat
  applicationSize : Nat
  reserve : Buffer → Nat → Bool
  shape : Nat → Nat × Nat
  finite : Nat → Nat → Nat → Nat → Bool → Rat → Bool

def allocate (c : Checks) (buf : Buffer) (count : Nat) : Except Native Unit :=
  let bytes := count * match buf with
    | .channels => c.channelSize
    | .operators _ => c.operatorSize
    | .applications => c.applicationSize
    | .boundaries | .plane .. => 8
  if bytes ≥ 2^64 then .error .ResourceSizeOverflow
  else if c.reserve buf bytes then .ok () else .error (.ResourceAllocationFailed bytes)

def entry (c : Checks) (i : Nat) (app : Application Rat) : Except Native Unit := do
  if app.targets.length ≥ 64 then throw .QubitCountTooLarge
  let d := 2^app.targets.length
  if d*d ≥ 2^64 then throw .ResourceSizeOverflow
  if app.operators.isEmpty || c.shape i != (d,d) then throw .InvalidInput
  allocate c (.operators i) app.operators.length
  let _ ← app.operators.zipIdx.mapM fun (k,j) => do
    allocate c (.plane i j false) (d*d)
    allocate c (.plane i j true) (d*d)
    if ![false,true].all (fun im => (List.range d).all fun row =>
        (List.range d).all fun col => c.finite i j row col im
          (if im then (k row col).2 else (k row col).1)) then throw .InvalidInput
  if app.targets.isEmpty || !decide app.targets.Nodup then throw .InvalidInput

def prepare {n : Nat} (state : Except Native (Option (GpuShotRestore.Vector n Rat)))
    (apps : List (Application Rat)) (check : Checks) :
    Except Native (Option (GpuShotRestore.Vector n Rat) × List (Application Rat)) := do
  let v ← state
  allocate check .channels apps.length
  allocate check .boundaries apps.length
  let _ ← apps.zipIdx.mapM fun (app,i) => entry check i app
  allocate check .applications apps.length
  return (v,QuriTrajectoryBridge.materialize apps)

theorem position (apps : List (Application Rat)) (i : Nat) :
    QuriTrajectoryBridge.sourceApplication (QuriTrajectoryBridge.materialize apps) i = apps[i]? := by
  rw [QuriTrajectoryBridge.exact_application,QuriTrajectoryBridge.occurrence_targets]

-- Resource overflow precedes observation of a malformed shape.
theorem square_overflow (c : Checks) (i : Nat) (app : Application Rat)
    (width : app.targets.length < 64)
    (large : 2^app.targets.length * 2^app.targets.length ≥ (2:Nat)^64) :
    entry c i app = .error .ResourceSizeOverflow := by
  simp only [entry,show ¬app.targets.length ≥ 64 from Nat.not_le.mpr width,large,↓reduceIte]
  rfl

theorem original {n : Nat} (state : Except Native (Option (GpuShotRestore.Vector n Rat)))
    (apps : List (Application Rat)) (check : Checks) (v ys)
    (done : prepare state apps check = .ok (v,ys)) :
    state = .ok v ∧ ys = apps := by
  simp only [prepare,QuriTrajectoryBridge.occurrence_targets,bind,Except.bind,pure,Except.pure] at done
  repeat' first | contradiction | split at done
  cases done
  exact ⟨rfl,rfl⟩
end MixedInput

namespace DistributionArray
open CpuReturnReentry CpuContinuation AcceptedBranches DistributionPublic DistributionQuri
variable {E : Type} {n : Nat}

-- A failure on the second plane belongs to this occurrence, even if
-- a later coefficient or repeated target would also be invalid.
theorem imaginary_failure (c : MixedInput.Checks) (i j d : Nat)
    (fits : d*d*8 < 2^64) (failed : c.reserve (.plane i j true) (d*d*8) = false) :
    MixedInput.allocate c (.plane i j true) (d*d) =
      .error (.ResourceAllocationFailed (d*d*8)) := by
  simp only [MixedInput.allocate,show ¬d*d*8 ≥ 2^64 from Nat.not_le.mpr fits,failed,↓reduceIte]
  rfl

#print axioms MixedInput.square_overflow
#print axioms imaginary_failure

-- The two owned lists retain their word representation, including signed zero.
-- Only the arithmetic interface decodes their components.
def ownedRows (planes : AcceptedBranches.Planes) := planes.1.zip planes.2

def Frozen (n : Nat) (rows : Rows) (planes : AcceptedBranches.Planes) : Prop :=
  planes = (rows.map Prod.fst,rows.map Prod.snd) ∧ rows.length = 2^n ∧
  ownedRows planes = rows ∧ ∃ re im,
    start n (.vector .f32 (rows.map (decodeRow .f32))) = .ok (.vector re im) ∧
    (ownedRows planes).map (decodeRow .f32) =
      (NativeShotRestore.snapshot (fun i : Fin (2^n) => (re i,im i))).map some

private theorem freeze (rn : Rat → Rat) (rows : Rows)
    (ok : validate rn .f32 n rows = .accepted) :
    Frozen n rows (rows.map Prod.fst,rows.map Prod.snd) := by
  obtain ⟨re,im,source,len,atIndex⟩ := vector_input rn n _ ok
  have pair : ownedRows (rows.map Prod.fst,rows.map Prod.snd) = rows :=
    (List.zip_of_prod (xs := rows) rfl rfl).symm
  refine ⟨rfl,by simpa using len,pair,re,im,source,?_⟩
  rw [pair,GpuShotRestore.owned]
  apply List.ext_getElem?
  intro i
  rw [List.getElem?_map (l := List.ofFn _),List.getElem?_ofFn]
  split
  next h => exact atIndex ⟨i,h⟩
  next h => rw [List.getElem?_eq_none (by rw [len]; omega)]; rfl

-- Direct copy and public re-entry share the same success relation. In either
-- case an allocation failure leaves no second plane available to a launch.
theorem original (q : Args) (f : Cast) (rn : Rat → Rat) (r : Ports E)
    (small : n < 64) (xs : Rows) (shots seed : Int) :
    let rows := xs.map (castPair (f.component .f32))
    let req := request rn r 64 n .f32 .f32 rows
    let arg := stateArgs q (payload f) .f32 (some xs)
    arg.initial = .ok (.vector .f32 (rows.map (decodeRow .f32))) ∧
    match validate rn .f32 n rows with
    | .accepted => match allocate r .f32 64 rows.length with
      | .error e => req = .error e
      | .ok () => ∃ planes, req = .ok planes ∧ Frozen n rows planes
    | why => req = .error (.invalidInput why) ∧
        DistributionPublic.split rn {arg with mode := .compact shots seed} n
          (.vector .f32 (rows.map (decodeRow .f32))) = .error (.vector why) := by
  intro rows req arg
  obtain ⟨same,_,result⟩ := shared q f rn r n small xs shots seed
  refine ⟨same,?_⟩
  cases h : validate rn .f32 n rows
  all_goals
    dsimp only [rows] at h
    rw [h] at result
    try exact result
  unfold req rows
  rw [result.1]
  cases allocate r .f32 64 (xs.map (castPair (f.component .f32))).length with
  | error => rfl
  | ok => exact ⟨_,rfl,freeze rn _ h⟩

theorem saved (q : Args) (f : Cast) (rn : Rat → Rat) (c : Check E) (r : Ports E)
    (raw : Rows) (order : Reusable.orderedFinite c.decode)
    (near : ∀ x, c.round x < Reusable.sourceInfinity64 →
      Reusable.nearestCode c.decode x (c.round x)) :
    let k := producer rn 64 n .f32 c
    exportRows false .f32 k raw = .ok (widenRows .f32 raw) ∧
    match checkedReturn .f32 k raw with
    | .error e => exportRows true .f32 k raw = .error e
    | .ok y =>
      exportRows true .f32 k raw = .ok (widenRows .f32 y) ∧
      checkedReturn .f32 k y = .ok y ∧
      (stateArgs q (payload f) .f32 (some (widenRows .f32 y))).initial =
        .ok (.vector .f32 (y.map (decodeRow .f32))) ∧
      (∃ v : AcceptedBranches.Vector .f32, erase v = y ∧
        prepare rn r 64 .f32 (widenRows .f32 y) = branches r 64 n .f32 v) ∧
      ∀ planes, prepare rn r 64 .f32 (widenRows .f32 y) = .ok planes → Frozen n y planes := by
  intro k
  obtain ⟨ordinary,reuse⟩ := continuation q f rn 64 n .f32 c r raw order near
  refine ⟨ordinary,?_⟩
  cases h : checkedReturn .f32 k raw <;> rw [h] at reuse
  · exact reuse
  obtain ⟨sent,fixed,_,same,valid,v,rfl,next⟩ := reuse
  refine ⟨sent,fixed,same,⟨v,rfl,next⟩,?_⟩
  intro planes prepared
  rw [next] at prepared
  unfold branches at prepared
  cases conv : r.conversion <;> simp only [conv] at prepared
  · cases prepared
  cases backend : r.backend <;> simp only [backend] at prepared
  · cases prepared
  cases copy : r.copy <;> simp only [copy] at prepared
  · cases prepared
  split at prepared
  · cases alloc : allocate r (prec .f32) 64 (2^n) <;> rw [alloc] at prepared
    · cases prepared
    cases prepared
    exact freeze rn _ valid
  · split at prepared <;> cases prepared

-- This is the actual paired buffer decoded at its own width. The fallback
-- is unreachable by the checked length and the whole-input finite scan.
def initial (n : Nat) (planes : AcceptedBranches.Planes) : Fin (2^n) → Rat × Rat :=
  fun i => (((ownedRows planes).map (decodeRow .f32))[i.val]?.join).getD (0,0)

open DistributionCuda.Entry (Native)

def inputFault : AcceptedBranches.Failure Native → Native
  | .original e => e
  | .qubitCountTooLarge _ => .QubitCountTooLarge
  | .invalidInput _ => .InvalidInput
  | .unsupportedPrecision => .UnsupportedCapability
  | .sizeOverflow _ => .ResourceSizeOverflow
  | .allocation bytes _ => .ResourceAllocationFailed bytes

-- Feed the two lists that request actually returned into the mixed call.
-- No alternative vector is supplied even when the working row is dirty.
def mixedState (rn : Rat → Rat) (r : Ports Native) (f : Cast) (xs : Rows) (width : Nat)
    : Except Native (Option (GpuShotRestore.Vector (2^width) Rat)) :=
  let rows := xs.map (castPair (f.component .f32))
  ((request rn r 64 width .f32 .f32 rows).mapError inputFault).map fun planes =>
    some (initial width planes)

def OwnedInput (rn : Rat → Rat) (r : Ports Native) (f : Cast) (xs : Rows)
    (apps : List (QuriTrajectoryBridge.Application Rat))
    (checks : MixedInput.Checks) : Prop :=
    let rows := xs.map (castPair (f.component .f32))
    let state := mixedState rn r f xs n
    let prepared := MixedInput.prepare state apps checks
    match request rn r 64 n .f32 .f32 rows with
    | .error e => prepared = .error (inputFault e)
    | .ok planes =>
      Frozen n rows planes ∧ validate rn .f32 n (ownedRows planes) = .accepted ∧
      ∀ v ys, prepared = .ok (v,ys) → v = some (initial n planes) ∧ ys = apps ∧
        ∀ backend dirty, GpuShotRestore.copy backend
          (NativeShotRestore.snapshot (initial n planes)) dirty = initial n planes

theorem to_mixed (rn : Rat → Rat) (r : Ports Native) (f : Cast) (xs : Rows) (small : n < 64)
    (apps : List (QuriTrajectoryBridge.Application Rat))
    (checks : MixedInput.Checks) :
    OwnedInput (n := n) rn r f xs apps checks := by
  unfold OwnedInput
  intro rows state prepared
  cases h : request rn r 64 n .f32 .f32 rows with
  | error e =>
    unfold prepared state mixedState
    simp only [rows] at h
    simp only [MixedInput.prepare,h,Except.mapError,Except.map,bind,Except.bind]
  | ok planes =>
    have passed := h
    unfold request at passed
    simp only [small,↓reduceIte,prec] at passed
    split at passed <;> try contradiction
    rename_i valid
    have frozen : Frozen n rows planes := by
      cases hc : allocate r .f32 64 rows.length <;>
        simp [hc,Except.map,split_exact] at passed
      subst planes
      exact freeze rn rows valid
    refine ⟨frozen,by rw [frozen.2.2.1]; exact valid,?_⟩
    intro v ys done
    obtain ⟨hv,rfl⟩ := MixedInput.original _ _ _ _ _ done
    change mixedState rn r f xs n = .ok v at hv
    unfold mixedState at hv
    simp only [rows] at h
    simp only [h,Except.map,Except.mapError,Except.ok.injEq] at hv
    exact ⟨hv.symm,rfl,fun backend dirty => GpuShotRestore.copy_exact backend _ dirty⟩

#print axioms to_mixed

open GpuShotRestore (nativeSteps setup sample Placed Groups)
open CpuShotContract (shot run terminal_reads_committed_frame)
open GpuTrajectorySeeded (sourceDraw)

theorem from_owner {H B : Type} {b : GpuTrajectorySeeded.Backend}
    (rows : Rows) (planes : AcceptedBranches.Planes) (owned : Frozen n rows planes)
    (p : GpuShotRestore.Ports b (2^n) Rat H B E) (groups : Groups Rat)
    (apps : List (QuriTrajectoryBridge.Application Rat)) (placed : Placed groups apps)
    (shots cursor : Nat) (stream : Nat → UInt64) (positive : shots ≠ 0) :
    let v := initial n planes
    let snapshot := NativeShotRestore.snapshot v
    let steps := nativeSteps p snapshot groups apps
    start n (.vector .f32 (rows.map (decodeRow .f32))) =
      .ok (.vector (fun i => (v i).1) (fun i => (v i).2)) ∧
    sample p v groups apps shots cursor stream =
      (cursor+1, match setup p snapshot apps shots (stream cursor) with
        | .error e => .error (.inl e)
        | .ok f => (run steps (GpuShotRestore.beginShot f (stream cursor)) []
            (List.range shots)).1.map QuriTrajectoryBridge.counts) ∧
    ∀ f w,
      let answer := shot steps (f,w)
      match p.launch f.shot f.current (NativeShotRestore.width b (2^n)) with
      | .error e => answer = (.error (.inr e),f,w)
      | .ok () => match steps.schedule ({f with live := v},w) with
        | (.error e,z) => answer = (.error e,z)
        | (.ok (),z) =>
          answer = ((p.terminal z.1 (sourceDraw z.2).1).mapError Sum.inl,
            {z.1 with shot := z.1.shot+1},(sourceDraw z.2).2) := by
  intro v snapshot steps
  obtain ⟨_,_,_,re,im,input,same⟩ := owned
  have pair : v = fun i => (re i,im i) := by
    funext i
    simp [v,initial,same,GpuShotRestore.owned,i.isLt]
  refine ⟨by rw [pair]; exact input,?_,?_⟩
  · rw [GpuShotRestore.public_result p v groups apps shots cursor stream positive placed]
    unfold steps snapshot
    rw [GpuShotRestore.shot_refines p v groups apps placed,GpuShotRestore.owned]
    cases setup p (List.ofFn v) apps shots (stream cursor) <;> rfl
  · intro f w answer
    have reset := GpuShotRestore.native_reset p v groups apps f w
    change steps.reset (f,w) = _ at reset
    cases h : p.launch f.shot f.current (NativeShotRestore.width b (2^n)) with
    | error => simp [answer,shot,CpuShotContract.chain,reset,h]
    | ok u =>
      cases u
      rw [h] at reset
      rcases sent : steps.schedule ({f with live := v},w) with ⟨_ | _,z⟩
      · simp [answer,shot,CpuShotContract.chain,reset,sent]
      · exact terminal_reads_committed_frame steps (f,w) ({f with live := v},w) z reset sent

#print axioms original
#print axioms saved
#print axioms from_owner
end DistributionArray
