import CpuDensePublic
import Lean.Util.CollectAxioms

open CpuDensePublic CpuOwnedUnitary

variable {E F : Type}

example (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F)
    (safe : Safe o gs (split xs)) (ok : first o gs xs hit e = .ok ()) :
    ∃ host, run o gs xs hit e = .ok host ∧ Action o gs (split xs) host :=
  public_action o gs xs hit e safe ok

-- The singleton result is the actual returned owner at every global index.
example (o : Options) (g : Gate) (xs : Host) (hit : Bool) (e : Effects E F)
    (valid : Valid o g (split xs)) (ok : first o [g] xs hit e = .ok ()) :
    ∃ host, run o [g] xs hit e = .ok host ∧ host.length = 2^o.n ∧
      ∀ x < 2^o.n, ∃ z, host[x]? = some z ∧
        |z.1 - (applyExact (matrix o g) (readAt (split xs)) x).1| ≤ budget o ∧
        |z.2 - (applyExact (matrix o g) (readAt (split xs)) x).2| ≤ budget o := by
  rw [result, ok]
  exact ⟨_, rfl, one o g _ valid⟩

example (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F)
    (err : F) (bad : first o gs xs hit e = .error err) :
    run o gs xs hit e = .error err ∧ RawPublication.successAt (run o gs xs hit e, 0) = none :=
  first_refusal o gs xs hit e err bad

example (o : Options) (gs : List Gate) (xs : Host) (hit : Bool) (e : Effects E F) :
    first o gs xs hit e = (do
      e.python
      let core : Except E Unit := do
        inputStatus o xs e
        HostSnapshot.admission [.circuit,.width,.input,.capability,.extra] e.admit
        if !hit then do
          e.snapshot
          e.planning
          e.reserveOps gs.length
          e.storage
        e.estimate
        e.resource
        e.width
        e.allocate false xs.length
        e.allocate true xs.length
        e.host (xs.length * bytes o)
      core.mapError e.translate
      e.box
      e.wrap) := by
  cases hit <;> simp [first, buildStatus, executionStatus, InitialStateHandoff.split, bind_assoc]

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for decl in [``public_action, ``first_refusal, ``saved_columns, ``CpuDenseRoundoff.signed_product] do
    let used ← Lean.collectAxioms decl
    unless used.all allowed.contains do Lean.throwError m!"unexpected axioms: {used}"
    Lean.logInfo m!"{decl}: {used}"

-- Identity rounding is exact for these finite dyadic fixtures. This is an
-- executable check, not a rounding claim for arbitrary rational inputs.
open InitialStateHandoff in
private def ready : Effects (Option Outcome) (Option Outcome) where
  python := .ok ()
  normRound := id
  splitReserved := true
  inputError := some
  admit := fun _ => .ok ()
  snapshot := .ok ()
  planning := .ok ()
  reserveOps := fun _ => .ok ()
  storage := .ok ()
  estimate := .ok ()
  resource := .ok ()
  width := .ok ()
  allocate := fun _ _ => .ok ()
  host := fun _ => .ok ()
  translate := id
  box := .ok ()
  wrap := .ok ()
  invalid := none

private def ix (a b : Nat) : Gate :=
  ⟨a,b,true,fun j => if j ∈ [1,4,11,14] then (0,1) else (0,0), by decide⟩

private def ket : Host := (1,0) :: List.replicate 7 (0,0)

private def observe (p : CpuRaw.Precision) (g : Gate) (hit : Bool) :=
  (run ⟨3,p,id,some,4,1⟩ [g] ket hit ready).toOption.map fun ys => (ys[4]?, ys[1]?)

#guard observe .f32 (ix 2 0) false == some (some (0,1), some (0,0))
#guard observe .f64 (ix 2 0) true == some (some (0,1), some (0,0))
#guard observe .f32 (ix 0 2) false == some (some (0,0), some (0,1))

-- The squared norm exceeds one by 2^-20, between plan.rs's 1e-12 (f64)
-- and 1e-5 (f32). All values here are exact dyadics in the model.
private def nearKet : Host := (1,0) :: (1/1024,0) :: List.replicate 6 (0,0)

#guard (run ⟨3,.f32,id,some,4,1⟩ [ix 2 0] nearKet false ready).toOption ==
  some [(0,0), (0,0), (0,0), (0,0), (0,1), (0,1/1024), (0,0), (0,0)]

#guard
  let o : Options := ⟨3,.f64,id,some,4,1⟩
  let result := run o [ix 2 0] nearKet false ready
  match first o [ix 2 0] nearKet false ready, result, RawPublication.successAt (result, 0) with
  | .error (some .norm), .error (some .norm), none => true
  | _, _, _ => false
