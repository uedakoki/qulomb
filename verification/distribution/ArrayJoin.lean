import ArrayContract

namespace DistributionArray
open CpuReturnReentry CpuContinuation AcceptedBranches DistributionPublic DistributionQuri
open InitialStateHandoff (validateInput DecodedInput)
variable {E : Type}

def selected : Precision → DeviceAdmission.Precision
  | .f32 => .f32
  | .f64 => .f64

-- One scalar conversion per component. Only a previously widened finite
-- word is required to round-trip. General inputs can round or overflow.
structure Cast where
  component : DeviceAdmission.Precision → Fields → Fields
  exact : ∀ p w, supported p w →
    component (selected p) (widen p w) = narrowImage p (widen p w)

def payload (f : Cast) (p : DeviceAdmission.Precision) (xs : Rows) :=
  let dtype : Precision := match p with | .f32 => .f32 | .f64 => .f64
  (xs.map (castPair (f.component p))).map (decodeRow dtype)

theorem current (q : Args) (f : Cast) (p : Precision) (xs : Rows) :
    (stateArgs q (payload f) (selected p) (some xs)).initial =
      .ok (.vector (prec p) ((xs.map (castPair (f.component (selected p)))).map (decodeRow p))) := by
  cases p <;> rfl

-- The compact state sampler changes the execution mode only. Preparation
-- splits the same converted cells and charges only the reached reservations.
theorem shared (q : Args) (f : Cast) (rn : Rat → Rat) (r : Ports E)
    (n : Nat) (small : n < 64) (xs : Rows) (shots seed : Int) :
    let rows := xs.map (castPair (f.component .f32))
    let arg := stateArgs q (payload f) .f32 (some xs)
    let sample := {arg with mode := .compact shots seed}
    let input := Initial.vector .f32 (rows.map (decodeRow .f32))
    arg.initial = .ok input ∧ sample.initial = .ok input ∧
    match validate rn .f32 n rows with
    | .accepted =>
      request rn r 64 n .f32 .f32 rows =
        (allocate r .f32 64 rows.length).map (fun _ => (rows.map Prod.fst,rows.map Prod.snd)) ∧
      ∃ re im, start n input = .ok (.vector re im) ∧ rows.length = 2^n ∧
        ∀ i : Fin (2^n), (rows.map (decodeRow .f32))[i.val]? = some (some (re i,im i))
    | why =>
      request rn r 64 n .f32 .f32 rows = .error (.invalidInput why) ∧
      DistributionPublic.split rn sample n input = .error (.vector why) := by
  intro rows arg sample input
  refine ⟨rfl,rfl,?_⟩
  by_cases ok : validate rn .f32 n rows = .accepted
  · rw [ok]
    obtain ⟨re,im,started,len,values⟩ := vector_input rn n _ ok
    exact ⟨by simp [request,small,ok,prec,split_exact], re,im,started,by simpa using len,values⟩
  · have failed := vector_refusal rn sample n small .f32 (rows.map (decodeRow .f32)) _ rfl ok
    cases h : validate rn .f32 n rows <;> rw [h] at ok <;> try contradiction
    all_goals exact ⟨by simp [request,small,h], h ▸ failed⟩

-- Obtain supported words from the actual scan, not from a proposed next input.
theorem finite (rn : Rat → Rat) (p : Precision) (xs : Rows)
    (s : Option InitialStateHandoff.SumState)
    (ok : InitialStateHandoff.scan rn (prec p) s (xs.map (decodeRow p)) ≠ none) :
    ∃ v : AcceptedBranches.Vector p, erase v = xs := by
  induction xs generalizing s with
  | nil => exact ⟨[],rfl⟩
  | cons z xs ih =>
    rw [List.map_cons] at ok
    cases h : decodeRow p z with
    | none => rw [h] at ok; exact False.elim (ok rfl)
    | some a =>
      rw [h, InitialStateHandoff.scan] at ok
      have both : supported p z.1 ∧ supported p z.2 := by
        cases p <;> simp [decodeRow,supported] at h ⊢ <;> tauto
      obtain ⟨v,hv⟩ := ih _ ok
      exact ⟨(⟨z.1,both.1⟩,⟨z.2,both.2⟩) :: v, congrArg (z :: ·) hv⟩

def exportRows (reuse : Bool) (p : Precision) (c : Check E) (raw : Rows) :=
  PublicReentry.deliver reuse p c (.ok raw)

theorem ordinary (p : Precision) (c : Check E) (raw : Rows) :
    exportRows false p c raw = .ok (widenRows p raw) := by rfl

theorem continuation (q : Args) (f : Cast) (rn : Rat → Rat) (bits n : Nat)
    (p : Precision) (c : Check E) (r : Ports E) (raw : Rows)
    (order : Reusable.orderedFinite c.decode)
    (near : ∀ x, c.round x < Reusable.sourceInfinity64 →
      Reusable.nearestCode c.decode x (c.round x)) :
    let k := producer rn bits n p c
    exportRows false p k raw = .ok (widenRows p raw) ∧
    match checkedReturn p k raw with
    | .error e => exportRows true p k raw = .error e
    | .ok y =>
      exportRows true p k raw = .ok (widenRows p y) ∧
      checkedReturn p k y = .ok y ∧
      ((k.accepted raw = true ∧ y = raw) ∨ (k.accepted raw = false ∧ y.length = raw.length ∧
        ((changes k raw y).map Reusable.exactChange).sum ≤ delta p * delta p)) ∧
      (stateArgs q (payload f) (selected p) (some (widenRows p y))).initial =
        .ok (.vector (prec p) (y.map (decodeRow p))) ∧
      validate rn p n y = .accepted ∧
      ∃ v : AcceptedBranches.Vector p, erase v = y ∧
        prepare rn r bits p (widenRows p y) = branches r bits n p v := by
  intro k
  refine ⟨ordinary p k raw,?_⟩
  cases h : checkedReturn p k raw with
  | error e =>
    change (checkedReturn p k raw).map (widenRows p) = _
    rw [h]; rfl
  | ok y =>
    have valid := accepted k p raw y h
    simp only [k,producer,decide_eq_true_eq] at valid
    have scanned : InitialStateHandoff.scan rn (prec p) (some (0,0))
        (y.map (decodeRow p)) ≠ none := by
      intro bad
      have := valid.2
      simp [validate,validateInput,bad] at this
      split at this <;> contradiction
    obtain ⟨v,rfl⟩ := finite rn p y _ scanned
    obtain ⟨sent,fixed,bound,next⟩ :=
      PublicReentry.bounded_reentry rn bits n p c r raw v order near h
    refine ⟨sent,fixed,bound,?_,valid.2,v,rfl,next⟩
    rw [current]
    have same : (widenRows p (erase v)).map (castPair (f.component (selected p))) = erase v := by
      refine Eq.trans ?_ (copied p v)
      simp only [widenRows,erase,List.map_map,Function.comp_def,castPair]
      apply List.map_congr_left
      intro z _
      rw [f.exact p _ z.1.property,f.exact p _ z.2.property]
    rw [same]

-- A malformed supported dtype is checked in its own precision first.
theorem refusal (rn : Rat → Rat) (q : Args) (r : Ports E) (n : Nat)
    (small : n < 64) (p : Precision) (xs : Rows) (requested : InitialStateHandoff.Precision)
    (bad : validate rn p n xs ≠ .accepted) :
    request rn r 64 n p requested xs = .error (.invalidInput (validate rn p n xs)) ∧
    DistributionPublic.split rn q n (.vector (prec p) (xs.map (decodeRow p))) =
      .error (.vector (validate rn p n xs)) := by
  exact ⟨by simp [request,small,bad], vector_refusal rn q n small _ _ _ rfl bad⟩

-- Direct complex arrays keep their stored dtype. A requested precision
-- mismatch must not hide malformed data or reach either plane reservation.
theorem mismatch (rn : Rat → Rat) (r : Ports E) (n : Nat) (small : n < 64)
    (p : Precision) (xs : Rows) (requested : InitialStateHandoff.Precision)
    (different : prec p ≠ requested) :
    let input := xs.map (decodeRow p)
    request rn r 64 n p requested xs =
      if xs.length ≠ 2^n then .error (.invalidInput .shape)
      else if input.mapM id = none then .error (.invalidInput .nonfinite)
      else if validate rn p n xs = .accepted then .error .unsupportedPrecision
      else .error (.invalidInput (validate rn p n xs)) := by
  intro input
  rw [request, ite_eq_left small]
  by_cases size : xs.length = 2^n
  · have len : input.length = 2^n := by simp [input,size]
    by_cases missing : input.mapM id = none
    · have bad : validate rn p n xs = .nonfinite :=
        InitialStateHandoff.nonfinite_beats_norm rn (prec p) input _ len missing
      simp [size,missing,bad]
    · simp [size,missing,different]
  · have bad : validate rn p n xs = .shape := by simp [validate,validateInput,size]
    simp [size,bad]

#print axioms mismatch
#print axioms shared
#print axioms continuation
#print axioms refusal
end DistributionArray
