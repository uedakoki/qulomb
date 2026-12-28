/- A lease models a strong reference to one already-published
generation, not a CPython refcount or an address. Only a guaranteed view or
buffer export may derive a lease. Copy, later publication and return-only
repair do not change leases on this generation. -/
namespace StateOwnership

inductive Event where
  | derive (source new : Nat)
  | release (name : Nat)
  | independent

def step (live : List Nat) : Event → List Nat
  | .derive source new =>
    if source ∈ live ∧ new ∉ live then new :: live else live
  | .release name => live.erase name
  | .independent => live

def keeps (token : Nat) : Event → Prop
  | .release name => token ≠ name
  | _ => True

theorem retained (events : List Event) (live : List Nat) (token : Nat)
    (initial : token ∈ live) (safe : ∀ e ∈ events, keeps token e) :
    token ∈ events.foldl step live := by
  induction events generalizing live with
  | nil => exact initial
  | cons event rest restIH =>
    change token ∈ rest.foldl step (step live event)
    apply restIH
    · cases event with
      | derive source new =>
        simp only [step]
        split
        · exact List.mem_cons_of_mem _ initial
        · exact initial
      | release name =>
        have different : token ≠ name := safe (.release name) (by simp)
        exact (List.mem_erase_of_ne different).mpr initial
      | independent => exact initial
    · intro event h
      exact safe event (List.mem_cons_of_mem _ h)

def descendants (wrapper view slice exported : Nat) : List Event :=
  [.derive wrapper view, .derive view slice, .derive slice exported,
   .release wrapper, .release view, .release slice]

theorem export_after_parent_releases (wrapper view slice exported : Nat)
    (wv : wrapper ≠ view) (ws : wrapper ≠ slice) (we : wrapper ≠ exported)
    (vs : view ≠ slice) (ve : view ≠ exported) (se : slice ≠ exported) :
    (descendants wrapper view slice exported).foldl step [wrapper] = [exported] := by
  simp [descendants, step,
    Ne.symm wv, Ne.symm ws, Ne.symm we, Ne.symm vs, Ne.symm ve, Ne.symm se]

inductive Access where
  | readOnly
  | writable

structure Observation (A : Type u) where
  owner : Nat
  access : Access
  value : A

def original (generation : Nat × A) : Observation A :=
  ⟨generation.1, .readOnly, generation.2⟩

def Observation.atIndex (obs : Observation (List A)) (i : Nat) : Option (Observation A) :=
  obs.value[i]?.map fun value => ⟨obs.owner, obs.access, value⟩

def read (live : List Nat) (token : Nat) (generation : Nat × A) : Option (Observation A) :=
  if token ∈ live then some (original generation) else none

-- A basic slice is modeled by its index projection. Copies can be edited
-- freely, while the earlier immutable generation remains the read source.
theorem projected_old_export (prior : List (Nat × List A)) (start i : Nat)
    (calls : List (Except E (List A))) (events : List Event)
    (wrapper view slice exported : Nat)
    (wv : wrapper ≠ view) (ws : wrapper ≠ slice) (we : wrapper ≠ exported)
    (vs : view ≠ slice) (ve : view ≠ exported) (se : slice ≠ exported)
    (safe : ∀ e ∈ events, keeps exported e) (old : i < prior.length)
    (index : Nat → Nat) (j : Nat) :
    let leases := (descendants wrapper view slice exported ++ events).foldl step [wrapper]
    ((RawPublication.publishedAfter prior start calls)[i]?.bind
      (read leases exported)).bind (fun observation => observation.atIndex (index j)) =
    prior[i]?.bind (fun generation => (original generation).atIndex (index j)) := by
  simp only [List.foldl_append, export_after_parent_releases _ _ _ _ wv ws we vs ve se,
    RawPublication.view_retains_result _ _ _ _ old]
  have active := retained events [exported] exported (by simp) safe
  cases prior[i]? <;> simp [read, active]

-- Separate scoped QURI promise: a successful return does not mutate the
-- retained raw value; the new value satisfies same-native re-entry and bound.
theorem quri_result_beside_retained_raw (ok : Reusable.State n → Bool)
    (repair : Reusable.State n → Option (Reusable.State n))
    (upper : Reusable.Upper) (limit δ : Rat) (raw returned : Reusable.State n)
    (nonneg : 0 ≤ δ) (cutoff : limit ≤ δ * δ)
    (success : Reusable.checked ok repair upper limit raw = some returned)
    (events : List Event) (exported generation : Nat) (safe : ∀ e ∈ events, keeps exported e) :
    read (events.foldl step [exported]) exported (generation, raw) =
      some ⟨generation, .readOnly, raw⟩ ∧
    ok returned = true ∧
    Reusable.checked ok repair upper limit returned = some returned ∧
    (ok raw = true → returned = raw) ∧
    ((Reusable.coords raw returned).map Reusable.exactChange).sum ≤ δ * δ := by
  have active := retained events [exported] exported (by simp) safe
  obtain ⟨accepted, fixed, unchanged, distance⟩ :=
    Reusable.accepted_fixed ok repair upper limit δ raw returned nonneg cutoff success
  exact ⟨by simp [read, active, original], accepted, fixed, fun rawOk => (unchanged rawOk).symm, distance⟩

-- Ordinary semantic consumers: require the typed observation across a failure
-- and retry and the same-native acceptance, not merely the existence of names.
example (prior : List (Nat × List A)) (start i : Nat) (e : E) (retry : List A)
    (w v s b j : Nat) (wv : w ≠ v) (ws : w ≠ s) (wb : w ≠ b)
    (vs : v ≠ s) (vb : v ≠ b) (sb : s ≠ b) (old : i < prior.length)
    (generation : Nat × List A) (value : A)
    (atPrior : prior[i]? = some generation) (atIndex : generation.2[j]? = some value) :
    ((RawPublication.publishedAfter prior start [.error e, .ok retry])[i]?.bind
      (read ((descendants w v s b).foldl step [w]) b)).bind
        (fun observation => observation.atIndex j) =
      some ⟨generation.1, .readOnly, value⟩ := by
  have exact := projected_old_export prior start i [.error e, .ok retry] []
      w v s b wv ws wb vs vb sb (by simp) old id j
  simpa [atPrior, atIndex, original, Observation.atIndex] using exact

example (ok : Reusable.State n → Bool) (repair : Reusable.State n → Option (Reusable.State n))
    (upper : Reusable.Upper) (limit δ : Rat) (raw returned : Reusable.State n)
    (nonneg : 0 ≤ δ) (cutoff : limit ≤ δ * δ)
    (success : Reusable.checked ok repair upper limit raw = some returned)
    (events : List Event) (exported generation : Nat) (safe : ∀ e ∈ events, keeps exported e) :
    read (events.foldl step [exported]) exported (generation, raw) =
      some ⟨generation, .readOnly, raw⟩ ∧
    ok returned = true ∧
    Reusable.checked ok repair upper limit returned = some returned ∧
    (ok raw = true → returned = raw) ∧
    ((Reusable.coords raw returned).map Reusable.exactChange).sum ≤ δ * δ :=
  quri_result_beside_retained_raw ok repair upper limit δ raw returned
    nonneg cutoff success events exported generation safe

#print axioms export_after_parent_releases
#print axioms projected_old_export
#print axioms quri_result_beside_retained_raw
end StateOwnership
