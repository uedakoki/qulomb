/- The number of successful publications labels logical generations. Neither
   the labels nor the leases model native addresses, refcounts or GC. -/
namespace PublicationLeases

structure Lease where
  generation : Nat
  select : Nat → Nat

structure Ledger (A : Type u) where
  published : List A
  leases : Nat → Option Lease

inductive Event (A : Type u) (E : Type v) where
  | publish (token : Nat) (result : Except E A)
  | derive (source child : Nat) (select : Nat → Nat)
  | release (token : Nat)

private def put (slots : Nat → Option Lease) (key : Nat) (value : Option Lease) :=
  fun t => if t = key then value else slots t

def Ledger.update (s : Ledger A) : Event A E → Ledger A
  | .publish t (.ok raw) =>
    match s.leases t with
    | none => ⟨s.published ++ [raw], put s.leases t (some ⟨s.published.length, id⟩)⟩
    | some _ => s
  | .publish _ (.error _) => s
  | .derive source child select =>
    match s.leases source, s.leases child with
    | some parent, none =>
      { s with leases := put s.leases child (some ⟨parent.generation, parent.select ∘ select⟩) }
    | _, _ => s
  | .release t => { s with leases := put s.leases t none }

def keeps (token : Nat) : Event A E → Prop
  | .release t => token ≠ t
  | _ => True

def Live (s : Ledger A) (token : Nat) (view : Lease) : Prop :=
  s.leases token = some view ∧ view.generation < s.published.length

def read (sample : A → Nat → Option V) (s : Ledger A) (token index : Nat) :
    Option (StateOwnership.Observation V) := do
  let view ← s.leases token
  let raw ← s.published[view.generation]?
  let value ← sample raw (view.select index)
  pure ⟨view.generation, .readOnly, value⟩

theorem read_bound (s : Ledger A) (token : Nat) (view : Lease) (raw : A)
    (lease : s.leases token = some view) (source : s.published[view.generation]? = some raw)
    (sample : A → Nat → Option V) (i : Nat) :
    read sample s token i =
      (sample raw (view.select i)).map (fun value => ⟨view.generation, .readOnly, value⟩) := by
  cases h : sample raw (view.select i) <;> simp [read, lease, source, h]

theorem new_publication (s : Ledger A) (fresh : s.leases token = none) (raw : A) :
    let next := s.update (.publish token (.ok raw) : Event A E)
    next.published[s.published.length]? = some raw ∧
      next.leases token = some ⟨s.published.length, id⟩ := by
  simp [Ledger.update, fresh, put]

theorem derive_inherits (s : Ledger A) (view : Lease) (select : Nat → Nat)
    (parent : s.leases source = some view) (free : s.leases child = none) :
    (s.update (.derive source child select : Event A E)).leases child =
      some ⟨view.generation, view.select ∘ select⟩ := by
  simp [Ledger.update, parent, free, put]

theorem read_descendant_after_parent_release (s : Ledger A) (view : Lease)
    (parent : Live s source view) (free : s.leases child = none)
    (select : Nat → Nat) (sample : A → Nat → Option V) (i : Nat) :
    let after := s.update (.derive source child select : Event A E) |>.update (.release source : Event A E)
    Live after child ⟨view.generation, view.select ∘ select⟩ ∧
    read sample after child i = read sample s source (select i) := by
  have different : child ≠ source := by
    intro eq
    simp [eq, parent.1] at free
  simp [Live, read, Ledger.update, parent.1, parent.2, free, put, different, Function.comp_def]

theorem failed_publication (s : Ledger A) (token : Nat) (error : E) :
    s.update (.publish token (.error error)) = s := rfl

private theorem old_step (s : Ledger A) (token : Nat) (view : Lease)
    (live : Live s token view) (event : Event A E) (safe : keeps token event) :
    Live (s.update event) token view ∧
      (s.update event).published[view.generation]? = s.published[view.generation]? := by
  obtain ⟨bound, existsInPast⟩ := live
  have unchanged : Live s token view ∧ s.published[view.generation]? = s.published[view.generation]? :=
    ⟨⟨bound, existsInPast⟩, rfl⟩
  cases event with
  | publish t result =>
    cases result with
    | error e => exact ⟨⟨bound, existsInPast⟩, rfl⟩
    | ok raw =>
      cases free : s.leases t with
      | some existing => simpa [Ledger.update, free] using unchanged
      | none =>
        have different : token ≠ t := by
          intro eq
          simp [eq, free] at bound
        simp only [Ledger.update, free]
        exact ⟨⟨by simp [put, different, bound], by simpa using Nat.lt_succ_of_lt existsInPast⟩,
          List.getElem?_append_left existsInPast⟩
  | derive source child select =>
    cases parent : s.leases source with
    | none => simpa [Ledger.update, parent] using unchanged
    | some already =>
      cases free : s.leases child with
      | some existing => simpa [Ledger.update, parent, free] using unchanged
      | none =>
        have different : token ≠ child := by
          intro eq
          simp [eq, free] at bound
        simp [Ledger.update, parent, free, put, different, Live, bound, existsInPast]
  | release t =>
    have different : token ≠ t := safe
    simp [Ledger.update, put, different, Live, bound, existsInPast]

theorem old_view (s : Ledger A) (token : Nat) (view : Lease) (live : Live s token view)
    (events : List (Event A E)) (safe : ∀ e ∈ events, keeps token e)
    (sample : A → Nat → Option V) (index : Nat) :
    read sample (events.foldl Ledger.update s) token index = read sample s token index := by
  induction events generalizing s with
  | nil => rfl
  | cons e rest ih =>
    obtain ⟨next, sameRaw⟩ := old_step s token view live e (safe e (by simp))
    rw [List.foldl_cons, ih (s.update e) next (fun k hk => safe k (by simp [hk]))]
    simp [read, live.1, next.1, sameRaw]

-- A successful QURI return is an owned result distinct from the two raw
-- leases; its correction changes neither previously published owner.
theorem retry_and_owned_return {n : Nat} (s : Ledger (Reusable.State n))
    (a b retry : Nat) (av bv : Lease) (aLive : Live s a av) (bLive : Live s b bv)
    (fresh : s.leases retry = none)
    (e : E) (retried raw other returned : Reusable.State n)
    (source : s.published[av.generation]? = some raw)
    (otherSource : s.published[bv.generation]? = some other)
    (ok : Reusable.State n → Bool) (repair : Reusable.State n → Option (Reusable.State n))
    (upper : Reusable.Upper) (limit δ : Rat) (nonneg : 0 ≤ δ)
    (cutoff : limit ≤ δ * δ) (success : Reusable.checked ok repair upper limit raw = some returned)
    (sample : Reusable.State n → Nat → Option V) (ia ib : Nat) :
    let after := s.update (.publish retry (.error e)) |>.update (.publish retry (.ok retried) : Event _ E)
    s.update (.publish retry (.error e)) = s ∧
    after.leases retry = some ⟨s.published.length, id⟩ ∧
    after.published[s.published.length]? = some retried ∧
    read sample after a ia =
      (sample raw (av.select ia)).map (fun value => ⟨av.generation, .readOnly, value⟩) ∧
    read sample after b ib =
      (sample other (bv.select ib)).map (fun value => ⟨bv.generation, .readOnly, value⟩) ∧
    ok returned = true ∧ Reusable.checked ok repair upper limit returned = some returned ∧
    (ok raw = true → returned = raw) ∧
    ((Reusable.coords raw returned).map Reusable.exactChange).sum ≤ δ * δ := by
  obtain ⟨accepted, fixed, same, bounded⟩ :=
    Reusable.accepted_fixed ok repair upper limit δ raw returned nonneg cutoff success
  let events : List (Event _ E) := [.publish retry (.error e), .publish retry (.ok retried)]
  have keepA : ∀ event ∈ events, keeps a event := by simp [events, keeps]
  have keepB : ∀ event ∈ events, keeps b event := by simp [events, keeps]
  have oldA := old_view s a av aLive events keepA sample ia
  have oldB := old_view s b bv bLive events keepB sample ib
  have publish := new_publication (E := E) s fresh retried
  exact ⟨rfl, publish.2, publish.1, oldA.trans (read_bound s a av raw aLive.1 source sample ia),
    oldB.trans (read_bound s b bv other bLive.1 otherSource sample ib),
    accepted, fixed, fun h => (same h).symm, bounded⟩

-- The normal host-state gate must consume both prior read-only projections
-- together with nonpublication, fresh retry and owned QURI re-entry.
example {n : Nat} (s : Ledger (Reusable.State n))
    (a b retry : Nat) (av bv : Lease) (aLive : Live s a av) (bLive : Live s b bv)
    (fresh : s.leases retry = none)
    (e : E) (retried raw other returned : Reusable.State n)
    (source : s.published[av.generation]? = some raw)
    (otherSource : s.published[bv.generation]? = some other)
    (ok : Reusable.State n → Bool) (repair : Reusable.State n → Option (Reusable.State n))
    (upper : Reusable.Upper) (limit δ : Rat) (nonneg : 0 ≤ δ)
    (cutoff : limit ≤ δ * δ) (success : Reusable.checked ok repair upper limit raw = some returned)
    (sample : Reusable.State n → Nat → Option V) (ia ib : Nat) :
    let after := s.update (.publish retry (.error e)) |>.update (.publish retry (.ok retried) : Event _ E)
    s.update (.publish retry (.error e)) = s ∧
    after.leases retry = some ⟨s.published.length, id⟩ ∧
    after.published[s.published.length]? = some retried ∧
    read sample after a ia =
      (sample raw (av.select ia)).map (fun value => ⟨av.generation, .readOnly, value⟩) ∧
    read sample after b ib =
      (sample other (bv.select ib)).map (fun value => ⟨bv.generation, .readOnly, value⟩) ∧
    ok returned = true ∧ Reusable.checked ok repair upper limit returned = some returned ∧
    (ok raw = true → returned = raw) ∧
    ((Reusable.coords raw returned).map Reusable.exactChange).sum ≤ δ * δ :=
  retry_and_owned_return s a b retry av bv aLive bLive fresh e retried raw other returned
    source otherSource ok repair upper limit δ nonneg cutoff success sample ia ib

#print axioms new_publication
#print axioms derive_inherits
#print axioms read_descendant_after_parent_release
#print axioms old_view
#print axioms retry_and_owned_return
end PublicationLeases
