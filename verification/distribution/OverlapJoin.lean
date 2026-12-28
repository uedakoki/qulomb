import Registered

namespace DistributionOverlap
open CpuReturnReentry CpuContinuation PublicReentry PublicationLeases NativeLeaseHandoff
open HostStateNumbers

structure Input (G : Type) where
  width : Nat
  gates : List G
  previous : Rows

variable {G C E : Type}

-- The evaluator used for overlap always returns the unadjusted widened copy.
def vector (a : Adapter G C E) (p : Precision) (c : Check E) (x : Input G) :=
  evaluate a x.width p c x.gates x.previous false

def numeric (xs : Rows) := xs.map fun z =>
  (AcceptedBranches.number .f64 z.1, AcceptedBranches.number .f64 z.2)

abbrev Term (G : Type) := Input G × Input G × WeightedReduction.C

def pair (a : Adapter G C E) (p : Precision) (c : Check E) (term : Term G) :
    Except E (Overlap.Pair × WeightedReduction.C) := do
  let ket ← vector a p c term.1
  let bra ← vector a p c term.2.1
  return ((numeric bra).zip (numeric ket),term.2.2)

inductive Aligned (a : Adapter G C E) (p : Precision) (c : Check E) :
    List (Term G) → List (Overlap.Pair × WeightedReduction.C) → Prop where
  | nil : Aligned a p c [] []
  | cons {term : Term G} {ket bra terms rows}
      (first : vector a p c term.1 = .ok ket) (second : vector a p c term.2.1 = .ok bra)
      (score : let xs := (numeric bra).zip (numeric ket)
               Overlap.pyValue xs = Overlap.reference xs)
      (tail : Aligned a p c terms rows) :
      Aligned a p c (term::terms) (((numeric bra).zip (numeric ket),term.2.2)::rows)

-- Begin after the public length, type and qubit-count checks. Each successful
-- external construction has returned the requested number of amplitudes.
def Outcome (a : Adapter G C E) (p : Precision) (c : Check E) (terms : List (Term G)) : Prop :=
    let call := pair a p c
    let result := terms.mapM call
    match result with
    | .error e => ∃ prior bad tail values, terms = prior ++ bad :: tail ∧
        prior.mapM call = .ok values ∧
        (vector a p c bad.1 = .error e ∨
          ∃ ket, vector a p c bad.1 = .ok ket ∧ vector a p c bad.2.1 = .error e)
    | .ok rows =>
      WeightedReduction.run WeightedReduction.sourceOperation
        (rows.map fun r => (Overlap.reference r.1,0)) (terms.map (·.2.2)) =
        some (Overlap.pySum rows (0,0)) ∧
      Aligned a p c terms rows

theorem weighted (a : Adapter G C E) (p : Precision) (c : Check E) (terms : List (Term G)) :
    Outcome a p c terms := by
  unfold Outcome
  intro call result
  have order (xs : List (Term G)) (ys) (ok : xs.mapM call = .ok ys) :
      xs.map (·.2.2) = ys.map Prod.snd ∧
      Aligned a p c xs ys := by
    induction xs generalizing ys with
    | nil => cases ok; exact ⟨rfl,.nil⟩
    | cons x xs ih =>
      rw [List.mapM_cons] at ok
      cases h : call x <;> rw [h] at ok
      · contradiction
      cases t : xs.mapM call <;> rw [t] at ok
      · contradiction
      cases ok
      obtain ⟨eq,tail⟩ := ih _ t
      unfold call pair at h
      cases hk : vector a p c x.1 <;> rw [hk] at h
      · contradiction
      cases hb : vector a p c x.2.1 <;> rw [hb] at h
      · contradiction
      cases h
      exact ⟨by simp only [List.map_cons,eq],.cons hk hb (Overlap.single _) tail⟩
  unfold result
  cases reply : terms.mapM call with
  | ok rows =>
    obtain ⟨eq,aligned⟩ := order terms rows reply
    rw [eq]
    exact ⟨Observables.weighted_overlap rows,aligned⟩
  | error e =>
    induction terms with
    | nil => contradiction
    | cons x xs ih =>
      rw [List.mapM_cons] at reply
      cases h : call x <;> rw [h] at reply
      · cases reply
        refine ⟨[],x,xs,[],rfl,rfl,?_⟩
        unfold call pair at h
        cases hk : vector a p c x.1 <;> rw [hk] at h
        · cases h; exact .inl rfl
        cases hb : vector a p c x.2.1 <;> rw [hb] at h
        · cases h; exact .inr ⟨_,rfl,rfl⟩
        contradiction
      cases t : xs.mapM call <;> rw [t] at reply
      · cases reply
        obtain ⟨prior,bad,tail,vs,eq,done,stop⟩ := ih t
        exact ⟨x::prior,bad,tail,_::vs,by rw [eq]; rfl,by rw [List.mapM_cons,h,done]; rfl,stop⟩
      contradiction

-- Stable sequences only. None denotes failure of the supported-state type test.
-- The outer length test precedes every pair check, including the first one.
inductive Refusal where
  | lengths | state | width

def collect : List (Option (Input G)) → List (Option (Input G)) →
    List WeightedReduction.C → Except Refusal (List (Term G))
  | [], [], [] => .ok []
  | some k :: ks, some b :: bs, w :: ws =>
    if k.width = b.width then (collect ks bs ws).map ((k,b,w) :: ·) else .error .width
  | none :: _, _ :: _, _ :: _ | _ :: _, none :: _, _ :: _ => .error .state
  | _, _, _ => .error .lengths

def checked (ks bs : List (Option (Input G))) (ws : List WeightedReduction.C) :=
  if ks.length = bs.length ∧ ks.length = ws.length then collect ks bs ws
  else .error .lengths

private theorem ordered (ks bs : List (Option (Input G))) (ws : List WeightedReduction.C)
    (ts : List (Term G)) (ok : collect ks bs ws = .ok ts) :
    ts.map (fun t => some t.1) = ks ∧ ts.map (fun t => some t.2.1) = bs ∧
    ts.map (·.2.2) = ws ∧ ∀ t ∈ ts, t.1.width = t.2.1.width := by
  induction ks generalizing bs ws ts with
  | nil =>
    cases bs <;> cases ws <;> simp [collect] at ok
    subst ts
    simp
  | cons k ks ih =>
    cases bs with
    | nil => cases k <;> cases ws <;> simp [collect] at ok
    | cons b bs =>
      cases ws with
      | nil => cases k <;> cases b <;> simp [collect] at ok
      | cons w ws =>
        cases k <;> cases b <;> simp only [collect] at ok <;> try contradiction
        split at ok
        · rename_i same
          cases h : collect ks bs ws <;> rw [h] at ok
          · contradiction
          cases ok
          obtain ⟨kets,bras,weights,widths⟩ := ih _ _ _ h
          exact ⟨by simp [kets],by simp [bras],by simp [weights],by
            intro t mem
            rcases List.mem_cons.mp mem with rfl | rest
            · exact same
            · exact widths _ rest⟩
        · contradiction

private theorem dimensions (a : Adapter G C E) (p : Precision) (c : Check E)
    (shape : ∀ n xs, a.construct n xs = .ok () → xs.length = 2^n)
    (x : Input G) (xs : Rows) (ok : vector a p c x = .ok xs) :
    (numeric xs).length = 2^x.width := by
  simp only [vector, evaluate, Bind.bind, Except.bind, Pure.pure, Except.pure] at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  cases ok
  simpa only [numeric, List.length_map] using shape _ _ (by assumption)

theorem full_pairs (a : Adapter G C E) (p : Precision) (c : Check E)
    (shape : ∀ n xs, a.construct n xs = .ok () → xs.length = 2^n)
    {ts : List (Term G)} {rows} (same : ∀ t ∈ ts, t.1.width = t.2.1.width)
    (aligned : Aligned a p c ts rows) :
    rows.map (fun row => (row.1.length,row.2)) = ts.map (fun t => (2^t.1.width,t.2.2)) := by
  induction aligned with
  | nil => rfl
  | @cons t k b rest rs hk hb _ _ ih =>
    have equal := same t (by simp)
    have bra := dimensions a p c shape _ _ hb
    rw [← equal] at bra
    have size := Overlap.no_truncation t.1.width (dimensions a p c shape _ _ hk) bra
    simp only [List.map_cons, size, ih (fun u h => same u (by simp [h]))]

#print axioms full_pairs

-- This list describes possible responses, not a log of performed calls.
-- pyLoop inspects the bra only after the ket, and the tail only on success.
def job (a : Adapter G C E) (p : Precision) (c : Check E) (t : Term G) : Overlap.Job E :=
  ((vector a p c t.1).map numeric, (vector a p c t.2.1).map numeric, t.2.2)

theorem loop (a : Adapter G C E) (p : Precision) (c : Check E) (ts : List (Term G))
    (z : Overlap.C) :
    Overlap.pyLoop (ts.map (job a p c)) z =
      (ts.mapM (pair a p c)).map (fun rows => Overlap.pySum rows z) := by
  induction ts generalizing z with
  | nil => rfl
  | cons t ts ih =>
    rw [List.mapM_cons, List.map_cons]
    rw [job, pair]
    cases vector a p c t.1 <;> cases vector a p c t.2.1 <;>
      simp only [Except.map, Bind.bind, Except.bind, Pure.pure, Except.pure,
        Overlap.pyLoop]
    rw [ih]
    cases ts.mapM (pair a p c) <;> rfl

#print axioms loop

-- The same terms feed both the first-error theorem and the public coefficient
-- list. Nothing is evaluated when a later pair fails validation.
theorem submitted (a : Adapter G C E) (p : Precision) (c : Check E)
    (ks bs : List (Option (Input G))) (ws : List WeightedReduction.C) :
    match checked ks bs ws with
    | .error _ => Overlap.pyAccept (ks.map (Option.map Input.width))
        (bs.map (Option.map Input.width)) ws.length = false
    | .ok ts => ts.map (fun t => some t.1) = ks ∧ ts.map (fun t => some t.2.1) = bs ∧
      ts.map (·.2.2) = ws ∧ (∀ t ∈ ts, t.1.width = t.2.1.width) ∧
      Outcome a p c ts ∧ Overlap.pyLoop (ts.map (job a p c)) (0,0) =
        (ts.mapM (pair a p c)).map (fun rows => Overlap.pySum rows (0,0)) := by
  cases h : checked ks bs ws with
  | ok ts =>
    unfold checked at h
    split at h <;> try contradiction
    obtain ⟨k,b,w,widths⟩ := ordered _ _ _ _ h
    exact ⟨k,b,w,widths,weighted a p c ts,loop a p c ts _⟩
  | error e =>
    apply Bool.eq_false_iff.mpr
    intro yes
    obtain ⟨len,pairs⟩ := (Overlap.accepted_iff _ _ _).mp yes
    simp only [List.length_map] at len
    induction ks generalizing bs ws e with
    | nil =>
      cases bs <;> cases ws <;> simp_all [Overlap.compatible,checked,collect]
    | cons k ks ih =>
      cases bs with
      | nil => cases k <;> simp [Overlap.compatible] at pairs
      | cons b bs =>
        cases ws with
        | nil => simp at len
        | cons w ws =>
          cases k <;> cases b <;> simp [Overlap.compatible] at pairs
          have lengths : ks.length = bs.length := by
            have full := yes
            simp [Overlap.pyAccept] at full
            grind
          simp only [List.length_cons, Nat.succ.injEq] at len
          simp [checked, ← lengths, len, collect, pairs.1] at h
          cases rest : collect ks bs ws <;> rw [rest] at h
          · rename_i reason
            exact ih bs ws reason (by simp [checked,← lengths,len,rest])
              ((Overlap.accepted_iff _ _ _).mpr ⟨by simpa using len,pairs.2⟩) pairs.2 len
          · contradiction

#print axioms submitted

-- A subsequent evaluation publishes independently of a surviving old child.
-- Derive the copy and view data from the receiver selected by the actual return.
theorem published_input (prior : Ledger Rows) (old : Nat → Option Nat)
    (token child copy : Nat) (select : Nat → Nat) (storage : Nat → Rows)
    (box : Rows → Except E Nat) (wrap : Nat → Except E Unit) (raw : Except E Rows)
    (fresh : prior.leases token = none)
    (allocated : ∀ payload who, box payload = .ok who → old who = none)
    (stored : ∀ payload who, box payload = .ok who → storage who = payload)
    (a : Adapter G C E) (p : Precision) (c : Check E) (n : Nat) (gates : List G)
    (edits : List Rows) (nextToken : Nat) :
    let ret := sourceReturnedNative box wrap raw
    let registry := registerNative old prior.published.length ret
    let s := deliveredPublication prior token raw ret
    match ret with
    | .error _ => s = prior ∧ registry = old
    | .ok owner => s.leases child = none → owner ≠ copy →
      let receipt := (exports storage owner copy).1
      let view := (exports storage owner copy).2
      let after := s.update (.derive token child select : Event Rows Unit)
        |>.update (.release token : Event Rows Unit)
      let next := vector a p c ⟨n,gates,receipt.2.rows⟩
      let written := edits.foldl (fun mem xs => PublicHostNumbers.edit mem receipt.1 xs)
        (PublicHostNumbers.edit storage receipt.1 receipt.2.rows)
      registry view.2 = some prior.published.length ∧ raw = .ok receipt.2.rows ∧
        written owner = receipt.2.rows ∧ ∀ i,
        read (fun xs j => xs[j]?) (after.update (.publish nextToken next)) child i =
          (receipt.2.rows[select i]?).map (fun x => ⟨prior.published.length,.readOnly,x⟩) := by
  intro ret registry s
  cases delivery : ret with
  | error e => exact delivery_failure_unpublished prior token old raw box wrap e delivery
  | ok owner =>
    intro free apart receipt view after next written
    have source : raw = .ok (storage owner) := by
      unfold ret sourceReturnedNative at delivery
      cases raw with
      | error => contradiction
      | ok xs =>
        simp only [Bind.bind,Except.bind,Pure.pure,Except.pure] at delivery
        cases h : box xs <;> rw [h] at delivery
        · contradiction
        rename_i t
        dsimp only at delivery
        cases w : wrap t <;> rw [w] at delivery
        · contradiction
        cases delivery; exact congrArg Except.ok (stored xs owner h).symm
    have linked := fun i => copy_and_view prior old token child select storage box wrap raw owner
      copy fresh allocated delivery (fun xs eq => Except.ok.inj (source.symm.trans eq))
      free apart edits i nextToken next
    obtain ⟨_,_,_,_,_,gen,_,_,keep,_⟩ := linked 0
    exact ⟨gen,source,keep,fun i => (linked i).2.2.2.2.2.2.2.2.2⟩

#print axioms published_input
#print axioms weighted
end DistributionOverlap
