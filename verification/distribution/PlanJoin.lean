namespace DistributionPlan
open HostSnapshot DeviceResources
variable {A E I K P S X : Type}

-- One immutable circuit owns the cache. The key includes static choices;
-- mutable input planes, admission outcomes and transfers belong to each call.
structure Request (K I P E X : Type) where
  key : K
  current : I
  pre : Stage → Except E Unit
  allocate : Unit → Except E Unit
  execute : P → I → Except E X

variable [DecidableEq K]

def installed (make : K → P) (last : Option K) : Slot K P :=
  last.map fun key => (key, make key)

def call (make : K → P) (old : Slot K P) (q : Request K I P E X) :=
  HostSnapshot.invoke q.pre old q.key (fun _ => (q.allocate ()).map fun _ => make q.key)
    q.current q.execute

-- The specification keeps only the last admitted, successfully built key.
-- Failure after construction does not roll the cache back.
def next (make : K → P) (last : Option K) (q : Request K I P E X) :
    Option K × Except E X :=
  match admission sourceAdmission q.pre with
  | .error e => (last,.error e)
  | .ok () =>
    let ready := if last = some q.key then Except.ok () else q.allocate ()
    match ready with
    | .error e => (last,.error e)
    | .ok () => (some q.key,q.execute (make q.key) q.current)

theorem current_call (make : K → P) (last : Option K) (q : Request K I P E X) :
    call make (installed make last) q =
      ((installed make) (next make last q).1,(next make last q).2) := by
  unfold call HostSnapshot.invoke next
  cases admission sourceAdmission q.pre with
  | error => rfl
  | ok =>
    cases last with
    | none => cases q.allocate () <;> simp [installed,cached,Except.map]
    | some key =>
      by_cases h : key = q.key
      · subst key; simp [installed,cached]
      · cases q.allocate () <;>
          simp [installed,cached,h,Except.map,sourceClearsBeforeBuild]

-- Continue after a failed public call. A client may catch any exception
-- and submit the next request with different planes or a different key.
def history (step : A → I → A × X) (s : A) : List I → A × List X
  | [] => (s,[])
  | q::rest =>
    let result := step s q
    let tail := history step result.1 rest
    (tail.1,result.2::tail.2)

theorem position (step : A → I → A × X) (s : A) (prior tail : List I) (q : I) :
    (history step s (prior ++ q::tail)).2[prior.length]? =
      some (step (history step s prior).1 q).2 := by
  induction prior generalizing s with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append,history,List.length_cons,List.getElem?_cons_succ,ih]

theorem sequence (make : K → P) (last : Option K) (qs : List (Request K I P E X)) :
    history (call make) (installed make last) qs =
      let spec := history (next make) last qs
      (installed make spec.1,spec.2) := by
  induction qs generalizing last with
  | nil => rfl
  | cons q qs ih => simp only [history,current_call,ih]

theorem loaded {Inputs Image ABI : Type}
    [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    (e : Distribution.Evidence Inputs Image ABI) (joined : Distribution.joinCheck e = true)
    (make : Image → ABI → K → P) (project : Image → ABI → A → Request K I P E X)
    (requests : List A) :
    history (call (make e.loaded e.runtime)) none (requests.map (project e.loaded e.runtime)) =
      let spec := history (next (make e.emitted e.target)) none
        (requests.map (project e.emitted e.target))
      (installed (make e.emitted e.target) spec.1,spec.2) := by
  obtain ⟨_,pack,load,tag,abi⟩ := (Distribution.join_iff e).mp joined
  rw [← load,← pack,← abi,← tag]
  exact sequence _ none _

-- The first refusal retains the entire typed error and the committed cache.
theorem stopped (pre : Stage → Except E Unit) (old done : Slot K P)
    (key : K) (build : Unit → Except E P) (current : I) (plan : P)
    (front tail : List S) (bad : S) (check : P → I → S → Except E Unit)
    (run : P → I → Except E A) (publish : A → Except E X) (e : E)
    (valid : admission sourceAdmission pre = .ok ())
    (ready : cached old key build = (done, .ok plan))
    (prior : ∀ s ∈ front, check plan current s = .ok ())
    (failed : check plan current bad = .error e) :
    let result := HostSnapshot.invoke pre old key build current
      (dispatch (front ++ bad :: tail) check run)
    (result.1, result.2.bind publish) = (done, .error e) := by
  simp only [first_refusal pre old done key build plan current front tail bad check run
    e valid ready prior failed]
  rfl

-- Recover the first rejected resource from the execution order. The submitted
-- plan is the value actually returned by the cache, even on a miss.
theorem routed (pre : Stage → Except E Unit) (old : Slot K P)
    (key : K) (build : Unit → Except E P) (current : I) (steps : List S)
    (check : P → I → S → Except E Unit) (run : P → I → Except E A)
    (publish : A → Except E X) :
    let actual := HostSnapshot.invoke pre old key build current (dispatch steps check run)
    let out := (actual.1,actual.2.bind publish)
    match admission sourceAdmission pre with
    | .error e => out = (old,.error e)
    | .ok _ =>
      let chosen := cached old key build
      match chosen.2 with
      | .error e => out = (chosen.1,.error e)
      | .ok plan =>
        ((∀ x ∈ steps, check plan current x = .ok ()) ∧
          out = (chosen.1,(run plan current).bind publish)) ∨
        ∃ front bad tail e, steps = front ++ bad :: tail ∧
          (∀ x ∈ front, check plan current x = .ok ()) ∧ check plan current bad = .error e ∧
          out = (chosen.1,.error e) := by
  simp only [HostSnapshot.invoke]
  cases admission sourceAdmission pre with
  | error => rfl
  | ok =>
    cases cached old key build with
    | mk done reply =>
      cases reply with
      | error => rfl
      | ok plan =>
        have first (xs : List S) :
            (∀ x ∈ xs, check plan current x = .ok ()) ∨
            ∃ front bad tail e, xs = front ++ bad :: tail ∧
              (∀ x ∈ front, check plan current x = .ok ()) ∧ check plan current bad = .error e := by
          induction xs with
          | nil => exact .inl (by simp)
          | cons x xs ih =>
            cases hx : check plan current x with
            | error e => exact .inr ⟨[],x,xs,e,rfl,by simp,hx⟩
            | ok =>
              rcases ih with good | ⟨front,bad,tail,e,split,prior,err⟩
              · exact .inl (by simp [hx]; exact good)
              · exact .inr ⟨x::front,bad,tail,e,by simp [split],by simp [hx]; exact prior,err⟩
        rcases first steps with good | ⟨front,bad,tail,e,split,prior,err⟩
        · exact .inl ⟨good, by simp [dispatch,copies_preserve_order _ (fun _ => ()) steps good]⟩
        · exact .inr ⟨front,bad,tail,e,split,prior,err,by
            simp [dispatch,split,copies_fail_first _ front tail (fun _ => ()) bad e err prior,
              Except.bind]⟩

#print axioms routed
#print axioms current_call
#print axioms sequence
#print axioms loaded
#print axioms stopped
end DistributionPlan
