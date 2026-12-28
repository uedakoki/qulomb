namespace DeviceReturn
open CpuContinuation CpuReturnReentry HostSnapshot CircuitOrderSpec CircuitCall
open AcceptedBranches (castPair erase producer)
open PublicReentry (Adapter evaluate)

-- Until the first block the exact invocation words are required. After it,
-- the gate owner supplies the appropriate relation for the consumed prefix.
def atIndex (rel : List G → Rows → Nat → Amp → Prop) (gs : List G)
    (t : Rows) (i : Nat) (a : Amp) :=
  match gs with
  | [] => t[i]? = some a
  | _ :: _ => rel gs t i a

-- Borrow projection

def split (p : Precision) (v : Rows) := borrowed p (v.foldl AcceptedBranches.push ([], []))

theorem initial (p : Precision) (rel : List G → Rows → Nat → Amp → Prop) (v : Rows) :
    observed v.length (atIndex rel) [] (split p v) v := by
  cases p <;> simp [observed, split, borrowed, AcceptedBranches.split_exact, atIndex]

#print axioms initial

-- The wrapper receives the very handle returned for these rows.
def intoState (box : Rows → Except F Nat) (wrap : Nat → Except F Unit)
    (raw : Except F Rows) :=
  (HostStateNumbers.sourceReturnedNative box wrap raw).bind fun _ => raw

-- Independent order after a complete host result. Neither external
-- constructor can substitute another payload for the requested one.
def expose (a : Adapter H (List G) F) (n : Nat) (p : Precision) (c : Check F)
    (reuse : Bool) (raw : Rows) : Except F Rows :=
  match (if reuse then checkedReturn p c raw else .ok raw) with
  | .error e => .error e
  | .ok words =>
    let y := widenRows p words
    match a.asArray y with
    | .error e => .error e
    | .ok _ => match a.construct n y with
      | .error e => .error e
      | .ok _ => .ok y

theorem public_call {Key P D G E F H : Type} [DecidableEq Key]
    (a : Adapter H (List G) F) (g : H) (gs : List H) (program : List G)
    (n bits : Nat) (rn : Rat → Rat) (p : Precision) (c : Check F)
    (prior : Rows) (old : AcceptedBranches.Vector p) (reuse : Bool)
    (ports : AcceptedBranches.Ports F) (reject : AcceptedBranches.Failure F → F)
    (pre : Stage → Except E Unit) (key : Key)
    (build : Unit → Except E P) (steps : List D) (check : P → Rows → D → Except E Unit)
    (policy : P → G → PlanModel.Family) (payload : P → CpuRaw.Payload)
    (dispatch : P → Rows → AcceptedBranches.Planes → PlanModel.Block G →
      Except E AcceptedBranches.Planes)
    (gate : Rows → G → Except E Rows) (rel : List G → Rows → Nat → Amp → Prop)
    (reserve : Nat → Except E Unit) (translate : E → F)
    (box : Rows → Except F Nat) (wrap : Nat → Except F Unit)
    (previous : checkedReturn p (producer rn bits n p c) prior = .ok (erase old))
    (converted : a.convert (g :: gs) = .ok program)
    (copied : a.copy p (widenRows p (erase old)) = .ok ())
    (ready : a.simulator p = .ok ())
    (blocks : AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) = .ok () →
      ∀ plan, admission sourceAdmission pre = .ok () →
      (cached none key build).2 = .ok plan →
      executeChecked (fun _ d => check plan (erase old) d) steps () = .ok () →
      payload plan ≠ .empty ∧
      ∀ left b right, route (policy plan) program (payload plan) = left ++ b :: right →
        ∀ s t, observed (2^n) (atIndex rel) (left.flatMap PlanModel.Block.payload) s t →
          Outcome (observed (2^n) (atIndex rel) (left.flatMap PlanModel.Block.payload ++ b.payload))
            (dispatch plan (erase old) s b) (executeChecked gate b.payload t)) :
    let run := fun ops input =>
      ((AcceptedBranches.request rn ports bits n p (AcceptedBranches.prec p) input).mapError reject).bind
        fun planes => DeviceResources.publish pre none key build input steps check
          (fun plan x => executeChecked (dispatch plan x)
            (route (policy plan) ops (payload plan)) (borrowed p planes)) reserve (width p) translate
    let current := erase old
    let result := evaluate { a with run := fun ops x => intoState box wrap (run ops x) } n p (producer rn bits n p c) (g :: gs)
      (widenRows p current) reuse
    let expected := (admission sourceAdmission pre).bind fun _ =>
      (cached none key build).2.bind fun plan =>
        (executeChecked (fun _ d => check plan current d) steps ()).bind fun _ =>
          (executeChecked gate program current).bind fun t =>
            (reserve (2^n * width p)).map fun _ => t
    match AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
    | .error e =>
      AcceptedBranches.request rn ports bits n p (AcceptedBranches.prec p) current = .error e ∧
      run program current = .error (reject e) ∧ result = .error (reject e)
    | .ok _ => match expected with
      | .error e => result = .error (translate e)
      | .ok t => ∃ raw : Rows, raw.length = 2^n ∧
          (∀ i, i < 2^n → ∃ z, raw[i]? = some z ∧ atIndex rel program t i z) ∧
          run program current = .ok raw ∧
          result = match box raw with
            | .error e => .error e
            | .ok owner => match wrap owner with
              | .error e => .error e
              | .ok _ => expose a n p (producer rn bits n p c) reuse raw := by
  intro run current result expected
  have ok := AcceptedBranches.accepted _ _ _ _ previous
  simp only [producer, decide_eq_true_eq] at ok
  have len : current.length = 2^n := by
    by_contra bad
    have valid := ok.2
    simp [AcceptedBranches.validate, InitialStateHandoff.validateInput] at valid
    exact bad (by grind)
  have eq : result = (intoState box wrap (run program current)).bind (expose a n p (producer rn bits n p c) reuse) := by
    unfold result evaluate
    simp only [converted, copied, ready, Bind.bind, Except.bind, current, AcceptedBranches.copied]
    cases intoState box wrap (run program (erase old)) with
    | error => cases reuse <;> rfl
    | ok raw =>
      cases reuse <;> simp only [expose, PublicReentry.deliver, CpuContinuation.finish, Bool.false_eq_true,
        ite_false, ite_true, Except.bind, Except.map, Pure.pure, Except.pure] <;> grind
  rw [eq]
  have prepared : AcceptedBranches.request rn ports bits n p (AcceptedBranches.prec p) current =
      (AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n)).map
        (fun _ => current.foldl AcceptedBranches.push ([],[])) := by
    simp only [AcceptedBranches.request, ok.1, show AcceptedBranches.validate rn p n current = .accepted from ok.2,
      ite_true, len]
  cases allocated : AcceptedBranches.allocate ports (AcceptedBranches.prec p) bits (2^n) with
  | error e =>
    have refused : run program current = .error (reject e) := by
      unfold run
      rw [prepared, allocated]
      rfl
    rw [refused]
    rw [prepared, allocated]
    exact ⟨rfl,rfl,rfl⟩
  | ok =>
    have start := initial p rel current
    rw [len] at start
    have link := (device_call pre none key build current steps check policy payload program
        (split p) id dispatch gate (2^n) (width p) (atIndex rel) reserve translate (by
          intro plan ha hc hs
          obtain ⟨live,law⟩ := blocks allocated plan ha hc hs
          exact ⟨live,start,law⟩)).1
    have assoc {A B C : Type} (x : Except E A) (f : A → Except E B) (h : B → Except E C) :
        (x.bind f).bind h = x.bind (fun y => (f y).bind h) := by cases x <;> rfl
    simp only [assoc, id] at link
    have same : run program current = DeviceResources.publish pre none key build current steps check
        (fun plan x => executeChecked (dispatch plan x)
          (route (policy plan) program (payload plan)) (split p x)) reserve (width p) translate := by
      unfold run
      rw [prepared, allocated]
      rfl
    rw [← same] at link
    change Outcome _ _ (expected.mapError translate) at link
    generalize run program current = actual at link ⊢
    cases he : expected <;> rw [he] at link <;> simp only [Except.mapError] at link <;> cases link
    · rfl
    · rename_i h
      refine ⟨_,h.1,h.2,rfl,?_⟩
      simp only [intoState, HostStateNumbers.sourceReturnedNative, Bind.bind, Except.bind,
        Pure.pure, Except.pure]
      grind

#print axioms public_call
end DeviceReturn
