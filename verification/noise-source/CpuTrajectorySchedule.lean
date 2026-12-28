import Control
import CpuTrajectory

/-! Compose the freshly lowered CPU scheduler with the independent Gate/Kraus
run. Only reached callbacks may need local arithmetic and delivered draws.
On success the final lane radius and remaining draws are conclusions. On
failure a checked scheduler reports the first reached typed error, not a
rolled-back scratch area or a resurrected terminal sample. -/
namespace CpuTrajectorySchedule

open Aeneas Aeneas.Std Noise.simulator.density
open TrajectorySpec

variable {F G A E S : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
variable {n : Nat}

def drawsUsed {F : Type} : List (Operation n F) → Nat
  | [] => 0
  | .inl _ :: rest => drawsUsed rest
  | .inr _ :: rest => drawsUsed rest + 1

omit [IsStrictOrderedRing F] in
theorem independent_cursor {operations : List (Operation n F)} {a b : List F × State n F}
    (model : Run operations a b) : b.1 = a.1.drop (drawsUsed operations) := by
  induction model with
  | done _ => rfl
  | next step rest ih =>
    rw [ih]
    cases step with
    | gate _ _ _ => rfl
    | channel _ _ _ _ _ _ _ _ _ => simp [drawsUsed]

def coupled (read : S → State n F) (tape : S → List F)
    (δ : F) (s : S) (reference : List F × State n F) : Prop :=
  tape s = reference.1 ∧ ∀ i, TrajectoryNormalizationBound.close δ (read s i) (reference.2 i)

-- The next tolerance is computed from the incoming one, not supplied at
-- the end of the shot. At a concrete site, for example, it can be
-- r(e)+a(e)*δ, with a(e) the same coefficient row scale as action_row.
abbrev Radius (F G A : Type) := (G ⊕ A) → F → F

def accumulated (advance : Radius F G A) (δ : F) (trace : List (G ⊕ A)) : F :=
  trace.foldl (fun bound event => advance event bound) δ

-- On a reached successful callback, justify the exact independent
-- Gate/Kraus step and its local lane/cursor enclosure. In particular an
-- ideal operation is not defined to mirror the actual recorded output.
def LocalStep (decode : G ⊕ A → Operation n F)
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (read : S → State n F) (tape : S → List F) (advance : Radius F G A)
    (event : G ⊕ A) : Prop :=
  ∀ before (reference : List F × State n F) δ after,
    coupled read tape δ before reference →
    op before (Schedule.event event) = (.Ok (),after) →
    ∃ next, Step (decode event) reference next ∧ coupled read tape (advance event δ) after next

omit [IsStrictOrderedRing F] in
theorem visit_success (decode : G ⊕ A → Operation n F)
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (read : S → State n F) (tape : S → List F) (advance : Radius F G A)
    (trace : List (G ⊕ A)) (start finish : S) (refStart : List F × State n F) (δ : F)
    (coupling : coupled read tape δ start refStart)
    (stepsBound : ∀ event ∈ trace, LocalStep decode op read tape advance event)
    (visited : Schedule.visit op start trace = (.Ok (),finish)) :
    ∃ refFinish, Run (trace.map decode) refStart refFinish ∧
      coupled read tape (accumulated advance δ trace) finish refFinish := by
  induction trace generalizing start refStart δ with
  | nil =>
    have same : start = finish := congrArg Prod.snd visited
    subst finish
    exact ⟨refStart,.done _,coupling⟩
  | cons event tail ih =>
    rcases h : op start (Schedule.event event) with ⟨result,middle⟩
    cases result with
    | Err e => simp [Schedule.visit,h] at visited
    | Ok u =>
      cases u
      have step := stepsBound event (by simp)
      obtain ⟨refMid,one,mid⟩ := step start refStart δ middle coupling h
      have tailLocal := fun event' he => stepsBound event' (List.mem_cons_of_mem _ he)
      have tailVisited : Schedule.visit op middle tail = (.Ok (),finish) := by
        simpa [Schedule.visit,h] using visited
      obtain ⟨refFinish,rest,final⟩ := ih middle refMid (advance event δ) mid tailLocal tailVisited
      exact ⟨refFinish,.next one rest,final⟩

theorem visit_error_ignores_tail (op : S → Scheduled G A → core.result.Result Unit E × S)
    (front : List (G ⊕ A)) (event : G ⊕ A) (start before after : S) (err : E)
    (reached : Schedule.visit op start front = (.Ok (),before))
    (failed : op before (Schedule.event event) = (.Err err,after)) :
    ∀ pending, Schedule.visit op start (front ++ event :: pending) = (.Err err,after) := by
  induction front generalizing start with
  | nil =>
    have same : start = before := congrArg Prod.snd reached
    subst start
    intro pending
    simp [Schedule.visit,failed]
  | cons e front ih =>
    rcases cb : op start (Schedule.event e) with ⟨r,s⟩
    cases r with
    | Err e => simp [Schedule.visit,cb] at reached
    | Ok u =>
      cases u
      have tail : Schedule.visit op s front = (.Ok (),before) := by simpa [Schedule.visit,cb] using reached
      intro pending
      simpa [Schedule.visit,cb] using ih s tail pending

-- The two outputs of the source schedule remain distinct. A failed
-- callback may have modified scratch or drawn; neither is a returned key.
def ResultPost (decode : G ⊕ A → Operation n F) (read : S → State n F) (tape : S → List F)
    (advance : Radius F G A) (trace : List (G ⊕ A))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (start : S) (refStart : List F × State n F) (δ : F)
    (out : core.result.Result Unit E × S) : Prop :=
  match out.1 with
  | .Ok () => ∃ refFinish,
      Run (trace.map decode) refStart refFinish ∧
      coupled read tape (accumulated advance δ trace) out.2 refFinish ∧
      tape out.2 = refStart.1.drop (drawsUsed (trace.map decode))
  | .Err err => StopsAt op start out.2 err trace

-- The real Rust loop is the freshly lowered try_schedule. The caller
-- supplies independently admitted placement and one local callback
-- contract for reached executions, not a hypothesis about final state.
omit [IsStrictOrderedRing F] in
theorem actual_schedule {B : Type}
    (readBoundary : core.ops.function.Fn B A Usize)
    (callback : core.ops.function.FnMut S (Scheduled G A) (core.result.Result Unit E))
    (k : A → Usize) (boundary : B) (bound : ∀ a, readBoundary.call boundary a = .ok (k a))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (leaf : ∀ s x, callback.call_mut s x = .ok (op s x))
    (gates : Slice G) (apps : Slice A) (start : S)
    (trailing : List A) (placement : List (Schedule.GateStep G A))
    (hg : gates.val = Schedule.native placement)
    (ha : apps.val.map (fun a => ((k a).val,a)) = Schedule.plan 0 trailing placement)
    (decode : G ⊕ A → Operation n F)
    (read : S → State n F) (tape : S → List F) (advance : Radius F G A)
    (refStart : List F × State n F) (δ : F)
    (init : coupled read tape δ start refStart)
    (stepsBound : ∀ e ∈ Schedule.source trailing placement, LocalStep decode op read tape advance e) :
    let trace := Schedule.source trailing placement
    try_schedule readBoundary callback gates apps boundary start ⦃ out =>
      ResultPost decode read tape advance trace op start refStart δ out ⦄ := by
  let trace := Schedule.source trailing placement
  have replay := Schedule.replay readBoundary callback k boundary bound op leaf
    gates apps start trailing placement hg ha
  apply WP.spec_mono replay
  intro out actual
  rw [actual]
  rcases found : Schedule.visit op start trace with ⟨tag, endState⟩
  cases tag with
  | Err e => exact visit_error op trace start endState e found
  | Ok trivial =>
    cases trivial
    obtain ⟨refFinish,path,closed⟩ :=
      visit_success decode op read tape advance trace start endState refStart δ init stepsBound found
    exact ⟨refFinish,path,closed,closed.1.trans (independent_cursor path)⟩

-- Reconcile the generated scheduler's successful result with the
-- independent run, so the terminal proof receives a derived radius and
-- the actual next delivered draw. No terminal key/cell bound is supplied
-- by a global schedule callback.
theorem terminal_from_schedule {S E G A : Type}
    (decode : G ⊕ A → Operation n F) (read : S → State n F) (tape : S → List F)
    (advance : Radius F G A) (trace : List (G ⊕ A))
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (start actual : S) (initial ideal : State n F) (draws : List F) (δ : F)
    (draw : F) (j : Fin n)
    (post : ResultPost decode read tape advance trace op start (draws,initial) δ (.Ok (),actual))
    (reference : Run (trace.map decode) (draws,initial) ([draw],ideal))
    (picked : TrajectorySpec.terminal ideal draw j)
    (delivered : S → F) (next : ∀ d rest, tape actual = d::rest → delivered actual = d)
    (prob : Fin n → F) (mag leafError subError sumRound mulRound : F)
    (fits : ∀ i, |(ideal i).1| ≤ mag ∧ |(ideal i).2| ≤ mag)
    (roundLeaf : ∀ i, |prob i-born (read actual) i| ≤ leafError)
    (leafNonneg : 0 ≤ CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError)
    (subNonneg : 0 ≤ subError)
    (finite : F → Bool) (sum : List F → F) (mul sub : F → F → F)
    (invalidLeaf invalidRoot noPositive overflow : E)
    (allValid : ∀ i, finite (prob i) = true ∧ 0 ≤ prob i)
    (totalValid : let total := sum (List.ofFn prob); finite total = true ∧ 0 < total)
    (sumLocal : let a := List.ofFn prob; |sum a-a.sum| ≤ sumRound)
    (startLocal : let total := sum (List.ofFn prob); |mul draw total-draw*total| ≤ mulRound)
    (width : n ≤ 2^64)
    (checks : ∀ i ≤ j.val, let a := List.ofFn prob
      TrajectoryChoiceRefinement.checkedUpdates .cuda sub subError (mul draw (sum a)) (a.take i))
    (leftMargin : let ws := List.ofFn (born ideal)
      let w := CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError
      (ws.take j.val).sum + (CpuTrajectory.thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) ≤ draw*ws.sum)
    (rightMargin : let ws := List.ofFn (born ideal)
      let w := CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError
      draw*ws.sum + (CpuTrajectory.thresholdRadius n w sumRound mulRound+((j.val : F)+1)*(w+subError)) <
        (ws.take (j.val+1)).sum)
    (positiveMass : CpuTrajectory.leafRadius (accumulated advance δ trace) mag leafError < born ideal j) :
    NativeCpuTrajectory.terminal finite (fun p => decide (0 ≤ p)) (fun p => decide (0 < p))
      mul sub (fun a b => decide (a < b)) (fun a b => decide (a ≤ b)) sum
      invalidLeaf invalidRoot noPositive overflow (delivered actual) (List.ofFn prob) = .ok j.val := by
  obtain ⟨refFinish, independentRun, close, _⟩ := post
  have same : refFinish = ([draw],ideal) := run_deterministic independentRun reference
  rw [same] at close
  rw [next draw [] close.1]
  exact CpuTrajectory.terminal_key (read actual) ideal prob (accumulated advance δ trace)
    mag leafError subError sumRound mulRound close.2 fits roundLeaf leafNonneg subNonneg draw j picked
    finite sum mul sub invalidLeaf invalidRoot noPositive overflow allValid totalValid sumLocal startLocal
    width checks leftMargin rightMargin positiveMass

-- At the Src shot seam, a failed schedule exposes only its error. This
-- claim is about the public result, not mutation of the internal state.
def scheduledResult {S E : Type} : core.result.Result Unit E × S → Except E S
  | (.Ok (),state) => .ok state
  | (.Err e,_) => .error e

theorem no_terminal_after_error
    (op : S → Scheduled G A → core.result.Result Unit E × S)
    (trace : List (G ⊕ A)) (start after : S) (err : E) (past : StopsAt op start after err trace)
    (terminal : S → Except E Nat) :
    NativeCpuTrajectory.shot (fun state => scheduledResult (Schedule.visit op state trace))
      terminal (.ok start) = .error err := by
  obtain ⟨front,event,pending,before,rfl,reached,failed⟩ := past
  simp [NativeCpuTrajectory.shot,visit_error_ignores_tail op front event start before after err reached failed,
    scheduledResult,Bind.bind,Except.bind]

#print axioms terminal_from_schedule
#print axioms no_terminal_after_error

#print axioms actual_schedule

#print axioms independent_cursor
#print axioms visit_success
#print axioms visit_error
#print axioms visit_error_ignores_tail

end CpuTrajectorySchedule
