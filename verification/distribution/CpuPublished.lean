import CpuClosure
import CpuImage

namespace DistributionImage
open Aeneas Aeneas.Std CpuWrites CpuPlannedOutcome CpuGateBoundary
open GateLoop.simulator.cpu.sequence
variable {n : Nat} {E F : Type}

def publication (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (run : Except E (State n)) :=
  match run with
  | .error e => Except.error (translate e)
  | .ok x => ((host (2^n * width)).mapError translate).map
      (fun _ => (banks x).1.zip (banks x).2)

def readBack (actual : Option (Closure.Returned E)) : Option (Except E (State n)) :=
  actual.map fun v => outcome (v.1, readPlane v.2)

def Connected (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (actual : Option (Closure.Returned E)) (run : Except E (State n))
    (raw : core.result.Result Unit E × State n) : Prop :=
  Closure.sameCall host width translate actual raw ∧
  readBack actual = some run ∧
  actual.map (Closure.published host width translate) = some (publication host width translate run) ∧
  ∀ rows, publication host width translate run = .ok rows → ∀ i : CpuMixedSchedule.Cell n,
    ∃ amp, rows[i.1.val]? = some amp ∧ (if i.2 then amp.2 else amp.1) = raw.2 i

-- Keep the complete original postcondition (including its conditional
-- numerical bounds). A host allocation is reached only after execution.
theorem attach {m : Result (core.result.Result Unit E × State n)}
    {run : Except E (State n)} {rest : core.result.Result Unit E × State n → Prop}
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    {actual : Option (Closure.Returned E)}
    (borrow : WP.spec m (Closure.sameCall host width translate actual))
    (h : WP.spec m (fun raw => executePlanTail raw = run ∧ rest raw)) :
    WP.spec m (fun raw =>
      executePlanTail raw = run ∧ rest raw ∧ Connected host width translate actual run raw ∧
      publicResult planes host width translate (executePlanTail raw) =
        publication host width translate run) := by
  apply WP.spec_mono (WP.spec_and h borrow)
  rintro raw ⟨⟨eq,more⟩,same⟩
  have pub : publicResult planes host width translate (executePlanTail raw) =
      publication host width translate run := by
    rw [eq,observe_public_result]
    unfold publication
    cases run with
    | error => rfl
    | ok x => simp only [planes,List.length_ofFn]; rfl
  have visible := same.2.trans (congrArg some pub)
  refine ⟨eq,more,⟨same,?_,visible,?_⟩,pub⟩
  · rw [← eq,tail_matches_contract,same.1]
    simp only [readBack,Option.map_some,Closure.split,observe]
  · intro rows ok
    exact same.coordinate rows (visible.trans (congrArg some ok))

-- Inferred proof types retain the upstream bounds without restating them.
set_option linter.defProp false in
def direct (ctx : Context E) (mismatch : E) (gs : Slice (Operand n)) (v : Fin (2^n) → Rat × Rat)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :=
  attach (run := execute (fun x g => outcome (Operand.effect ctx false x g)) gs.val v)
    host width translate
    (by
      have h := Closure.direct_call ctx mismatch (planes (input v))
        (by simp [planes]) (by simp [planes]) gs host width translate
      rw [observe] at h
      exact h)
    (Operand.published ctx gs (input v) host width translate)

private theorem attachPlan {A B C D : Prop} {X : Type} {emit flat : X → Prop}
    {m : Result (core.result.Result Unit E × State n)} {run : Except E (State n)}
    {rest : X → core.result.Result Unit E × State n → Prop}
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    {actual : Option (Closure.Returned E)}
    (borrow : D → WP.spec m (Closure.sameCall host width translate actual))
    (h : A → B → C → D → ∃ xs, emit xs ∧ flat xs ∧
      WP.spec m (fun raw => executePlanTail raw = run ∧ rest xs raw)) :
    A → B → C → D → ∃ xs, emit xs ∧ flat xs ∧ WP.spec m (fun raw =>
      executePlanTail raw = run ∧ rest xs raw ∧ Connected host width translate actual run raw ∧
      publicResult planes host width translate (executePlanTail raw) =
        publication host width translate run) := by
  intro a b c d
  obtain ⟨xs,e,f,driver⟩ := h a b c d
  exact ⟨xs,e,f,attach host width translate (borrow d) driver⟩

set_option linter.defProp false in
open CpuWrites.Operand in
def plannedCall (ctx : Context E) (mismatch : E) {K : Type} [DecidableEq K]
    (policy : Operand n → PlanModel.Family) (original : Slice (Operand n))
    (max slots : Nat) (overflow nonMatrix missing : E) (outer inner : Nat → Except E Unit)
    (round : Rat → Rat) (storage : List (Op n) → Except E Unit)
    (owner : alloc.vec.Vec (Op n)) (built : Except E (alloc.vec.Vec (Op n)))
    (key : K) (old : HostSnapshot.Slot K (alloc.vec.Vec (Op n)))
    (miss : ∀ cached, old ≠ some (key,cached))
    (admit : State n → HostSnapshot.Stage → Except E Unit) (prior : State n)
    (v : Fin (2^n) → Rat × Rat)
    (cold : HostSnapshot.admission HostSnapshot.sourceAdmission (admit prior) = .ok ())
    (warm : HostSnapshot.admission HostSnapshot.sourceAdmission (admit (input v)) = .ok ())
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (budget : State n → Op n → Rat) :=
  attachPlan (run := execute (fun x g => outcome (Operand.planned ctx x g)) owner.val v)
    host width translate (fun valid => by
      have h := Closure.plan_call ctx mismatch original (planes (input v))
        (by simp [planes]) (by simp [planes]) (alloc.vec.Vec.deref owner)
        (by rw [show (alloc.vec.Vec.deref owner).val = owner.val from
                  Slice.from_val owner.val owner.property]; exact valid) host width translate
      rw [observe] at h
      exact h)
    (Operand.plan_public ctx policy original.val max slots overflow
    nonMatrix missing outer inner round storage owner built key old miss admit prior (input v)
    cold warm host width translate budget)

#print axioms direct
#print axioms plannedCall
end DistributionImage
