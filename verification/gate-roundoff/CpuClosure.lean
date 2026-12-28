import CpuWriteSequence

namespace CpuWrites.Closure
open Aeneas Aeneas.Std GateLoop.simulator.cpu.sequence CpuMixedSchedule CpuPlannedOutcome Operand

abbrev Parts := List Rat × List Rat
abbrev Returned (E : Type) := core.result.Result Unit E × Parts

variable {n : Nat} {E F : Type} (ctx : Context E)

def split (v : core.result.Result Unit E × State n) : Returned E := (v.1,planes v.2)

def raw (s : Parts) (g : Operand n) := some (split (gate ctx false (readPlane s) g))

-- None marks an impossible lowering arm, not a successful no-op or a CoreError.
def operation (s : Parts) (op : Op n) : Option (Returned E) :=
  let x := readPlane (n := n) s
  match select ctx.precision (CpuLoweringExecution.tag op),op with
  | .gate,.barrier b => match b.payload with
    | [g] => some (split (gate ctx true x g))
    | _ => none
  | .gate,.original g => some (split (gate ctx true x g))
  | .pair,.packed t m => some (.Ok (), planes (pairOutput ctx.precision ctx.fmt t m x))
  | .diagonal,.diagonal gs => some (.Ok (),planes ((diagonalLoop (wide ctx.precision)
      ctx.fmt (factors ctx gs) gs.length x (List.finRange (2^n))).getD x))
  | _,_ => none

theorem operation_eq (x : State n) (op : Op n) (h : valid ctx op) :
    operation ctx (planes x) op = some (split (planned ctx x op)) := by
  unfold operation planned
  rw [observe,selected]
  cases op with
  | packed t m =>
    have p : ctx.precision = .f32 := h
    simp only [CpuLoweringExecution.tag,p,CpuRaw.sourceLeaf,leaf,split]
  | original g =>
    obtain ⟨p,_⟩ := h
    simp only [CpuLoweringExecution.tag,p,CpuRaw.sourceLeaf,leaf,gate_eq]
  | diagonal gs =>
    have sel : CpuRaw.sourceLeaf ctx.precision .diagonal = .diagonal := by
      cases ctx.precision <;> rfl
    simp only [CpuLoweringExecution.tag,sel]; rfl
  | barrier b =>
    obtain ⟨g,one⟩ := h
    have sel : CpuRaw.sourceLeaf ctx.precision .barrier = .gate := by
      cases ctx.precision <;> rfl
    simp only [CpuLoweringExecution.tag,sel,leaf,one,gate_eq]

def drive (call : Parts → G → Option (Returned E)) : List G → Parts → Option (Returned E)
  | [],s => some (.Ok (),s)
  | g::gs,s => match call s g with
    | none => none
    | some (.Err e,y) => some (.Err e,y)
    | some (.Ok (),y) => drive call gs y

private theorem trace (call : Parts → G → Option (Returned E))
    (step : State n → G → core.result.Result Unit E × State n) (gs : List G)
    (each : ∀ g ∈ gs, ∀ x, call (planes x) g = some (split (step x g))) (x : State n) :
    drive call gs (planes x) = some (split (GateOrder.visit step x gs)) := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih =>
    rw [drive,each g (by simp),GateOrder.visit]
    rcases eq : step x g with ⟨status,y⟩
    cases status with
    | Err e => rfl
    | Ok u => cases u; exact ih (fun a h => each a (List.mem_cons_of_mem _ h)) y

def published (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (v : Returned E) : Except F (List (Rat × Rat)) :=
  match v.1 with
  | .Err e => .error (translate e)
  | .Ok () => ((host (v.2.1.length * width)).mapError translate).map
      (fun _ => v.2.1.zipWith Prod.mk v.2.2)

theorem publish_eq (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (v : core.result.Result Unit E × State n) :
    published host width translate (split v) =
      publicResult planes host width translate (CpuGateBoundary.executePlanTail v) := by
  rw [CpuGateBoundary.tail_matches_contract,observe_public_result]
  rcases v with ⟨status,y⟩
  cases status <;> rfl

-- Recover both original slices from their bounded coordinate view. This is
-- needed even for an empty circuit or a rejection at the first command.
theorem original (s : Parts) (hr : s.1.length = 2^n) (hi : s.2.length = 2^n) :
    planes (readPlane (n := n) s) = s := by
  apply Prod.ext <;> apply List.ext_getElem <;> simp [planes,readPlane,hr,hi]

def sameCall (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (actual : Option (Returned E)) (v : core.result.Result Unit E × State n) : Prop :=
  actual = some (split v) ∧ actual.map (published host width translate) =
    some (publicResult planes host width translate (CpuGateBoundary.executePlanTail v))

theorem sameCall.coordinate {host : Nat → Except E Unit} {width : Nat} {translate : E → F}
    {actual : Option (Returned E)} {v : core.result.Result Unit E × State n}
    (same : sameCall host width translate actual v) (rows : List (Rat × Rat))
    (ok : actual.map (published host width translate) = some (.ok rows)) (i : Cell n) :
    ∃ amp, rows[i.1.val]? = some amp ∧ (if i.2 then amp.2 else amp.1) = v.2 i := by
  rw [same.1,Option.map_some] at ok
  rcases v with ⟨status,x⟩
  cases status with
  | Err e => simp [published,split] at ok
  | Ok u =>
    cases u
    cases h : host ((planes x).1.length * width) <;>
      simp [published,split,h,Except.map,Except.mapError] at ok
    subst rows
    simpa only [observe] using published_coordinate (planes x) (by simp [planes]) i

-- The mismatched-parts error precedes selection of the slice. It retains
-- both old fields and cannot reach the host reservation or the numeric leaf.
def run (storage : CpuRaw.Precision) (mismatch : E) (s : Parts)
    (gates : Slice (Operand n)) (ops : Option (Slice (Op n))) : Option (Returned E) :=
  if accepts ctx.precision storage then
    match ops with
    | none => drive (raw ctx) gates.val (borrow s storage)
    | some lowered => drive (operation ctx) lowered.val (borrow s storage)
  else some (.Err mismatch,s)

theorem mismatch_first (storage : CpuRaw.Precision) (wrong : storage ≠ ctx.precision)
    (e : E) (s : Parts) (gates : Slice (Operand n)) (ops : Option (Slice (Op n)))
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    run ctx storage e s gates ops = some (.Err e,s) ∧
      (run ctx storage e s gates ops).map (published host width translate) =
        some (.error (translate e)) := by
  have no : accepts ctx.precision storage = false := by
    cases h : ctx.precision <;> cases storage <;> first | rfl | exact False.elim (wrong h.symm)
  simp [run,no,published]

theorem borrowed (s : Parts) (p : CpuRaw.Precision) : borrow s p = s := by
  cases p <;> rfl

private theorem same (p : CpuRaw.Precision) : accepts p p = true := by cases p <;> rfl

theorem direct_call (mismatch : E) (s : Parts) (hr : s.1.length = 2^n) (hi : s.2.length = 2^n)
    (gates : Slice (Operand n)) (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    try_gates (Operand.callback ctx) gates (readPlane s) ⦃ v =>
      sameCall host width translate (run ctx ctx.precision mismatch s gates none) v ⦄ := by
  simp only [run,same,↓reduceIte,borrowed]
  apply WP.spec_mono (GateOrder.generated_gate_driver _ (Operand.effect ctx false)
    (fun x g => congrArg Aeneas.Std.Result.ok (gate_eq ctx false x g)) gates (readPlane s))
  intro v ran
  have eq := trace (raw ctx) (Operand.effect ctx false) gates.val
    (fun g _ x => by simp [raw,observe,gate_eq]) (readPlane s)
  rw [original s hr hi,← ran] at eq
  exact ⟨eq,by rw [eq,Option.map_some,publish_eq]⟩

theorem plan_call (mismatch : E) (gates : Slice (Operand n)) (s : Parts) (hr : s.1.length = 2^n) (hi : s.2.length = 2^n)
    (ops : Slice (Op n)) (owner : ∀ op ∈ ops.val, valid ctx op)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    try_gates (planCallback ctx) ops (readPlane s) ⦃ v =>
      sameCall host width translate (run ctx ctx.precision mismatch s gates (some ops)) v ⦄ := by
  simp only [run,same,↓reduceIte,borrowed]
  apply WP.spec_mono (GateOrder.generated_gate_driver _ (planned ctx)
    (fun x op => congrArg Aeneas.Std.Result.ok (invoke_eq ctx x op)) ops (readPlane s))
  intro v ran
  have eq := trace (operation ctx) (planned ctx) ops.val
    (fun op h x => operation_eq ctx x op (owner op h)) (readPlane s)
  rw [original s hr hi,← ran] at eq
  exact ⟨eq,by rw [eq,Option.map_some,publish_eq]⟩

#print axioms sameCall.coordinate
#print axioms mismatch_first
#print axioms direct_call
#print axioms plan_call
end CpuWrites.Closure
