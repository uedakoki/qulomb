import CircuitCall
import CpuLocalStores
import CpuOutcomeHost
import Lean.Util.CollectAxioms

namespace CpuPlannedOutcome
open Aeneas Aeneas.Std GateLoop.simulator.cpu.sequence
open PlanModel NativePlan CircuitOrderSpec CpuMixedSchedule

-- The source guarded by lower.py builds and publishes this vector. Allocation,
-- local coefficient arithmetic and the reached storage check remain explicit.
def build (policy : G → Family) (gates : List G) (count : Option Nat) (overflow : E)
    (reserve : Nat → Except E Unit) (emit : Block G → Except E (List O))
    (storage : List O → Except E Unit) : Except E (List O) :=
  cpuPublish (cpuLower count overflow reserve emit (Refinement.collect policy gates)) storage

def publicResult (planes : S → List A × List A) (reserve : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (result : Except E S) : Except F (List (A × A)) :=
  RawPublication.sourcePublish (.ok ()) (fun _ => result.map planes) reserve width translate

-- The keyed cache is per immutable circuit. A cold publication stores the
-- lowered owner; a matching warm lookup does not reuse the previous input.
theorem same_plan_current_input [DecidableEq K] (key : K) (old : HostSnapshot.Slot K O)
    (lowered : Except E O) (owner : O)
    (miss : ∀ cached, old ≠ some (key, cached)) (built : lowered = .ok owner)
    (admit : S → HostSnapshot.Stage → Except E Unit) (coldInput now : S)
    (priorAdmission : HostSnapshot.admission HostSnapshot.sourceAdmission (admit coldInput) = .ok ())
    (currentAdmission : HostSnapshot.admission HostSnapshot.sourceAdmission (admit now) = .ok ())
    (run : O → S → Except E S) :
    HostSnapshot.invoke (admit coldInput) old key (fun _ => lowered) coldInput run =
      (some (key, owner), run owner coldInput) ∧
    HostSnapshot.invoke (admit now) (some (key, owner)) key (fun _ => lowered) now run =
      (some (key, owner), run owner now) := by
  refine ⟨?_, HostSnapshot.warm_uses_this_payload _ _ _ _ _ _ currentAdmission⟩
  cases old with
  | none => simp [HostSnapshot.invoke, priorAdmission, HostSnapshot.cached, built]
  | some pair =>
    obtain ⟨prior, cmds⟩ := pair
    have distinct : prior ≠ key := by
      intro equal
      subst prior
      exact miss cmds rfl
    simp [HostSnapshot.invoke, priorAdmission, HostSnapshot.cached, built, distinct]

-- Relate the flattened immutable vector to the individual successful emits.
-- No emission or allocation is performed again at execution time.
private theorem emitted {G O E S : Type}
    (emit : Block G → Except E (List O)) (op : S → O → Except E S)
    (blocks : List (Block G)) (chunks : List (List O)) (s : S)
    (made : blocks.mapM emit = .ok chunks) :
    executeChecked op chunks.flatten s =
      executeChecked (fun state b => (emit b).bind fun ops => executeChecked op ops state)
        blocks s := by
  induction blocks generalizing chunks s with
  | nil =>
    have eq : [] = chunks := Except.ok.inj made
    subst chunks
    rfl
  | cons b bs ih =>
    rw [List.mapM_cons] at made
    cases head : emit b with
    | error e => simp [head, Bind.bind, Except.bind] at made
    | ok ops =>
      cases tail : bs.mapM emit with
      | error e => simp [head, tail, Bind.bind, Except.bind] at made
      | ok rest =>
        have eq : ops :: rest = chunks := by
          simpa [head, tail, Bind.bind, Except.bind, Pure.pure, Except.pure] using made
        subst chunks
        rw [List.flatten_cons, checked_append]
        simp only [executeChecked, List.foldlM_cons, head, Bind.bind, Except.bind]
        cases opResult : ops.foldlM op s with
        | error e => rfl
        | ok next => exact ih rest next tail

/-- For a built plan, the generated loop runs the very commands produced
    by lowering. A local contract need only cover each emitted section at
    its original position. Even discard must return the first error. -/
theorem generated_sections {G O E S T : Type} (policy : G → Family) (gates : List G)
    (slots : Nat) (overflow : E) (reserve : Nat → Except E Unit)
    (emit : Block G → Except E (List O)) (storage : List O → Except E Unit)
    (owner : alloc.vec.Vec O)
    (built : build policy gates (some slots) overflow reserve emit storage = .ok owner.val)
    (inst : core.ops.function.FnMut S O (core.result.Result Unit E))
    (effect : S → O → core.result.Result Unit E × S)
    (live : ∀ s op, inst.call_mut s op = .ok (effect s op))
    (now : S) (ideal : T) (gate : T → G → Except E T)
    (rel : List G → S → T → Prop) (start : rel [] now ideal)
    (step : ∀ left b right, Refinement.collect policy gates = left ++ b :: right →
      ∀ s t, rel (left.flatMap Block.payload) s t →
        CircuitCall.Outcome (rel (left.flatMap Block.payload ++ b.payload))
          ((emit b).bind fun ops =>
            executeChecked (fun st cmd => CpuGateBoundary.outcome (effect st cmd)) ops s)
          (executeChecked gate b.payload t)) :
    try_gates inst (alloc.vec.Vec.deref owner) now ⦃ raw =>
      CircuitCall.Outcome (rel gates) (CpuGateBoundary.executePlanTail raw)
        (executeChecked gate gates ideal) ∧
      sourceDiscard (CpuGateBoundary.executePlanTail raw) =
        (executeChecked gate gates ideal).map (fun _ => ()) ⦄ := by
  obtain ⟨chunks, each, flat, _⟩ :=
    CpuLoweringSetup.built_commands_from_collected policy gates slots overflow reserve
      emit storage owner.val built
  apply WP.spec_mono (CpuGateBoundary.original_driver_observed inst effect live
    (alloc.vec.Vec.deref owner) now (fun s (_ : Unit) => s) ())
  intro raw equal
  have data : (alloc.vec.Vec.deref owner).val = chunks.flatten :=
    (Slice.from_val owner.val owner.property).trans flat.symm
  have mapId (r : Except E S) : r.map (fun s => s) = r := by cases r <;> rfl
  rw [mapId, mapId, data, emitted emit _ _ _ _ each] at equal
  rw [CpuGateBoundary.tail_matches_contract, equal]
  have result := CircuitCall.planned policy gates .planned (by intro h; cases h)
    (fun s b => (emit b).bind fun ops =>
      executeChecked (fun st cmd => CpuGateBoundary.outcome (effect st cmd)) ops s)
    gate rel now ideal start step
  exact ⟨result, CircuitCall.discard result⟩

-- Observe the generated Rust try_gates driver on the same immutable lowered
-- slice before either host publication or discard.
theorem run_on_built_owner {G O E S : Type} (policy : G → Family) (gates : List G)
    (slots : Nat) (overflow : E) (reserve : Nat → Except E Unit)
    (emit : Block G → Except E (List O)) (storage : List O → Except E Unit)
    (owner : alloc.vec.Vec O)
    (built : build policy gates (some slots) overflow reserve emit storage = .ok owner.val)
    (inst : core.ops.function.FnMut S O (core.result.Result Unit E))
    (effect : S → O → core.result.Result Unit E × S)
    (live : ∀ s op, inst.call_mut s op = .ok (effect s op))
    (now : S) :
    ∃ chunks, (Refinement.collect policy gates).mapM emit = .ok chunks ∧
      chunks.flatten = owner.val ∧
      (Refinement.collect policy gates).flatMap Block.payload = gates ∧
      try_gates inst (alloc.vec.Vec.deref owner) now ⦃ raw =>
        CpuGateBoundary.executePlanTail raw =
          executeChecked (fun s op => CpuGateBoundary.outcome (effect s op)) chunks.flatten now ⦄ := by
  obtain ⟨chunks, each, flat, covered⟩ :=
    CpuLoweringSetup.built_commands_from_collected policy gates slots overflow reserve
      emit storage owner.val built
  refine ⟨chunks, each, flat, covered, ?_⟩
  apply WP.spec_mono (CpuGateBoundary.original_driver_observed inst effect live
    (alloc.vec.Vec.deref owner) now (fun s (_ : Unit) => s) ())
  intro raw equal
  have data : (alloc.vec.Vec.deref owner).val = chunks.flatten :=
    (Slice.from_val owner.val owner.property).trans flat.symm
  rw [CpuGateBoundary.tail_matches_contract]
  have mapId (r : Except E S) : r.map (fun s => s) = r := by cases r <;> rfl
  simpa only [data, mapId] using equal

-- Both later failure and refusal to publish forbid a partial result; a
-- successful publication uses the two planes of the returned state only.
theorem observe_public_result (planes : S → List A × List A) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (result : Except E S) :
    publicResult planes host width translate result =
      match result with
      | .error first => .error (translate first)
      | .ok state =>
        ((host ((planes state).1.length * width)).mapError translate).map
          (fun _ => (planes state).1.zipWith Prod.mk (planes state).2) := by
  cases result with
  | error e => rfl
  | ok s =>
    rcases same : planes s with ⟨re, im⟩
    cases ready : host (re.length * width) <;>
      simp [publicResult, RawPublication.sourcePublish, HostStateNumbers.sourceAmp, same, ready,
        Except.map, Except.mapError]

-- A first admission failure prevents consulting the static slot; a failed
-- cold build does not publish another plan or reach the invocation's state.
theorem early_public_refusal [DecidableEq K] (key : K) (old : HostSnapshot.Slot K O)
    (miss : ∀ cached, old ≠ some (key, cached))
    (admit : S → HostSnapshot.Stage → Except E Unit) (lowered : Except E O) (current : S)
    (run : O → S → Except E S) (planes : S → List A × List A)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) (first : E) :
    let invoked := HostSnapshot.invoke (admit current) old key (fun _ => lowered) current run
    (HostSnapshot.admission HostSnapshot.sourceAdmission (admit current) = .error first ∨
      (HostSnapshot.admission HostSnapshot.sourceAdmission (admit current) = .ok () ∧
        lowered = .error first)) →
    (invoked.1, publicResult planes host width translate invoked.2) =
      (old, .error (translate first)) := by
  dsimp only
  intro h
  rcases h with admission | ⟨admitted, failed⟩
  · simp [HostSnapshot.invoke, admission, publicResult, RawPublication.sourcePublish, Except.map]
  · cases old with
    | none =>
      simp [HostSnapshot.invoke, admitted, HostSnapshot.cached, failed, publicResult,
        RawPublication.sourcePublish, Except.map]
    | some pair =>
      obtain ⟨prior, cmds⟩ := pair
      have distinct : prior ≠ key := by
        intro equal
        subst prior
        exact miss cmds rfl
      simp [HostSnapshot.invoke, admitted, HostSnapshot.cached, failed, distinct,
        HostSnapshot.sourceClearsBeforeBuild, publicResult, RawPublication.sourcePublish, Except.map]

-- Even with a matching owned Vec already retained, a rejection from this
-- request's own admission is public and no command callback runs.
example [DecidableEq K] (key : K) (owner : alloc.vec.Vec O)
    (admit : S → HostSnapshot.Stage → Except E Unit) (current : S)
    (rejected : HostSnapshot.admission HostSnapshot.sourceAdmission (admit current) = .error first)
    (coldBuild : Unit → Except E (alloc.vec.Vec O))
    (run : alloc.vec.Vec O → S → Except E S) (planes : S → List A × List A)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    let actual := HostSnapshot.invoke (admit current) (some (key, owner))
      key coldBuild current run
    (actual.1, publicResult planes host width translate actual.2) =
      (some (key, owner), .error (translate first)) := by
  simp [HostSnapshot.invoke, rejected, publicResult, RawPublication.sourcePublish, Except.map]

-- Consume the projected cold build's original refusal at the public
-- boundary: admission still wins, and a failed build cannot replace
-- the prior cache entry or publish a partially executed state.
example {K G O E S A F : Type} [DecidableEq K] (key : K)
    (old : HostSnapshot.Slot K (alloc.vec.Vec O)) (miss : ∀ cached, old ≠ some (key, cached))
    (admit : S → HostSnapshot.Stage → Except E Unit) (current : S)
    (policy : G → Family) (gates : List G) (count : Option Nat) (overflow : E)
    (reserve : Nat → Except E Unit) (emit : Block G → Except E (List O))
    (storage : List O → Except E Unit) (ownedBuild : Except E (alloc.vec.Vec O))
    (represented : ownedBuild.map (fun owner => owner.val) =
      build policy gates count overflow reserve emit storage)
    (run : alloc.vec.Vec O → S → Except E S) (planes : S → List A × List A)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F) (first : E) :
    let actual := HostSnapshot.invoke (admit current) old key (fun _ => ownedBuild) current run
    (HostSnapshot.admission HostSnapshot.sourceAdmission (admit current) = .error first ∨
      (HostSnapshot.admission HostSnapshot.sourceAdmission (admit current) = .ok () ∧
        build policy gates count overflow reserve emit storage = .error first)) →
    (actual.1, RawPublication.sourcePublish (.ok ()) (fun _ => actual.2.map planes)
      host width translate) = (old, .error (translate first)) := by
  dsimp only
  intro refused
  apply early_public_refusal key old miss admit ownedBuild current run planes host width translate first
  rcases refused with admission | ⟨admitted, buildFailed⟩
  · exact Or.inl admission
  · refine Or.inr ⟨admitted, ?_⟩
    rw [buildFailed] at represented
    cases ownedBuild with
    | error e =>
      simp [Except.map] at represented
      rw [represented]
    | ok _ => simp [Except.map] at represented

-- Preserve the source section of each emitted matrix. Two equal rounded
-- matrices need not have equal exact products.
def origins (bs : List (Block G)) (chunks : List (List O)) : List (Block G × O) :=
  (bs.zipWith (fun b ops => ops.map (Prod.mk b)) chunks).flatten

-- The local obligation concerns only successful, reached callbacks. A
-- refusal stops the recursion before any later buffer or budget is read.
def LocalStores {n : Nat} (effect : S → O → core.result.Result Unit E × S)
    (observe : S → State n) (shape : S → Prop)
    (write : State n → State n → O → Prop) : List O → S → Prop
  | [], _ => True
  | op :: tail, s => ∀ next, effect s op = (.Ok (), next) →
      shape next ∧ write (observe s) (observe next) op ∧
        LocalStores effect observe shape write tail next

open scoped BigOperators in
def charge {n : Nat} (stored : O → Cell n → Cell n → Rat)
    (ideal : Block G → O → Cell n → Cell n → Rat)
    (effect : S → O → core.result.Result Unit E × S) (observe : S → State n)
    (roundoff : State n → O → Rat)
    (s : S × State n) (entry : Block G × O) : S × State n :=
  let a := entry.2
  let m := ideal entry.1 a
  let x := observe s.1
  ((effect s.1 a).2, fun i => roundoff x a +
    ∑ j, (|stored a i j - m i j| * |x j| + |m i j| * s.2 j))

private theorem charged {G O E S : Type} {n : Nat} (stored : O → Cell n → Cell n → Rat)
    (ideal : Block G → O → Cell n → Cell n → Rat)
    (effect : S → O → core.result.Result Unit E × S) (observe : S → State n)
    (shape : S → Prop) (roundoff : State n → O → Rat)
    (write : State n → State n → O → Prop)
    (certified : ∀ x y op, write x y op →
      ∀ i, |y i - GateRoundoff.act (stored op) x i| ≤ roundoff x op)
    (entries : List (Block G × O)) (s finish : S) (y err : State n)
    (initial : shape s) (start : ∀ i, |observe s i - y i| ≤ err i)
    (numeric : LocalStores effect observe shape write (entries.map Prod.snd) s)
    (visited : GateOrder.visit effect s (entries.map Prod.snd) = (.Ok (), finish)) :
    shape finish ∧ ∀ i, |observe finish i -
      (entries.foldl (fun v e => GateRoundoff.act (ideal e.1 e.2) v) y) i| ≤
        (entries.foldl (charge stored ideal effect observe roundoff) (s, err)).2 i := by
  induction entries generalizing s y err with
  | nil =>
    have same : s = finish := congrArg Prod.snd visited
    subst finish
    exact ⟨initial, start⟩
  | cons e es ih =>
    rcases call : effect s e.2 with ⟨result, next⟩
    cases result with
    | Err first => simp [GateOrder.visit, call] at visited
    | Ok u =>
      cases u
      obtain ⟨valid, localError, tail⟩ := numeric next call
      simp only [List.map_cons, GateOrder.visit, call] at visited
      simp only [List.foldl_cons, charge, call]
      apply ih next _ _ valid _ tail visited
      let x := observe s
      intro i
      let m := ideal e.1 e.2
      apply le_trans (abs_sub_le (observe next i) (GateRoundoff.act (stored e.2) x i) _)
      apply add_le_add (certified _ _ _ localError i)
      simp only [GateRoundoff.act, ← Finset.sum_sub_distrib]
      apply le_trans (Finset.abs_sum_le_sum_abs _ _)
      apply Finset.sum_le_sum
      intro j _
      change |stored e.2 i j * x j - m i j * y j| ≤ _
      rw [show stored e.2 i j * x j - m i j * y j =
          (stored e.2 i j - m i j) * x j + m i j * (x j - y j) by ring]
      apply le_trans (abs_add_le _ _)
      rw [abs_mul, abs_mul]
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (start j) (abs_nonneg _))

private theorem chunks_in_source_order {G O E S : Type} (emit : Block G → Except E (List O))
    (original : S → G → S) (denote : Block G → S → O → S)
    (blocks : List (Block G)) (chunks : List (List O))
    (same : ∀ b ∈ blocks, ∀ cmds, emit b = .ok cmds →
      ∀ s, CircuitOrderSpec.execute (denote b) cmds s = CircuitOrderSpec.execute original b.payload s)
    (made : blocks.mapM emit = .ok chunks) (start : S) :
    (origins blocks chunks).map Prod.snd = chunks.flatten ∧
    (origins blocks chunks).foldl (fun v e => denote e.1 v e.2) start =
      (blocks.flatMap Block.payload).foldl original start := by
  induction blocks generalizing chunks start with
  | nil =>
    have empty : chunks = [] := by simpa [List.mapM, List.mapM.loop, Pure.pure, Except.pure]
      using made.symm
    subst chunks
    exact ⟨rfl, rfl⟩
  | cons b rest ih =>
    cases hb : emit b with
    | error err => simp [List.mapM_cons, hb, Bind.bind, Except.bind] at made
    | ok emitted =>
      cases ht : rest.mapM emit with
      | error err => simp [List.mapM_cons, hb, ht, Bind.bind, Except.bind] at made
      | ok later =>
        have paired : chunks = emitted :: later := by
          simpa [List.mapM_cons, hb, ht, Bind.bind, Except.bind, Pure.pure, Except.pure] using
            made.symm
        subst chunks
        have first := same b (by simp) emitted hb start
        simp only [execute_fold] at first
        obtain ⟨data, action⟩ := ih later
          (fun c hc => same c (List.mem_cons_of_mem b hc)) ht (b.payload.foldl original start)
        change ((emitted.map (Prod.mk b) ++ origins rest later).map Prod.snd = _) ∧
          (emitted.map (Prod.mk b) ++ origins rest later).foldl _ start = _
        simp only [List.map_append, List.map_map, Function.comp_def,
          data, List.flatten_cons, List.foldl_append, List.foldl_map, List.flatMap_cons, first, action]
        simp

private theorem emitted_member (emit : Block G → Except E (List O)) (blocks : List (Block G))
    (chunks : List (List O)) (made : blocks.mapM emit = .ok chunks) (op : O)
    (member : op ∈ chunks.flatten) : ∃ block chunk, emit block = .ok chunk ∧ op ∈ chunk := by
  induction blocks generalizing chunks with
  | nil =>
    have empty : chunks = [] := by
      simpa [List.mapM, List.mapM.loop, Pure.pure, Except.pure] using made.symm
    simp [empty] at member
  | cons b rest ih =>
    cases hb : emit b with
    | error err => simp [List.mapM_cons, hb, Bind.bind, Except.bind] at made
    | ok emitted =>
      cases ht : rest.mapM emit with
      | error err => simp [List.mapM_cons, hb, ht, Bind.bind, Except.bind] at made
      | ok later =>
        have paired : chunks = emitted :: later := by
          simpa [List.mapM_cons, hb, ht, Bind.bind, Except.bind, Pure.pure, Except.pure] using
            made.symm
        rw [paired, List.flatten_cons, List.mem_append] at member
        rcases member with head | tail
        · exact ⟨b, emitted, hb, head⟩
        · exact ih later ht tail

-- The numeric observer reads the same lists the public projection zips.
-- Decoding native scalar values is independent of the borrowed extents.
def readPlane {n : Nat} (planes : List Rat × List Rat) (out : Cell n) : Rat :=
  (if out.2 then planes.2 else planes.1)[out.1.val]?.getD 0

-- run_f32/run_f64 reborrow both complete slices. Their extents are
-- independent until the input shape is known. No vector is resized,
-- padded or truncated to impose the desired shape on a callback result.
def slicePlanes (views : S → Vector A nr × Vector A ni) (s : S) :=
  ((views s).1.toList, (views s).2.toList)

-- Consume the decode and the two actual initial lists returned by
-- CpuInitialExecution.admitted_array_to_owned_gates at this invocation.
theorem copied_shape {n : Nat} (input : List (Option (A × A))) (values : List (A × A))
    (size : input.length = 2^n) (decoded : input.mapM id = some values)
    (planes : List A × List A) (copied : planes = (values.map Prod.fst, values.map Prod.snd)) :
    planes.1.length = 2^n ∧ planes.2.length = 2^n := by
  have count : ∀ (xs : List (Option (A × A))) (ys : List (A × A)),
      xs.mapM id = some ys → ys.length = xs.length := by
    intro xs
    induction xs with
    | nil => intro ys h; cases h; rfl
    | cons x xs ih =>
      intro ys h
      cases x <;> cases e : xs.mapM id <;> simp [List.mapM_cons,e] at h
      subst ys
      simp [ih _ e]
  simp [copied,count input values decoded,size]

theorem slice_stores {n nr ni : Nat} (views : S → Vector Rat nr × Vector Rat ni)
    (effect : S → O → core.result.Result Unit E × S)
    (write : State n → State n → O → Prop) (ops : List O) (start : S)
    (initial : (slicePlanes views start).1.length = 2^n ∧
      (slicePlanes views start).2.length = 2^n) :
    let observe := fun s => readPlane (n := n) (slicePlanes views s)
    LocalStores effect observe (fun s => (slicePlanes views s).1.length = 2^n ∧
      (slicePlanes views s).2.length = 2^n) write ops start ↔
    LocalStores effect observe (fun _ => True) write ops start := by
  simp only [slicePlanes, Vector.length_toList] at initial
  simp only [slicePlanes, Vector.length_toList, initial.1, initial.2, and_self]

-- Successful publication cannot lose a lane through zipWith, even when
-- there is no arithmetic certificate for the executed operations.
theorem slice_public_length {nr ni : Nat} (views : S → Vector A nr × Vector A ni)
    (start : S) (n : Nat) (initial : (slicePlanes views start).1.length = 2^n ∧
      (slicePlanes views start).2.length = 2^n)
    (host : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (result : Except E S) (rows : List (A × A))
    (published : publicResult (slicePlanes views) host width translate result = .ok rows) :
    rows.length = 2^n := by
  rw [observe_public_result] at published
  cases result with
  | error => contradiction
  | ok state =>
    simp only [slicePlanes, Vector.length_toList] at initial published
    cases h : host (nr * width) <;>
      simp [h, Except.map, Except.mapError] at published
    subst rows
    simp [initial.1, initial.2]

theorem published_coordinate {n : Nat} (planes : List Rat × List Rat)
    (shape : planes.1.length = 2^n ∧ planes.2.length = 2^n) (out : Cell n) :
    ∃ amp, (planes.1.zipWith Prod.mk planes.2)[out.1.val]? = some amp ∧
      (if out.2 then amp.2 else amp.1) = readPlane planes out := by
  have re : out.1.val < planes.1.length := by rw [shape.1]; exact out.1.isLt
  have im : out.1.val < planes.2.length := by rw [shape.2]; exact out.1.isLt
  refine ⟨(planes.1[out.1.val], planes.2[out.1.val]), ?_, ?_⟩
  · simp [List.getElem?_zipWith, List.getElem?_eq_getElem re, List.getElem?_eq_getElem im]
  · cases h : out.2 <;>
      simp [readPlane, h, List.getElem?_eq_getElem re, List.getElem?_eq_getElem im]

-- Successful assembly uses the same fold as the generated compose_target.
def assembled (target : G → Usize) (get : G → M) (mul : M → M → M)
    (b : Block G) (t : Usize) : Except Unit (Option M) :=
  .ok (b.payload.foldl (fun acc g =>
    CpuAssemblyRefinement.composeStep t mul acc (target g, get g)) none)

open QulombPair in
theorem live_assembled {G M F B : Type} (copy : core.marker.Copy M)
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M) (getter : F) (multiply : B)
    (target : G → Usize) (get : G → M) (mul : M → M → M)
    (xs : Slice G) (b : Block G) (t : Usize) (payload : xs.val = b.payload)
    (hget : ∀ g ∈ xs.val, gi.call getter g = .ok (some (target g, get g)))
    (hmul : ∀ a b, mi.call multiply (a, b) = .ok (mul a b)) :
    simulator.fusion.assembly.order.compose_target copy gi mi xs t getter multiply
      ⦃ out => match out with
        | .Ok result => assembled target get mul b t = .ok result
        | .Err _ => False ⦄ := by
  apply WP.spec_mono (CpuAssemblyRefinement.actual_compose_target copy gi mi getter multiply
    (fun g => (target g, get g)) mul xs t hget hmul)
  rintro _ rfl
  rw [payload]
  rfl

open CpuMixedSource FusionAssembly

-- Decode the finite operations of the projected Rust multiply. Only cells
-- 0..3 are read. The rounding function is interpreted at reached inputs.
def multiply (round : Rat → Rat) (later earlier : Coefficients) : Coefficients :=
  let cell := fun (imag : Bool) (i : Nat) =>
    (NativeFusionAssembly.entry (some ∘ round) later.1 later.2 earlier.1 earlier.2
      (i / 2) (i % 2) imag).get (by
        cases imag <;> simp [NativeFusionAssembly.entry, NativeFusionAssembly.entryStep])
  (cell false, cell true)

theorem packed_cell (round : Rat → Rat) (later earlier : Coefficients)
    (r c : Fin 2) (imag : Bool) :
    let i := NativeFusionAssembly.outputIndex r c
    let pair := multiply round later earlier
    NativeFusionAssembly.entry (some ∘ round) later.1 later.2 earlier.1 earlier.2 r c imag =
      some ((if imag then pair.2 else pair.1) i) := by
  have pos : (NativeFusionAssembly.outputIndex r c / 2,
      NativeFusionAssembly.outputIndex r c % 2) = (r.val, c.val) := by decide +revert
  have hr := congrArg Prod.fst pos
  have hc := congrArg Prod.snd pos
  simp only at hr hc
  cases imag <;> simp [multiply, hr, hc]

open QulombPair in
open CpuDenseRoundoff (Nearest checkedFormat radius) in
open scoped BigOperators in
theorem assembled_columns {G F B : Type} (copy : core.marker.Copy Coefficients)
    (gi : core.ops.function.Fn F G (Option (Usize × Coefficients)))
    (mi : core.ops.function.Fn B (Coefficients × Coefficients) Coefficients)
    (getter : F) (mul : B) (target : G → Usize) (get : G → Coefficients)
    (xs : Slice G) (b : Block G) (t : Usize) (payload : xs.val = b.payload)
    (first : Coefficients) (rest : List Coefficients)
    (selected : (((xs.val.map fun g => (target g, get g)).filter fun x => x.1 == t).map
      Prod.snd) = first :: rest)
    (round : Rat → Rat) (binade : Int) (lo : -126 ≤ binade) (hi : binade ≤ 127)
    (primitive : Nearest .f32 (some ∘ round) (radius .f32 binade))
    (signed : ∀ x, round (-x) = -round x)
    (hget : ∀ g ∈ xs.val, gi.call getter g = .ok (some (target g, get g)))
    (hmul : ∀ a b, mi.call mul (a, b) = .ok (multiply round a b))
    (gain product : Nat → Rat) :
    let next := fun k : Nat => rest[k]?.getD first
    let running := prefixProduct (multiply round) first rest
    let f := checkedFormat .f32 binade lo hi (some ∘ round) primitive
    let exact := Fusion.sequenceMatrix ((first :: rest).map fun m => storedMatrix m.1 m.2)
    (∀ k < rest.length, 0 ≤ gain k) →
    (∀ k < rest.length, ∀ o, ∑ j, |matrix (next k).1 (next k).2 o j| ≤ gain k) →
    (∀ k < rest.length, 4*product k + 7*f.quantum ≤ f.radius) →
    (∀ k < rest.length, ∀ (c : Fin 2) o j, |matrix (next k).1 (next k).2 o j *
      column (running k).1 (running k).2 c j| ≤ product k) →
    simulator.fusion.assembly.order.compose_target copy gi mi xs t getter mul
      ⦃ out => ∃ m, out = .Ok (some m) ∧ assembled target get (multiply round) b t = .ok (some m) ∧
        ∀ (c : Fin 2) o, |column m.1 m.2 c o -
          column (matrixPlane exact false) (matrixPlane exact true) c o| ≤
          GateRoundoff.total gain (fun _ => 8*f.quantum) 0 rest.length ⦄ := by
  intro next running f exact nonnegative mass fits inputs
  have cells (k : Nat) (_hk : k < rest.length) (c : Fin 2) (o : Lane) :
      NativeFusionAssembly.entry (some ∘ round) (next k).1 (next k).2 (running k).1 (running k).2
        (o.val / 2) c (o.val % 2 != 0) =
      some (column (multiply round (next k) (running k)).1
        (multiply round (next k) (running k)).2 c o) := by
    let r : Fin 2 := ⟨o.val / 2, by have := o.isLt; omega⟩
    have cell := packed_cell round (next k) (running k) r c (o.val % 2 != 0)
    have parity : o.val % 2 = 0 ∨ o.val % 2 = 1 := by omega
    rcases parity with h | h <;>
      simpa [r, column, NativeFusionAssembly.outputIndex, h] using cell
  have cols := live_target_column_budget copy gi mi getter mul (fun g => (target g, get g))
    (multiply round) xs t first rest Prod.fst Prod.snd hget hmul selected binade lo hi
    (some ∘ round) primitive (by intro q; simp [signed]) gain product nonnegative mass fits inputs cells
  apply WP.spec_mono (WP.spec_and
    (live_assembled copy gi mi getter mul target get (multiply round) xs b t payload hget hmul) cols)
  rintro _ ⟨live, m, rfl, bound⟩
  refine ⟨m, rfl, live, ?_⟩
  intro c o
  have eq := f32_exact_columns_match_source Prod.fst Prod.snd first rest c
  dsimp only at eq
  have h := bound c o
  rw [eq] at h
  exact h

-- The matrix premise is local to an admitted source gate. The optimized
-- planner must establish that *each* payload member belongs to that family.
theorem fused_member (policy : G → Family) (original : List G) (b : Block G)
    (member : b ∈ Refinement.collect policy original) (kind : b.kind = .fused)
    (g : G) (inside : g ∈ b.payload) : g ∈ original ∧ policy g = .notDiagonal true := by
  constructor
  · have cover : (Refinement.collect policy original).flatMap Block.payload = original := by
      rw [Refinement.collected, source_order]
    exact cover ▸ List.mem_flatMap.mpr ⟨b, member, inside⟩
  · cases horig : original with
    | nil => simp [horig, Refinement.collect] at member
    | cons head rest =>
      rw [horig, Refinement.collect] at member
      rcases List.mem_cons.mp member with rfl | later
      · have chosen : contract (policy head) = .fused := by
          rw [Refinement.next_matches_contract] at kind
          unfold PlanModel.next at kind
          split at kind <;> simp_all
        have own := (Refinement.does_not_cross_boundary policy head rest .fused chosen
          (.inr rfl)).1 g inside
        simp only [membership, beq_iff_eq] at own
        cases h : policy g with
        | eligible s => cases s <;> simp [h, contract] at own
        | outOfInventory => simp [h, contract] at own
        | notDiagonal s => cases s <;> simp_all [contract]
      · exact (fused_member policy (NativePlan.next policy head rest).2 b later kind g inside).2
termination_by original.length
decreasing_by rw [horig]; exact (Refinement.source_cursor_contract policy head rest).2.2

private theorem public_fields (planes : S → List Rat × List Rat) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) (state : S) (rows : List (Rat × Rat))
    (published : publicResult planes host width translate (.ok state) = .ok rows) :
    rows = (planes state).1.zipWith Prod.mk (planes state).2 := by
  rw [observe_public_result] at published
  rcases reads : planes state with ⟨re, im⟩
  cases resource : host (re.length * width) <;>
    simp [reads, resource, Except.map, Except.mapError] at published
  simpa only [reads] using published.symm

-- Unfused gates use the same coordinate reference and the same publication
-- as the lowered plan. The singleton tags below are proof metadata only.
-- The callback result determines control and publication even when no
-- numerical certificate is available for the successful prefix.
theorem direct_public_outcome {G E S F : Type}
    (p : CpuRaw.Precision) (gates : Slice G) (now : S)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S G (core.result.Result Unit E))
    (applyGate : CpuRaw.Precision → S → G → core.result.Result Unit E × S)
    (live : ∀ s g, (callbacks p).call_mut s g = .ok (applyGate p s g))
    (planes : S → List Rat × List Rat) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) :
    let entries := gates.val.map (fun g => (Block.mk .otherBarrier [g], g))
    let run := executeChecked (fun s g => CpuGateBoundary.outcome (applyGate p s g)) gates.val now
    CpuGateBoundary.sourceClosure callbacks p = some (callbacks p) ∧
    try_gates (callbacks p) gates now ⦃ raw =>
      let result := CpuGateBoundary.executePlanTail raw
      result = run ∧ sourceDiscard result = run.map (fun _ => ()) ∧
      publicResult planes host width translate result =
        (match run with
          | .error first => .error (translate first)
          | .ok s => ((host ((planes s).1.length * width)).mapError translate).map
              (fun _ => (planes s).1.zipWith Prod.mk (planes s).2)) ∧
      ∀ rows, publicResult planes host width translate result = .ok rows →
        ∀ (n : Nat) (source : G → Cell n → Cell n → Rat)
          (fmt : GateRoundoff.Format) (budget : State n → G → Rat),
        let observe := fun s => readPlane (n := n) (planes s)
        let shape := fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n
        let write := fun x y g => ∀ i, ∃ e ≤ budget x g,
          RowStore fmt x (fun v => GateRoundoff.act (source g) v i) (y i) e
        shape now → LocalStores (applyGate p) observe shape write gates.val now → ∀ out : Cell n,
        ∃ amp, rows[out.1.val]? = some amp ∧
          |(if out.2 then amp.2 else amp.1) -
            (gates.val.foldl (fun v g => GateRoundoff.act (source g) v) (observe now)) out| ≤
            (entries.foldl (charge source (fun _ => source) (applyGate p) observe budget)
              (now, fun _ => 0)).2 out ⦄ := by
  intro entries run
  obtain ⟨chosen, result⟩ := CpuGateBoundary.source_direct_observed p callbacks applyGate live
    gates now (fun s (_ : Unit) => s) ()
  refine ⟨chosen, ?_⟩
  apply WP.spec_mono (WP.spec_and result (GateOrder.generated_gate_driver _ _ live gates now))
  rintro raw ⟨same, visited⟩
  have idMap (v : Except E S) : v.map (fun s => s) = v := by cases v <;> rfl
  rw [idMap, idMap] at same
  change CpuGateBoundary.executePlanTail raw = run at same
  refine ⟨same, by rw [same]; rfl, ?_, ?_⟩
  · rw [same, observe_public_result]; cases run <;> rfl
  rcases raw with ⟨status, state⟩
  cases status with
  | Err first => intro rows published; cases published
  | Ok u =>
    cases u
    intro rows published n source fmt budget observe shape write initial stores out
    have order : entries.map Prod.snd = gates.val := by simp [entries, Function.comp_def]
    have cert (x y : State n) (g : G) (law : write x y g) (i : Cell n) :
        |y i - GateRoundoff.act (source g) x i| ≤ budget x g := by
      obtain ⟨_, enough, row⟩ := law i
      exact row.error.trans enough
    obtain ⟨size, bound⟩ := charged source (fun _ => source) (applyGate p) observe shape budget
      write cert entries now state (observe now) (fun _ => 0) initial (by simp)
      (by rw [order]; exact stores) (by rw [order]; exact visited.symm)
    obtain ⟨amp, read, field⟩ := published_coordinate (planes state) size out
    have fields := public_fields planes host width translate state rows published
    refine ⟨amp, fields ▸ read, ?_⟩
    rw [field]
    simpa only [entries, List.foldl_map] using bound out

-- Public calls at the same immutable circuit/key are tied to the CPU builder,
-- not to an unrelated prebuilt slice or the previous call's materialization.
-- The operation-list observations below do not assert bit-equality between
-- optimized and direct floating-point evaluations.
theorem generated_plan_public_outcome {K G E S F : Type} [DecidableEq K]
    (policy : G → Family) (original : List G) (target : G → Usize) (p : CpuRaw.Precision)
    (max slots : Nat) (overflow nonMatrix missing : E) (outer inner : Nat → Except E Unit)
    (get : G → Coefficients) (round : Rat → Rat)
    (storage : List (CpuCommand G Usize Coefficients) → Except E Unit)
    (owner : alloc.vec.Vec (CpuCommand G Usize Coefficients))
    (ownedBuild : Except E (alloc.vec.Vec (CpuCommand G Usize Coefficients)))
    (key : K) (old : HostSnapshot.Slot K (alloc.vec.Vec (CpuCommand G Usize Coefficients)))
    (miss : ∀ cached, old ≠ some (key, cached))
    (admit : S → HostSnapshot.Stage → Except E Unit)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S (CpuCommand G Usize Coefficients)
      (core.result.Result Unit E))
    (leaf : CpuRaw.Precision → CpuRaw.Leaf → S → CpuCommand G Usize Coefficients →
      core.result.Result Unit E × S)
    (prior now : S)
    (priorAdmission : HostSnapshot.admission HostSnapshot.sourceAdmission (admit prior) = .ok ())
    (currentAdmission : HostSnapshot.admission HostSnapshot.sourceAdmission (admit now) = .ok ())
    (planes : S → List Rat × List Rat) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) :
    let targets := fun b : Block G => (b.payload.map target).foldl CpuPlannerRefinement.insertFirst []
    let f64 := match p with | .f32 => false | .f64 => true
    let emit := cpuBlock f64 targets inner (assembled target get (multiply round)) nonMatrix missing
    let count := CpuLoweringCount.checkedSlots max 0
      ((Refinement.collect policy original).map (CpuLoweringCount.slotsFor f64 target))
    let lowered := build policy original count overflow outer emit storage
    let selected := fun op => CpuRaw.sourceLeaf p (CpuLoweringExecution.tag op)
    let effect := fun s op => leaf p (selected op) s op
    let execute := fun s op => CpuGateBoundary.outcome (effect s op)
    let run := fun (ops : alloc.vec.Vec (CpuCommand G Usize Coefficients)) initial =>
      executeChecked execute (alloc.vec.Vec.deref ops).val initial
    let cold := HostSnapshot.invoke (admit prior) old key (fun _ => ownedBuild) prior run
    let warm := HostSnapshot.invoke (admit now) (some (key, owner)) key (fun _ => ownedBuild) now run
    (∀ s op, (callbacks p).call_mut s op = .ok (effect s op)) →
    count = some slots →
    ownedBuild.map (fun plan => plan.val) = lowered →
    ownedBuild = .ok owner →
    cold = (some (key, owner), executeChecked execute owner.val prior) ∧
    warm = (some (key, owner), executeChecked execute owner.val now) ∧
    CpuRaw.sourceRoute p .sequential = some (p, .planned) ∧
    (∀ op ∈ owner.val, selected op ≠ .invalidLowering) ∧
    ∃ chunks, (Refinement.collect policy original).mapM emit = .ok chunks ∧
      chunks.flatten = owner.val ∧
      (Refinement.collect policy original).flatMap Block.payload = original ∧
      try_gates (callbacks p) (alloc.vec.Vec.deref owner) now ⦃ raw =>
        let published := publicResult planes host width translate (CpuGateBoundary.executePlanTail raw)
        CpuGateBoundary.executePlanTail raw = warm.2 ∧
        sourceDiscard (CpuGateBoundary.executePlanTail raw) = warm.2.map (fun _ => ()) ∧
        published = publicResult planes host width translate warm.2 ∧
        (published = match executeChecked execute chunks.flatten now with
          | .error first => .error (translate first)
          | .ok state =>
            let (re, im) := planes state
            ((host (re.length * width)).mapError translate).map (fun _ => re.zipWith Prod.mk im)) ∧
        match raw.1 with
        | .Err first => published = .error (translate first)
        | .Ok () =>
          ∀ rows, published = .ok rows →
          ∀ (n : Nat) (source : G → Cell n → Cell n → Rat)
            (coeff : G → Fusion.Matrix CpuMixedSource.ComplexRat)
            (factor : G → Basis n → Rat × Rat) (fmt : GateRoundoff.Format)
            (localRound : State n → CpuCommand G Usize Coefficients → Rat),
          let ideal := CpuLoweringExecution.idealCommand (M := Coefficients) source target coeff
          let matrix := storedCommand source target get factor
          let observe := fun s => readPlane (n := n) (planes s)
          n < 2^UScalarTy.Usize.numBits →
          ((planes now).1.length = 2^n ∧ (planes now).2.length = 2^n) →
          (∀ g ∈ original, policy g = .notDiagonal true → f64 = false →
            (target g).val < n ∧
              source g = CpuMixedSource.exactPairMatrix (target g) (coeff g)) →
          LocalStores effect observe (fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n)
            (fun x y op => Writes f64 fmt source target get factor x y (localRound x op) op) owner.val now →
          ∀ out : Cell n,
            ∃ amp, rows[out.1.val]? = some amp ∧
              |(if out.2 then amp.2 else amp.1) - (original.foldl (fun v g =>
                GateRoundoff.act (source g) v) (observe now)) out| ≤
                ((origins (Refinement.collect policy original) chunks).foldl
                  (charge matrix ideal effect observe localRound) (now, fun _ => 0)).2 out ⦄ := by
  dsimp only
  intro live sized representation ready
  let effect := fun s op => leaf p (CpuRaw.sourceLeaf p (CpuLoweringExecution.tag op)) s op
  have built := representation.symm
  rw [ready] at built
  have calls := same_plan_current_input key old ownedBuild owner miss ready admit prior now
    priorAdmission currentAdmission
    (fun ops s => executeChecked (fun st op => CpuGateBoundary.outcome (effect st op))
      (alloc.vec.Vec.deref ops).val s)
  have data : (alloc.vec.Vec.deref owner).val = owner.val :=
    Slice.from_val owner.val owner.property
  rw [data] at calls
  have route : CpuRaw.sourceRoute p .sequential = some (p, .planned) := by
    rw [CpuRaw.cpu_raw_routes]
    rfl
  have fixed := built
  rw [sized] at fixed
  obtain ⟨chunks, each, sameOwner, covered, rust⟩ := run_on_built_owner policy original slots
    overflow _ _ storage owner fixed (callbacks p) effect live now
  have visits := GateOrder.generated_gate_driver (callbacks p) effect live
    (alloc.vec.Vec.deref owner) now
  have wellSelected : ∀ op ∈ owner.val,
      CpuRaw.sourceLeaf p (CpuLoweringExecution.tag op) ≠ .invalidLowering := by
    intro op member
    rw [← sameOwner] at member
    obtain ⟨block, cmds, builtBlock, liveOp⟩ := emitted_member _ _ _ each op member
    exact CpuLoweringExecution.accepted_block_uses_real_leaf p block _ _ _ _ _ cmds
      builtBlock op liveOp
  refine ⟨calls.1, calls.2, route, wellSelected, chunks, each, sameOwner, covered, ?_⟩
  apply WP.spec_mono (WP.spec_and rust visits)
  rintro raw ⟨actual, visited⟩
  rw [sameOwner] at actual
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [calls.2, actual]
  · rw [calls.2, actual]; rfl
  · rw [calls.2, actual]
  · rw [actual, observe_public_result, ← sameOwner]
    cases executeChecked (fun s op => CpuGateBoundary.outcome (effect s op)) chunks.flatten now <;>
      rfl
  · rcases raw with ⟨status, state⟩
    cases status with
    | Err first => rfl
    | Ok pass =>
      cases pass
      intro rows published n source coeff factor fmt localRound widthOK initial singles numeric out
      let ideal := CpuLoweringExecution.idealCommand (M := Coefficients) source target coeff
      let matrix := storedCommand source target get factor
      let observe := fun s => readPlane (n := n) (planes s)
      obtain ⟨order, idealOrder⟩ := chunks_in_source_order _ (fun v g => GateRoundoff.act (source g) v)
        (fun b v a => GateRoundoff.act (ideal b a) v) _ _
        (by
          intro b hb cmds made x
          rw [execute_fold, execute_fold]
          exact CpuLoweringExecution.emitted_section widthOK source target coeff _ b inner (assembled target get (multiply round))
            nonMatrix missing cmds x made (by
              intro kind narrow g inside
              obtain ⟨mem, family⟩ := fused_member policy original b hb kind g inside
              exact singles g mem family narrow)) each (observe now)
      rw [sameOwner] at order
      rw [covered] at idealOrder
      rw [data] at visited
      obtain ⟨shape, bound⟩ := charged matrix ideal effect observe
        (fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n) localRound
        (fun x y op => Writes (match (generalizing := false) p with | .f32 => false | .f64 => true)
          fmt source target get factor x y (localRound x op) op)
        (fun x y op => writes_error _ fmt source target get factor x y _ op)
        (origins (Refinement.collect policy original) chunks) now state (observe now)
        (fun _ => 0) initial (by simp) (by rw [order]; exact numeric)
        (by rw [order]; exact visited.symm)
      have publicFields := public_fields planes host width translate state rows published
      obtain ⟨amp, read, same⟩ := published_coordinate (planes state) shape out
      rw [idealOrder] at bound
      exact ⟨amp, publicFields ▸ read, same ▸ bound out⟩

-- This is the ordinary consumer, not an axiom-name assertion. Keep the
-- contract written here independently: exact ownership/ordered lowering,
-- current admission and precision, reached error or both public components.
example {K G E S F : Type} [DecidableEq K]
    (policy : G → Family) (original : List G) (target : G → Usize) (p : CpuRaw.Precision)
    (max slots : Nat) (overflow nonMatrix missing : E) (outer inner : Nat → Except E Unit)
    (get : G → Coefficients) (round : Rat → Rat)
    (storage : List (CpuCommand G Usize Coefficients) → Except E Unit)
    (owner : alloc.vec.Vec (CpuCommand G Usize Coefficients))
    (ownedBuild : Except E (alloc.vec.Vec (CpuCommand G Usize Coefficients)))
    (key : K) (old : HostSnapshot.Slot K (alloc.vec.Vec (CpuCommand G Usize Coefficients)))
    (miss : ∀ cached, old ≠ some (key, cached))
    (admit : S → HostSnapshot.Stage → Except E Unit)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S (CpuCommand G Usize Coefficients)
      (core.result.Result Unit E))
    (leaf : CpuRaw.Precision → CpuRaw.Leaf → S → CpuCommand G Usize Coefficients →
      core.result.Result Unit E × S)
    (prior now : S)
    (priorAdmission : HostSnapshot.admission HostSnapshot.sourceAdmission (admit prior) = .ok ())
    (currentAdmission : HostSnapshot.admission HostSnapshot.sourceAdmission (admit now) = .ok ())
    (planes : S → List Rat × List Rat) (host : Nat → Except E Unit)
    (width : Nat) (translate : E → F) :
    let targets := fun b : Block G => (b.payload.map target).foldl CpuPlannerRefinement.insertFirst []
    let f64 := match p with | .f32 => false | .f64 => true
    let emit := cpuBlock f64 targets inner (assembled target get (multiply round)) nonMatrix missing
    let count := CpuLoweringCount.checkedSlots max 0
      ((Refinement.collect policy original).map (CpuLoweringCount.slotsFor f64 target))
    let lowered := build policy original count overflow outer emit storage
    let selected := fun op => CpuRaw.sourceLeaf p (CpuLoweringExecution.tag op)
    let effect := fun s op => leaf p (selected op) s op
    let execute := fun s op => CpuGateBoundary.outcome (effect s op)
    let run := fun (ops : alloc.vec.Vec (CpuCommand G Usize Coefficients)) initial =>
      executeChecked execute (alloc.vec.Vec.deref ops).val initial
    let cold := HostSnapshot.invoke (admit prior) old key (fun _ => ownedBuild) prior run
    let warm := HostSnapshot.invoke (admit now) (some (key, owner)) key (fun _ => ownedBuild) now run
    (∀ s op, (callbacks p).call_mut s op = .ok (effect s op)) →
    count = some slots →
    ownedBuild.map (fun plan => plan.val) = lowered →
    ownedBuild = .ok owner →
    cold = (some (key, owner), executeChecked execute owner.val prior) ∧
    warm = (some (key, owner), executeChecked execute owner.val now) ∧
    CpuRaw.sourceRoute p .sequential = some (p, .planned) ∧
    (∀ op ∈ owner.val, selected op ≠ .invalidLowering) ∧
    ∃ chunks, (Refinement.collect policy original).mapM emit = .ok chunks ∧
      chunks.flatten = owner.val ∧
      (Refinement.collect policy original).flatMap Block.payload = original ∧
      try_gates (callbacks p) (alloc.vec.Vec.deref owner) now ⦃ raw =>
        let published := RawPublication.sourcePublish (.ok ())
          (fun _ => (CpuGateBoundary.executePlanTail raw).map planes) host width translate
        CpuGateBoundary.executePlanTail raw = warm.2 ∧
        sourceDiscard (CpuGateBoundary.executePlanTail raw) = warm.2.map (fun _ => ()) ∧
        published = publicResult planes host width translate warm.2 ∧
        (published = match executeChecked execute chunks.flatten now with
          | .error first => .error (translate first)
          | .ok state =>
            (((host ((planes state).1.length * width)).mapError translate).map
              (fun _ => List.zipWith Prod.mk (planes state).1 (planes state).2))) ∧
        match raw.1 with
        | .Err first => published = .error (translate first)
        | .Ok () =>
          ∀ rows, published = .ok rows →
          ∀ (n : Nat) (source : G → Cell n → Cell n → Rat)
            (coeff : G → Fusion.Matrix CpuMixedSource.ComplexRat)
            (factor : G → Basis n → Rat × Rat) (fmt : GateRoundoff.Format)
            (localRound : State n → CpuCommand G Usize Coefficients → Rat),
          let ideal := CpuLoweringExecution.idealCommand (M := Coefficients) source target coeff
          let matrix := storedCommand source target get factor
          let observe := fun s => readPlane (n := n) (planes s)
          n < 2^UScalarTy.Usize.numBits →
          ((planes now).1.length = 2^n ∧ (planes now).2.length = 2^n) →
          (∀ g ∈ original, policy g = .notDiagonal true → f64 = false →
            (target g).val < n ∧
              source g = CpuMixedSource.exactPairMatrix (target g) (coeff g)) →
          LocalStores effect observe (fun s => (planes s).1.length = 2^n ∧ (planes s).2.length = 2^n)
            (fun x y op => Writes f64 fmt source target get factor x y (localRound x op) op) owner.val now →
          ∀ out : Cell n,
            ∃ amp, rows[out.1.val]? = some amp ∧
              |(if out.2 then amp.2 else amp.1) - (original.foldl (fun v g =>
                GateRoundoff.act (source g) v) (observe now)) out| ≤
                ((origins (Refinement.collect policy original) chunks).foldl
                  (charge matrix ideal effect observe localRound) (now, fun _ => 0)).2 out ⦄ := by
  exact generated_plan_public_outcome policy original target p max slots overflow nonMatrix missing
    outer inner get round storage owner ownedBuild key old miss admit callbacks leaf prior now
    priorAdmission currentAdmission planes host width translate

open Lean Elab Command in
run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``copied_shape, ``slice_stores, ``slice_public_length,
      ``pair_stores, ``controlled_coordinates, ``rotation_store, ``cz_store, ``pauli_store,
      ``two_product_store, ``dense_store, ``permutation_store,
      ``direct_public_outcome, ``diagonal_action, ``assembled_columns, ``live_assembled,
      ``generated_sections, ``generated_plan_public_outcome, ``observe_public_result,
      ``early_public_refusal] do
    let axioms ← Lean.collectAxioms endpoint
    unless axioms.all allowed.contains do
      throwError "unexpected axiom in CPU public result at {endpoint}: {axioms.toList}"
  Lean.logInfo "CPU lowered outcome: cache, Rust traversal and public result checked"

end CpuPlannedOutcome
