import CpuLoweringSetup
import CpuMixedExecution

/-! The data visible to the CPU's real translated driver is a read-only
slice of the exactly returned immutable command list. Primitive stores,
FP and allocation take place outside this abstract view boundary. -/
namespace CpuLoweringExecution
open Aeneas Aeneas.Std GateLoop GateLoop.simulator.cpu.sequence
open NativePlan CpuMixedSchedule

def tag : CpuCommand G T M → CpuRaw.Lowered
  | .diagonal _ => .diagonal
  | .original _ => .singleGate
  | .packed _ _ => .singleMatrix
  | .barrier _ => .barrier

-- A successful target fold appends exactly one command for each target,
-- in order, with the matrix returned by that target's own callback.
private theorem packed_commands (compose : T → Except Unit (Option M)) (nonMatrix missing : E)
    (targets : List T) (before after : List (CpuCommand G T M))
    (made : targets.foldlM (cpuTarget compose nonMatrix missing) before = .ok after) :
    ∃ suffix, after = before ++ suffix ∧ List.Forall₂
      (fun t op => ∃ m, compose t = .ok (some m) ∧ op = .packed t m) targets suffix := by
  induction targets generalizing before with
  | nil => exact ⟨[], by simpa using (Except.ok.inj made).symm, .nil⟩
  | cons t tail ih =>
    cases callback : compose t with
    | error err => cases err; simp [cpuTarget, callback, Bind.bind, Except.bind] at made
    | ok result =>
      cases result with
      | none => simp [cpuTarget, callback, Bind.bind, Except.bind] at made
      | some matrix =>
        obtain ⟨suffix, eq, rest⟩ := ih (before ++ [.packed t matrix])
          (by simpa [cpuTarget, callback, Bind.bind, Except.bind] using made)
        exact ⟨.packed t matrix :: suffix, by simpa using eq, .cons ⟨matrix, callback, rfl⟩ rest⟩

/-- For either admitted precision, the actual checked lowered branch and
    the construction choose compatible tags, not an unreachable arm. -/
theorem accepted_block_uses_real_leaf
    (p : CpuRaw.Precision) (b : PlanModel.Block G) (targets : PlanModel.Block G → List T)
    (reserve : Nat → Except E Unit) (compose : PlanModel.Block G → T → Except Unit (Option M))
    (nonMatrix missing : E) (out : List (CpuCommand G T M))
    (accepted : cpuBlock (match p with | .f32 => false | .f64 => true)
      targets reserve compose nonMatrix missing b = .ok out) :
    ∀ op ∈ out, CpuRaw.sourceLeaf p (tag op) ≠ .invalidLowering := by
  intro op member
  rw [CpuRaw.cpu_raw_lowered]
  cases p <;> cases kind : b.kind
  case f32.fused =>
    cases ready : reserve (targets b).length with
    | error err => simp [cpuBlock, kind, ready, Bind.bind, Except.bind] at accepted
    | ok u =>
      cases u
      obtain ⟨suffix, eq, paired⟩ := packed_commands (compose b) nonMatrix missing (targets b) [] out
        (by simpa [cpuBlock, kind, ready, Bind.bind, Except.bind] using accepted)
      simp only [eq, List.nil_append] at member
      have tags (ts : List T) (ops : List (CpuCommand G T M))
          (pairs : List.Forall₂ (fun t cmd => ∃ m, compose b t = .ok (some m) ∧
            cmd = CpuCommand.packed t m) ts ops) (mem : op ∈ ops) : tag op = .singleMatrix := by
        induction pairs with
        | nil => simp at mem
        | cons head _ ih =>
          obtain ⟨m, _, rfl⟩ := head
          rcases List.mem_cons.mp mem with rfl | later
          · rfl
          · exact ih later
      simp [tags _ _ paired member, CpuRaw.expectedLeaf]
  case f64.fused =>
    simp [cpuBlock, kind] at accepted
    subst out
    rcases List.mem_map.mp member with ⟨g, _, rfl⟩
    simp [tag, CpuRaw.expectedLeaf]
  all_goals
    simp [cpuBlock, kind] at accepted
    subst out
    simp at member
    subst op
    simp [tag, CpuRaw.expectedLeaf]

/-- Borrow the owned lowered vector with the standard Aeneas Vec deref
    used at the checked Rust boundary; no slice or capacity oracle is
    supplied separately. Each reached numeric callback remains conditional. -/
theorem observed_on_published_slice {G A E S : Type} {n : Nat} (precision : CpuRaw.Precision)
    (owned : alloc.vec.Vec A) (sections : List (PlanModel.Block G × List A))
    (assembled : owned.val = sections.flatMap Prod.snd)
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (observe : S → State n) (step : State n → A → State n)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (stores : ∀ start op changed, effect start op = (.Ok (), changed) →
      observe changed = step (observe start) op)
    (initial : S) (gates : List G)
    (sourceOrder : sections.flatMap (fun s => s.1.payload) = gates)
    (source : G → Cell n → Cell n → ℚ) (lowered : A → Cell n → Cell n → ℚ)
    (gain : A → ℚ) (localRound : State n → A → ℚ)
    (exactChunk : ∀ s ∈ sections, ∀ x,
      s.2.foldl (fun v a => GateRoundoff.act (lowered a) v) x =
        s.1.payload.foldl (fun v g => GateRoundoff.act (source g) v) x)
    (numeric : ∀ finish, GateOrder.visit effect initial (sections.flatMap Prod.snd) = (.Ok (),finish) →
      ReachedBounds lowered step gain localRound (sections.flatMap Prod.snd) (observe initial)) :
    let ops := alloc.vec.Vec.deref owned
    ops.val = sections.flatMap Prod.snd ∧
    CpuRaw.sourceRoute precision .sequential = some (precision, .planned) ∧
      try_gates inst ops initial ⦃ result =>
        match result.1 with
        | .Err err => CpuGateBoundary.executePlanTail result = .error err
        | .Ok () =>
          CpuGateBoundary.executePlanTail result = .ok result.2 ∧
          ∀ out, |observe result.2 out -
            (gates.foldl (fun v g => GateRoundoff.act (source g) v) (observe initial)) out| ≤
            reachedBudget step gain localRound (sections.flatMap Prod.snd) (observe initial) 0 ⦄ := by
  let ops := alloc.vec.Vec.deref owned
  have data : ops.val = sections.flatMap Prod.snd :=
    (Slice.from_val owned.val owned.property).trans assembled
  have checked := CpuMixedSource.source_actual_lowered_observed precision inst effect
    observe step live stores ops initial gates sections data.symm sourceOrder source lowered
    gain localRound exactChunk (by simpa only [data] using numeric)
  refine ⟨data, checked.1, ?_⟩
  apply WP.spec_mono checked.2
  rintro ⟨status, final⟩ actual
  cases status with
  | Err _ => exact actual
  | Ok done =>
    cases done
    rw [data] at actual
    exact actual

/-- The same borrowed owner returns the first failing callback's error;
    the private state after that callback is not a success result. -/
theorem first_failure_on_owned {A E S : Type}
    (owned : alloc.vec.Vec A) (pref suffix : List A) (bad : A)
    (order : owned.val = pref ++ bad :: suffix)
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (initial before : S) (error : E)
    (passed : CircuitOrderSpec.executeChecked (fun s a => CpuGateBoundary.outcome (effect s a))
      pref initial = .ok before)
    (first : CpuGateBoundary.outcome (effect before bad) = .error error) :
    try_gates inst (alloc.vec.Vec.deref owned) initial ⦃ raw =>
      CpuGateBoundary.executePlanTail raw = .error error ⦄ := by
  apply CpuMixedSource.source_actual_lowered_first_failure inst effect live _ initial before
    pref suffix bad error _ passed first
  exact (Slice.from_val owned.val owned.property).trans order


open CpuMixedSource CpuPlannerRefinement PlanModel
open scoped BigOperators

-- Each column is the action on that basis vector. This definition is used
-- for an entire diagonal run or a barrier, never for a rounded matrix.
def sequenceRows {n : Nat} (source : G → Cell n → Cell n → Rat) :
    List G → Cell n → Cell n → Rat
  | [] => fun i j => if i = j then 1 else 0
  | g :: gs => fun i j => ∑ k, sequenceRows source gs i k * source g k j

theorem sequence_action {n : Nat} (source : G → Cell n → Cell n → Rat)
    (gs : List G) (x : State n) :
    GateRoundoff.act (sequenceRows source gs) x =
      gs.foldl (fun v g => GateRoundoff.act (source g) v) x := by
  induction gs generalizing x with
  | nil => funext i; simp [sequenceRows, GateRoundoff.act]
  | cons g gs ih =>
    rw [List.foldl_cons, ← ih]
    funext i
    simp only [GateRoundoff.act, sequenceRows, Finset.sum_mul, Finset.mul_sum, mul_assoc]
    rw [Finset.sum_comm]

-- The reference packed column is selected from this section before any
-- cast or rounded multiplication. The native command retains its own M.
noncomputable def idealCommand {n : Nat} (source : G → Cell n → Cell n → Rat)
    (target : G → Usize) (coeff : G → Fusion.Matrix ComplexRat)
    (b : Block G) : CpuCommand G Usize M → Cell n → Cell n → Rat
  | .diagonal gs => sequenceRows source gs
  | .barrier barrier => sequenceRows source barrier.payload
  | .original g => source g
  | .packed t _ =>
    let gates := b.payload.map fun g => (target g, coeff g)
    exactPairMatrix t (Fusion.sequenceMatrix ((Fusion.select t gates).map Prod.snd))

theorem emitted_section {G M E : Type} {n : Nat}
    (width : n < 2^UScalarTy.Usize.numBits) (source : G → Cell n → Cell n → Rat)
    (target : G → Usize) (coeff : G → Fusion.Matrix ComplexRat)
    (wide : Bool) (b : Block G) (reserve : Nat → Except E Unit)
    (compose : Block G → Usize → Except Unit (Option M))
    (nonMatrix missing : E) (ops : List (CpuCommand G Usize M)) (s : State n) :
    let targets := fun block : Block G => (block.payload.map target).foldl insertFirst []
    cpuBlock wide targets reserve compose nonMatrix missing b = .ok ops →
    (b.kind = .fused → wide = false → ∀ g ∈ b.payload,
      (target g).val < n ∧ source g = exactPairMatrix (target g) (coeff g)) →
    ops.foldl (fun v a => GateRoundoff.act (idealCommand source target coeff b a) v) s =
      b.payload.foldl (fun v g => GateRoundoff.act (source g) v) s := by
  intro targets made single
  cases kind : b.kind
  case fused =>
    cases wide with
    | true =>
      simp only [cpuBlock, kind, ite_true, Refinement.f64_exec_source_order, Except.ok.injEq] at made
      subst ops
      rw [List.foldl_map]
      rfl
    | false =>
      cases ready : reserve (targets b).length with
      | error err => simp [cpuBlock, kind, ready, Bind.bind, Except.bind] at made
      | ok =>
        obtain ⟨suffix, eq, paired⟩ := packed_commands (compose b) nonMatrix missing (targets b) [] ops
          (by simpa [cpuBlock, kind, ready, Bind.bind, Except.bind] using made)
        let encode := fun g => (target g, coeff g)
        let gs := b.payload.map encode
        have coverage := first_targets_membership (b.payload.map target) [] (by simp)
        have valid (t : Usize) (ht : t ∈ targets b) : t.val < n := by
          obtain ⟨g, hg, rfl⟩ := List.mem_map.mp ((coverage.2 t).mp ht |>.resolve_left (by simp))
          exact (single kind rfl g hg).1
        have fold (ts : List Usize) (cmds : List (CpuCommand G Usize M))
            (pairs : List.Forall₂ (fun t op => ∃ m, compose b t = .ok (some m) ∧
              op = CpuCommand.packed t m) ts cmds)
            (subset : ∀ t ∈ ts, t ∈ targets b) (x : State n) :
            referenceView width (cmds.foldl
              (fun v a => GateRoundoff.act (idealCommand source target coeff b a) v) x) =
              Fusion.runGrouped ts gs (referenceView width x) := by
          induction pairs generalizing x with
          | nil => rfl
          | @cons t op ts cmds head _ ih =>
            obtain ⟨m, _, rfl⟩ := head
            rw [List.foldl_cons, ih (fun u hu => subset u (List.mem_cons_of_mem t hu)),
              idealCommand, referenceView_pair_action width t (valid t (subset t (by simp)))]
            rfl
        apply referenceView_injective width
        rw [eq, List.nil_append, fold _ _ paired (fun _ h => h)]
        have covers : ∀ g ∈ gs, g.1 ∈ targets b := by
          intro g hg
          obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hg
          exact (coverage.2 _).2 (.inr (List.mem_map_of_mem ha))
        rw [Fusion.grouped_execution_eq_source _ _ _ coverage.1 covers]
        unfold Fusion.run
        rw [List.foldl_map]
        symm
        apply view_fold
        intro x g hg
        obtain ⟨ok, action⟩ := single kind rfl g hg
        rw [action, referenceView_pair_action width _ ok]
  all_goals
    simp [cpuBlock, kind] at made
    subst ops
    simp only [List.foldl_cons, List.foldl_nil, idealCommand, sequence_action]

#print axioms emitted_section

#print axioms accepted_block_uses_real_leaf
#print axioms observed_on_published_slice
#print axioms first_failure_on_owned
end CpuLoweringExecution
