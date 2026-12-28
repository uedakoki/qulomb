import CpuInitialExecution
import Lean.Util.CollectAxioms

open Aeneas Aeneas.Std GateLoop GateLoop.simulator.cpu.sequence
open CpuMixedSource CpuMixedSchedule FusionAssembly
open scoped BigOperators

-- Consume the equality, not just the name: the surviving target matrices
-- are applied in source order, and the conclusion covers all coordinates.
example {M : Type*} (entries : List (Usize × M)) (re im : M → Plane)
    (first : M) (rest : List M) {n : Nat} (target : Usize) (valid : target.val < n)
    (selected : ((entries.filter fun x => x.1 == target).map Prod.snd) = first :: rest)
    (x : State n) :
    let next := fun i : Nat => rest[i]?.getD first
    let cols := fun c : Fin 2 =>
      exactColumn (re ∘ next) (im ∘ next) (column (re first) (im first) c) rest.length
    let original := (Fusion.select target
      (entries.map fun x => (x.1, storedMatrix (re x.2) (im x.2)))).map Prod.snd
    GateRoundoff.act (pairRows valid (matrix (columnPlane cols false) (columnPlane cols true))) x =
      GateRoundoff.act (exactPairMatrix target (Fusion.sequenceMatrix original)) x := by
  dsimp only
  rw [f32_exact_chosen_target entries re im first rest target valid selected]

-- A checked target's numeric postcondition, not merely the symbolic column
-- equality above: the same packed matrix feeds the real pair application.
open CpuPairRefinement CpuScalarRoundoff in
open CpuDenseRoundoff (Nearest checkedFormat radius) in
example {G F B M T : Type} [Inhabited T]
    (copy : core.marker.Copy M)
    (gi : core.ops.function.Fn F G (Option (Usize × M)))
    (mi : core.ops.function.Fn B (M × M) M)
    (get : F) (multiply : B) (gate : G → Usize × M) (mul : M → M → M)
    (xs : Slice G) (target : Usize) (first : M) (rest : List M) (re im : M → Plane)
    (hget : ∀ g ∈ xs.val, gi.call get g = .ok (some (gate g)))
    (hmul : ∀ later earlier, mi.call multiply (later, earlier) = .ok (mul later earlier))
    (source : (((xs.val.map gate).filter fun x => x.1 == target).map Prod.snd) = first :: rest)
    (binade : ℤ) (lo : -126 ≤ binade) (hi : binade ≤ 127) (r : ℚ → Option ℚ)
    (prim : Nearest .f32 r (radius .f32 binade))
    (signed : ∀ x, r (-x) = (r x).map Neg.neg)
    (gain product : Nat → ℚ) :
    let count := rest.length
    let next := fun k : Nat => rest[k]?.getD first
    let running := prefixProduct mul first rest
    let f := checkedFormat .f32 binade lo hi r prim
    let E := GateRoundoff.total gain (fun _ => 8*f.quantum) 0 count
    (∀ k < count, 0 ≤ gain k) →
    (∀ k < count, ∀ o, ∑ j, |matrix (re (next k)) (im (next k)) o j| ≤ gain k) →
    (∀ k < count, 4*product k + 7*f.quantum ≤ f.radius) →
    (∀ k < count, ∀ (c : Fin 2) o j,
      |matrix (re (next k)) (im (next k)) o j * column (re (running k)) (im (running k)) c j| ≤ product k) →
    (∀ k < count, ∀ (c : Fin 2) (o : Lane),
      NativeFusionAssembly.entry r (re (next k)) (im (next k)) (re (running k)) (im (running k))
        (o.val / 2) c (o.val % 2 != 0) =
      some (column (re (mul (next k) (running k))) (im (mul (next k) (running k))) c o)) →
    ∀ {n q : Nat} (hq : q < n) (_sameTarget : target.val = q)
      (pairCopy : core.marker.Copy T) {C : Type}
      (pairInst : core.ops.function.Fn C (PairValues T) (PairValues T))
      (applyMatrix : M → C) (model : M → PairValues T → PairValues T)
      (decode : T → ℚ) (stride : Usize) (_hstride : stride.val = 2^q)
      (reState imState : Slice T) (_hre : reState.val.length = 2^n) (_him : imState.val.length = 2^n)
      (amplitudeBound K : ℚ),
    let matrixValue := running count
    let initial := decodeState decode (reState.val, imState.val) (n := n)
    let original := (Fusion.select target
      ((xs.val.map gate).map fun x => (x.1, storedMatrix (re x.2) (im x.2)))).map Prod.snd
    0 ≤ amplitudeBound →
    (∀ a, pairInst.call (applyMatrix matrixValue) a = .ok (model matrixValue a)) →
    (∀ i, |initial i| ≤ amplitudeBound) →
    (∀ block off i j, |matrix (re matrixValue) (im matrixValue) i j *
      initial (readPairCell hq block off j)| ≤ K) →
    (∀ (block : Fin (2^(n-(q+1)))) (off : Fin (2^q)) (i : Lane),
      let low := PairIndex.encode (block.val, 0, off)
      let high := PairIndex.encode (block.val, 1, off)
      let inputs := Array.make 2#usize [amplitude (reState.val, imState.val) low,
        amplitude (reState.val, imState.val) high]
      ∀ y, applyPair r (re matrixValue) (im matrixValue) (pairColumn decode inputs) i = some y →
        pairColumn decode (model matrixValue inputs) i = y) →
    4*K + 6*f.quantum ≤ f.radius →
    (do
      let assembled ← QulombPair.simulator.fusion.assembly.order.compose_target copy gi mi xs target get multiply
      match assembled with
      | .Ok (some packed) =>
        QulombPair.simulator.cpu.kernels.pair.apply pairCopy pairInst reState imState stride (applyMatrix packed)
      | _ => Aeneas.Std.Result.fail .panic)
    ⦃ final => ∀ out, |decodeState decode (final.1.val, final.2.val) out -
      GateRoundoff.act (exactPairMatrix target (Fusion.sequenceMatrix original))
        initial out| ≤ 7*f.quantum + 4*E*amplitudeBound ⦄ :=
  f32_assembly_feeds_pair copy gi mi get multiply gate mul xs target first rest re im hget hmul
    source binade lo hi r prim signed gain product

-- A typed Rust failure is the error at the first failing callback; the
-- remaining lowered suffix does not run and no partial state is returned.
example {A E S : Type}
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : S → A → core.result.Result Unit E × S)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (owner : alloc.vec.Vec A) (initial before : S) (pref suffix : List A) (bad : A) (error : E)
    (order : owner.val = pref ++ bad :: suffix)
    (passed : CircuitOrderSpec.executeChecked (fun s a => CpuGateBoundary.outcome (effect s a))
      pref initial = .ok before)
    (first : CpuGateBoundary.outcome (effect before bad) = .error error) :
    try_gates inst (alloc.vec.Vec.deref owner) initial ⦃ raw =>
      CpuGateBoundary.executePlanTail raw = .error error ⦄ :=
  CpuLoweringExecution.first_failure_on_owned owner pref suffix bad order inst effect live
    initial before error passed first

private def nativeF64 : CpuRaw.Precision → Bool
  | .f32 => false
  | .f64 => true

private theorem flatten_snd (sections : List (G × List A)) :
    (sections.map Prod.snd).flatten = sections.flatMap Prod.snd := by
  induction sections with
  | nil => rfl
  | cons s tail ih => simp [List.flatMap_cons, ih]

-- Consume the exact checked setup result in the numeric contract. Only
-- the released Rust representation is a premise, not the owner's expected contents.
open NativePlan in
theorem observed_from_checked_setup {G T M E S : Type} [DecidableEq T] {n : Nat}
    (precision : CpuRaw.Precision)
    (targetOf : G → T) (max : Nat) (sizeOf : CpuStorageItem → Nat)
    (countOverflow sizeOverflow nonMatrix missing : E)
    (outer inner : Nat → Nat → Except E Unit)
    (compose : PlanModel.Block G → T → Except Unit (Option M))
    (storage : List (CpuCommand G T M) → Except E Unit)
    (sections : List (PlanModel.Block G × List (CpuCommand G T M)))
    (owner : alloc.vec.Vec (CpuCommand G T M))
    (gates : List G) (sourceOrder : sections.flatMap (fun s => s.1.payload) = gates)
    (nonempty : ∀ s ∈ sections, s.1.payload ≠ []) (word : gates.length ≤ max)
    (inst : core.ops.function.FnMut S (CpuCommand G T M) (core.result.Result Unit E))
    (effect : S → CpuCommand G T M → core.result.Result Unit E × S)
    (observe : S → State n) (step : State n → CpuCommand G T M → State n)
    (live : ∀ s a, inst.call_mut s a = .ok (effect s a))
    (stores : ∀ before op after, effect before op = (.Ok (), after) →
      observe after = step (observe before) op)
    (initial : S)
    (source : G → Cell n → Cell n → ℚ) (lowered : CpuCommand G T M → Cell n → Cell n → ℚ)
    (gain : CpuCommand G T M → ℚ) (localRound : State n → CpuCommand G T M → ℚ)
    (localLaw : ∀ s ∈ sections, ∀ x,
      s.2.foldl (fun v a => GateRoundoff.act (lowered a) v) x =
        s.1.payload.foldl (fun v g => GateRoundoff.act (source g) v) x)
    (numeric : ∀ finish, GateOrder.visit effect initial (sections.flatMap Prod.snd) = (.Ok (), finish) →
      ReachedBounds lowered step gain localRound (sections.flatMap Prod.snd) (observe initial)) :
    let f64 := nativeF64 precision
    let parts := sections.map Prod.fst
    let chunks := sections.map Prod.snd
    let slots := parts.map (CpuLoweringCount.slotsFor f64 targetOf)
    let targets := fun b : PlanModel.Block G =>
      (b.payload.map targetOf).foldl CpuPlannerRefinement.insertFirst []
    let emit := cpuBlock f64 targets (fun n => cpuReserve max (sizeOf cpuAssemblyItem) n sizeOverflow inner)
      compose nonMatrix missing
    let reserve := fun n => cpuReserve max (sizeOf cpuLoweredItem) n sizeOverflow outer
    slots.sum * sizeOf .loweredOperation ≤ max →
    outer slots.sum (slots.sum * sizeOf .loweredOperation) = .ok () →
    parts.mapM emit = .ok chunks →
    storage chunks.flatten = .ok () →
    cpuPublish (cpuLower (CpuLoweringCount.checkedSlots max 0 slots) countOverflow reserve emit parts)
      storage = .ok owner.val →
    (alloc.vec.Vec.deref owner).val = sections.flatMap Prod.snd ∧
    CpuRaw.sourceRoute precision .sequential = some (precision, .planned) ∧
      try_gates inst (alloc.vec.Vec.deref owner) initial ⦃ raw =>
        match raw.1 with
        | .Err err => CpuGateBoundary.executePlanTail raw = .error err
        | .Ok () =>
          CpuGateBoundary.executePlanTail raw = .ok raw.2 ∧
          ∀ out, |observe raw.2 out -
            (gates.foldl (fun v g => GateRoundoff.act (source g) v) (observe initial)) out| ≤
            reachedBudget step gain localRound (sections.flatMap Prod.snd) (observe initial) 0 ⦄ := by
  dsimp only
  intro byteFit ready each measured actual
  have order : (sections.map Prod.fst).flatMap PlanModel.Block.payload = gates := by
    simpa only [List.flatMap_map, Function.comp_def] using sourceOrder
  have every : ∀ b ∈ sections.map Prod.fst, b.payload ≠ [] := by
    intro b member
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp member
    exact nonempty s hs
  have emitted := CpuLoweringSetup.accepted_immutable_cpu_slice (nativeF64 precision)
    targetOf (sections.map Prod.fst) gates max sizeOf countOverflow sizeOverflow nonMatrix
    missing outer inner compose storage (sections.map Prod.snd) order every word
    byteFit ready each measured
  have contents := (Except.ok.inj (actual.symm.trans emitted)).trans (flatten_snd sections)
  exact CpuLoweringExecution.observed_on_published_slice precision owner sections contents
    inst effect observe step live stores initial gates sourceOrder source lowered gain localRound
    localLaw numeric

#print axioms observed_from_checked_setup


-- In both precisions, consume the actual initial-state composition into the
-- Immutable owned slice, including the ordinary success/typed-error tail.
open InitialStateHandoff HostStateNumbers in
example {A E S : Type} (rn : Rat → Rat) (p : InitialStateHandoff.Precision)
    (n : Nat) (input : DecodedInput) (values : List Amp)
    (shape : input.length = n) (same : input.mapM id = some values)
    (within : ∀ a ∈ values, tooLarge p a = false) (a b c : Rat)
    (terms : ScalarAngle.close ((values.map (localMass rn p)).sum)
      (InitialStateHandoff.mass values) a)
    (residual : ScalarAngle.close (ledger rn (0,0) (reachedJobs rn p (0,0) values)) 0 b)
    (last : let out := (reachedJobs rn p (0,0) values).foldl (step rn) (0,0)
      ScalarAngle.close (rn (sourceFinish rn out - 1)) (HostStateNumbers.mass out - 1) c)
    (reserve : Bool → Nat → Except E Unit)
    (state : CpuRaw.Precision → List Rat × List Rat → S)
    (observe : S → CpuRaw.Precision × (List Rat × List Rat))
    (representation : ∀ precision planes, observe (state precision planes) = (precision, planes))
    (realReady : reserve false (values.map Prod.fst).length = .ok ())
    (imagReady : reserve true (values.map Prod.snd).length = .ok ())
    (owner : alloc.vec.Vec A)
    (callbacks : CpuRaw.Precision → core.ops.function.FnMut S A (core.result.Result Unit E))
    (effect : CpuRaw.Precision → S → A → core.result.Result Unit E × S) :
    let k := match p with
      | .f32 => CpuRaw.Precision.f32
      | .f64 => CpuRaw.Precision.f64
    let z := InitialStateHandoff.mass values
    let e := a+b+c
    (∀ s g, (callbacks k).call_mut s g = .ok (effect k s g)) →
    (1 - tolerance p + e ≤ z ∧ z ≤ 1 + tolerance p - e) →
    let initial := state k (values.map Prod.fst, values.map Prod.snd)
    runInput rn p p n input true (CpuInitialExecution.sourceCopy p reserve state) = .ok initial ∧
    observe initial = (k, (values.map Prod.fst, values.map Prod.snd)) ∧
    CpuRaw.sourceRoute k .sequential = some (k, .planned) ∧
    try_gates (callbacks k) (alloc.vec.Vec.deref owner) initial ⦃ raw =>
      CpuGateBoundary.executePlanTail raw =
        CircuitOrderSpec.executeChecked (fun s g => CpuGateBoundary.outcome (effect k s g))
          owner.val initial ⦄ := by
  cases p <;> exact CpuInitialExecution.admitted_array_to_owned_gates rn _ n input values
    shape same within a b c terms residual last reserve state observe representation
      realReady imagReady owner callbacks effect

-- Require the real-first and imaginary-after-real failure cases in addition
-- to the preceding successful materialization/loop check.
open InitialStateHandoff in
example {A E S : Type} (rn : Rat → Rat) (p : InitialStateHandoff.Precision)
    (n : Nat) (input : DecodedInput) (real imag : List Rat)
    (admitted : prepared rn p p n input true = .ok (real, imag))
    (reserve : Bool → Nat → Except E Unit)
    (state : CpuRaw.Precision → List Rat × List Rat → S)
    (owner : alloc.vec.Vec A) (inst : core.ops.function.FnMut S A (core.result.Result Unit E))
    (error : E) :
    let start := runInput rn p p n input true (CpuInitialExecution.sourceCopy p reserve state)
    (reserve false real.length = .error error ∨
      (reserve false real.length = .ok () ∧ reserve true imag.length = .error error)) →
    start = .error (.inr error) ∧
    CpuInitialExecution.executeAfterCopy start owner inst = .ok (.error (.inr error)) :=
  CpuInitialExecution.copy_refusal_before_gates rn p n input (real, imag) admitted
    reserve state owner inst error

-- Keep the successful branch on the same real driver: the refusal check
-- must not leave the other branch of this small execution boundary unchecked.
open InitialStateHandoff in
example {A E S : Type} (initial : S) (owner : alloc.vec.Vec A)
    (inst : core.ops.function.FnMut S A (core.result.Result Unit E)) :
    CpuInitialExecution.executeAfterCopy (.ok initial) owner inst = (do
      let out ← try_gates inst (alloc.vec.Vec.deref owner) initial
      .ok ((CpuGateBoundary.executePlanTail out).mapError (Sum.inr : E → Outcome ⊕ E))) := rfl

-- These additional endpoints require the fourth argument's generated actual
-- gate loop and typed checks above, separate from the three-argument lane.
run_cmd do
  let endpoints := #[``CpuMixedSource.f32_assembly_feeds_pair,
    ``CpuLoweringExecution.first_failure_on_owned, ``observed_from_checked_setup,
    ``CpuInitialExecution.admitted_array_to_owned_gates, ``CpuInitialExecution.copy_refusal_before_gates]
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for checked in endpoints do
    let axioms ← Lean.collectAxioms checked
    let extra := axioms.filter (fun ax => !allowed.contains ax)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom at CPU gate-driver endpoint {checked}: {extra.toList}"
    Lean.logInfo m!"CPU gate-driver endpoint {checked}: {axioms.toList}"
  Lean.logInfo "CPU initial-state gate driver: axiom allowlist checked"
