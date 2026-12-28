import CpuLoweringCount
import CircuitOrderSpec
import Refinement

namespace CpuLoweringSetup
open PlanModel NativePlan CircuitOrderSpec

-- Separate success semantics: traverse immutable per-block sections,
-- then concatenate; do not rewrite their internal ordering.
private theorem emit_flatten {G C E : Type} (emit : Block G → Except E (List C))
    (blocks : List (Block G)) (prior : List C) :
    executeChecked (cpuAppend emit) blocks prior =
      ((blocks.mapM emit).map fun chunks => prior ++ chunks.flatten) := by
  induction blocks generalizing prior with
  | nil => simp [executeChecked, Except.map, List.mapM, List.mapM.loop, Pure.pure, Except.pure]
  | cons block rest ih =>
    cases result : emit block with
    | error err => simp [executeChecked, cpuAppend, List.mapM, List.mapM.loop, result,
        Bind.bind, Except.bind, Except.map]
    | ok chunk =>
      change ((cpuAppend emit prior block).bind
        (executeChecked (cpuAppend emit) rest)) = _
      rw [show cpuAppend emit prior block = .ok (prior ++ chunk) by
        simp [cpuAppend, result, Bind.bind, Except.bind, Pure.pure, Except.pure]]
      change executeChecked (cpuAppend emit) rest (prior ++ chunk) = _
      rw [ih]
      simp [List.mapM_cons, result, Bind.bind, Except.bind, Pure.pure, Except.pure]
      cases rest.mapM emit <;> simp [Except.map]

-- Local allocation request bytes are already checked. Failure prevents
-- all next-layer work in the projected ordinary Result path.
theorem cpu_reserve_request (max bytes count : Nat) (overflow : E)
    (alloc : Nat → Nat → Except E Unit) (fits : count * bytes ≤ max) :
    cpuReserve max bytes count overflow alloc = alloc count (count * bytes) := by
  simp [cpuReserve, fits]

theorem cpu_reserve_overflow (max bytes count : Nat) (overflow : E)
    (alloc : Nat → Nat → Except E Unit) (outside : max < count * bytes) :
    cpuReserve max bytes count overflow alloc = .error overflow := by
  simp [cpuReserve, Nat.not_le.mpr outside]

theorem count_before_allocation {G C E : Type} (overflow : E)
    (outer : Nat → Except E Unit) (emit : Block G → Except E (List C)) (blocks : List (Block G))
    (storage : List C → Except E Unit) :
    cpuPublish (cpuLower none overflow outer emit blocks) storage = .error overflow := rfl

theorem outer_before_blocks {G C E : Type} (slots : Nat) (overflow err : E)
    (outer : Nat → Except E Unit) (emit : Block G → Except E (List C)) (blocks : List (Block G))
    (storage : List C → Except E Unit) (reject : outer slots = .error err) :
    cpuPublish (cpuLower (some slots) overflow outer emit blocks) storage = .error err := by
  simp [cpuPublish, cpuLower, reject, Bind.bind, Except.bind]

theorem first_lowered_block_failure {G C E : Type} (slots : Nat) (overflow err : E)
    (outer : Nat → Except E Unit) (emit : Block G → Except E (List C))
    (pref suffix : List (Block G)) (bad : Block G) (middle : List C)
    (storage : List C → Except E Unit) (reserved : outer slots = .ok ())
    (passed : executeChecked (cpuAppend emit) pref [] = .ok middle)
    (failed : emit bad = .error err) :
    cpuPublish (cpuLower (some slots) overflow outer emit (pref ++ bad :: suffix)) storage =
      .error err := by
  have first : cpuAppend emit middle bad = .error err := by
    simp [cpuAppend, failed, Bind.bind, Except.bind]
  have stop : (pref ++ bad :: suffix).foldlM (cpuAppend emit) [] = .error err :=
    checked_first_error (cpuAppend emit) pref suffix bad [] middle err passed first
  simp only [cpuPublish, cpuLower, reserved, Bind.bind, Except.bind, stop]

theorem f64_expands_original {G T M E : Type} (targets : Block G → List T)
    (reserve : Nat → Except E Unit) (compose : Block G → T → Except Unit (Option M))
    (nonMatrix missing : E) (b : Block G) (fused : b.kind = .fused) :
    cpuBlock true targets reserve compose nonMatrix missing b =
      .ok (b.payload.map CpuCommand.original) := by
  simp [cpuBlock, fused, f64Expansion, fusedSource]

theorem f32_first_target_failure {G T M E : Type} (targets : Block G → List T)
    (reserve : Nat → Except E Unit) (compose : Block G → T → Except Unit (Option M))
    (nonMatrix missing : E) (b : Block G) (fused : b.kind = .fused)
    (pref suffix : List T) (bad : T) (middle : List (CpuCommand G T M))
    (order : targets b = pref ++ bad :: suffix) (reserved : reserve (targets b).length = .ok ())
    (passed : executeChecked (cpuTarget (compose b) nonMatrix missing) pref [] = .ok middle)
    (absent : compose b bad = .error () ∨ compose b bad = .ok none) :
    cpuBlock false targets reserve compose nonMatrix missing b =
      .error (match compose b bad with | .error () => nonMatrix | _ => missing) := by
  have stopped {err : E} (first : cpuTarget (compose b) nonMatrix missing middle bad = .error err) :
      (targets b).foldlM (cpuTarget (G := G) (compose b) nonMatrix missing) [] = .error err := by
    rw [order]
    exact checked_first_error (cpuTarget (compose b) nonMatrix missing) pref suffix bad
      [] middle err passed first
  rcases absent with invalid | empty
  · have first : cpuTarget (compose b) nonMatrix missing middle bad = .error nonMatrix := by
      simp [cpuTarget, invalid]
    simp [cpuBlock, fused, reserved, invalid, Bind.bind, Except.bind, stopped first]
  · have first : cpuTarget (compose b) nonMatrix missing middle bad = .error missing := by
      simp [cpuTarget, empty]
    simp [cpuBlock, fused, reserved, empty, Bind.bind, Except.bind, stopped first]

/-- f32 uses the target-matrix element layout for its inner reserve. A
    refusal is local to that branch, before any target callback. -/
theorem f32_assembly_uses_matrix_layout {G T M E : Type} (targets : Block G → List T)
    (sizeOf : CpuStorageItem → Nat) (max : Nat) (sizeOverflow nonMatrix missing err : E)
    (inner : Nat → Nat → Except E Unit) (compose : Block G → T → Except Unit (Option M))
    (b : Block G) (fused : b.kind = .fused)
    (fit : (targets b).length * sizeOf .fusedTargetMatrix ≤ max)
    (refused : inner (targets b).length ((targets b).length * sizeOf .fusedTargetMatrix) = .error err) :
    cpuBlock false targets (fun n => cpuReserve max (sizeOf cpuAssemblyItem) n sizeOverflow inner)
      compose nonMatrix missing b = .error err := by
  simp [cpuBlock, fused, cpuAssemblyItem, cpuReserve, fit, refused, Bind.bind, Except.bind]

theorem f32_reserve_before_targets {G T M E : Type} (targets : Block G → List T)
    (reserve : Nat → Except E Unit) (compose : Block G → T → Except Unit (Option M))
    (nonMatrix missing err : E) (b : Block G) (fused : b.kind = .fused)
    (failed : reserve (targets b).length = .error err) :
    cpuBlock false targets reserve compose nonMatrix missing b = .error err := by
  simp [cpuBlock, fused, failed, Bind.bind, Except.bind]

/-- If every observed per-block call succeeds in the actual order, the
    cold path returns that exact concatenation after checking its storage.
    The actual producer/callback equations are required independently. -/
private theorem accepted_immutable_of_chunks {G T C E : Type} [DecidableEq T]
    (f64 : Bool) (targetOf : G → T) (parts : List (Block G)) (source : List G)
    (max bytes : Nat) (countOverflow bytesOverflow : E)
    (alloc : Nat → Nat → Except E Unit) (emit : Block G → Except E (List C))
    (storage : List C → Except E Unit) (chunks : List (List C))
    (partition : parts.flatMap Block.payload = source)
    (live : ∀ b ∈ parts, b.payload ≠ []) (word : source.length ≤ max)
    (byteFit : (parts.map (CpuLoweringCount.slotsFor f64 targetOf)).sum * bytes ≤ max)
    (reserved : let slots := (parts.map (CpuLoweringCount.slotsFor f64 targetOf)).sum
      alloc slots (slots * bytes) = .ok ())
    (emitted : parts.mapM emit = .ok chunks) (measured : storage chunks.flatten = .ok ()) :
    cpuPublish
      (cpuLower (CpuLoweringCount.checkedSlots max 0 (parts.map (CpuLoweringCount.slotsFor f64 targetOf)))
        countOverflow (fun n => cpuReserve max bytes n bytesOverflow alloc) emit parts) storage =
      .ok chunks.flatten := by
  have sizing := (CpuLoweringCount.accepted_source_count_fits f64 targetOf parts source max
    partition live word).2
  dsimp only at reserved
  rw [sizing]
  have result : parts.foldlM (cpuAppend emit) [] = .ok chunks.flatten := by
    have shape := emit_flatten emit parts []
    rw [emitted] at shape
    simpa [executeChecked, Except.map] using shape
  simp [cpuPublish, cpuLower, cpuReserve, byteFit, reserved, result, measured,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- The real planner projection's blocks and the results of lowering each
    block are paired during traversal. A separately supplied sequence of
    sections is not needed to relate the invocation to the source circuit. -/
theorem built_commands_from_collected {G C E : Type} (policy : G → Family)
    (source : List G) (slots : Nat) (overflow : E)
    (outer : Nat → Except E Unit) (emit : Block G → Except E (List C))
    (storage : List C → Except E Unit) (owned : List C)
    (built : cpuPublish
      (cpuLower (some slots) overflow outer emit (Refinement.collect policy source))
      storage = .ok owned) :
    ∃ chunks, (Refinement.collect policy source).mapM emit = .ok chunks ∧
      chunks.flatten = owned ∧
      (Refinement.collect policy source).flatMap Block.payload = source := by
  have covered : (Refinement.collect policy source).flatMap Block.payload = source := by
    rw [Refinement.collected, PlanModel.source_order]
  have walk := emit_flatten emit (Refinement.collect policy source) []
  cases alloc : outer slots with
  | error err => simp [cpuPublish, cpuLower, alloc, Bind.bind, Except.bind] at built
  | ok ready =>
    cases ready
    cases lowered : (Refinement.collect policy source).mapM emit with
    | error failed =>
      simp [lowered, Except.map, executeChecked] at walk
      simp [cpuPublish, cpuLower, alloc, Bind.bind, Except.bind, walk] at built
    | ok chunks =>
      simp [lowered, Except.map, executeChecked] at walk
      cases measured : storage chunks.flatten with
      | error err =>
        simp [cpuPublish, cpuLower, alloc, Bind.bind, Except.bind, walk, measured] at built
      | ok passed =>
        cases passed
        have owns : chunks.flatten = owned := by
          simpa [cpuPublish, cpuLower, alloc, Bind.bind, Except.bind, walk, measured,
            Pure.pure, Except.pure] using built
        exact ⟨chunks, rfl, owns, covered⟩

/-- The selected CPU block conversion is part of the same publication
    theorem, not a replacement effect that could choose its own ordering. -/
theorem accepted_immutable_cpu_slice {G T M E : Type} [DecidableEq T]
    (f64 : Bool) (targetOf : G → T) (parts : List (Block G)) (source : List G)
    (max : Nat) (sizeOf : CpuStorageItem → Nat)
    (countOverflow sizeOverflow nonMatrix missing : E)
    (outer inner : Nat → Nat → Except E Unit)
    (compose : Block G → T → Except Unit (Option M))
    (storage : List (CpuCommand G T M) → Except E Unit)
    (chunks : List (List (CpuCommand G T M)))
    (partition : parts.flatMap Block.payload = source)
    (live : ∀ b ∈ parts, b.payload ≠ []) (word : source.length ≤ max) :
    let operationBytes := sizeOf .loweredOperation
    let slots := parts.map (CpuLoweringCount.slotsFor f64 targetOf)
    let targets := fun b : Block G => (b.payload.map targetOf).foldl CpuPlannerRefinement.insertFirst []
    let emit := cpuBlock f64 targets (fun n => cpuReserve max (sizeOf cpuAssemblyItem) n sizeOverflow inner)
      compose nonMatrix missing
    let reserve := fun n => cpuReserve max (sizeOf cpuLoweredItem) n sizeOverflow outer
    slots.sum * operationBytes ≤ max →
    outer slots.sum (slots.sum * operationBytes) = .ok () →
    parts.mapM emit = .ok chunks →
    storage chunks.flatten = .ok () →
    cpuPublish (cpuLower (CpuLoweringCount.checkedSlots max 0 slots) countOverflow reserve emit parts)
      storage = .ok chunks.flatten := by
  dsimp only
  intro bytes ready each safe
  exact accepted_immutable_of_chunks f64 targetOf parts source max (sizeOf .loweredOperation)
    countOverflow
    sizeOverflow outer _ storage chunks partition live word bytes ready each safe

#print axioms first_lowered_block_failure
#print axioms f32_first_target_failure
#print axioms f32_assembly_uses_matrix_layout
#print axioms f64_expands_original
#print axioms accepted_immutable_cpu_slice
end CpuLoweringSetup

namespace CpuLoweringSetup
open NativePlan

/-- The observed Rust request is an element count. The typed refusal
    retains the computed bytes, independently of any allocation message. -/
theorem actual_reserve_refusal (max bytes count : Nat) (overflow : E)
    (denied : Nat → A → E) (tryExact : Nat → Except A Unit) (err : A)
    (fit : count * bytes ≤ max) (refused : tryExact count = .error err) :
    cpuReserveRust max bytes count overflow denied tryExact =
      .error (denied (count * bytes) err) := by
  simp [cpuReserveRust, cpuReserve, fit, refused, Except.mapError]

theorem actual_reserve_overflow (max bytes count : Nat) (overflow : E)
    (denied : Nat → A → E) (tryExact : Nat → Except A Unit)
    (tooLarge : max < count * bytes) :
    cpuReserveRust max bytes count overflow denied tryExact = .error overflow := by
  simp [cpuReserveRust, cpuReserve, Nat.not_le.mpr tooLarge]

#print axioms actual_reserve_refusal
#print axioms actual_reserve_overflow
end CpuLoweringSetup
