import NativeCpuOwnedUnitary
import OwnedRawHost
import CircuitOrderSpec

namespace CpuOwnedUnitary

open RawPublication

abbrev Amplitude := Rat × Rat

/-- Row-major matrix as supplied at the declared target positions. -/
structure Matrix where
  targets : List Nat
  coefficient : Nat → Amplitude

def rank (g : Matrix) := 2^g.targets.length

def liftIndex (g : Matrix) (basis column : Nat) :=
  NativeDensityCell.replaceBits basis column g.targets

def localRow (g : Matrix) (basis : Nat) :=
  NativeDensityCell.extractBits basis g.targets

/-- The finite sum of columns 0 through n-1, in source order. -/
def sumColumns : Nat → (Nat → Amplitude) → Amplitude
  | 0, _ => (0, 0)
  | n+1, f =>
    let a := sumColumns n f
    (a.1 + (f n).1, a.2 + (f n).2)

private theorem sum_congr {n : Nat} {f g : Nat → Amplitude} (eq : ∀ i < n, f i = g i) :
    sumColumns n f = sumColumns n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumColumns, ih (fun i hi => eq i (by omega)), eq n (by omega)]

private theorem sum_single (n j : Nat) (f : Nat → Amplitude)
    (off : ∀ i < n, j ≠ i → f i = (0,0)) :
    sumColumns n f = if j < n then f j else (0,0) := by
  induction n with
  | zero => simp [sumColumns]
  | succ n ih =>
    rw [sumColumns, ih (fun i hi => off i (by omega))]
    by_cases h : j = n
    · simp [h, Rat.zero_add]
    · rw [off n (by omega) h]
      simp [show (j < n+1) ↔ (j < n) by omega, Rat.add_zero]

def applyExact (g : Matrix) (input : Nat → Amplitude) (basis : Nat) : Amplitude :=
  sumColumns (rank g) fun col =>
    ScalarAngle.phaseMul (g.coefficient (localRow g basis * rank g + col))
      (input (liftIndex g basis col))

theorem source_slot (g : Matrix) (basis : Nat) :
    NativeCpuOwnedUnitary.diagonalSlot basis g.targets =
      localRow g basis * rank g + localRow g basis := by
  unfold NativeCpuOwnedUnitary.diagonalSlot rank localRow
  rw [UnitaryProof.packed]
  have bound := GpuDensityLayout.source_pack_in_range basis g.targets
  generalize NativeDensityCell.extractBits basis g.targets = i at *
  generalize g.targets.length = n at *
  match n with
  | 1 =>
    have : i = 0 ∨ i = 1 := by omega
    rcases this with rfl | rfl <;> rfl
  | 2 =>
    have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    rcases this with rfl | rfl | rfl | rfl <;> rfl
  | 0 | _+3 => rfl

theorem generic_source_address (g : Matrix) (basis column : Nat)
    (distinct : g.targets.Nodup) :
    NativeCpuOwnedUnitary.genericAddress (liftIndex g basis 0) column g.targets =
      liftIndex g basis column := by
  unfold NativeCpuOwnedUnitary.genericAddress liftIndex
  rw [UnitaryProof.same_cpu_gpu_columns _ distinct, UnitaryProof.column_replacement]

theorem two_target_source_address (base a b : Nat) :
    NativeCpuOwnedUnitary.twoAddresses base a b =
      [0,1,2,3].map (fun col => NativeCpuOwnedUnitary.genericAddress base col [a,b]) := by
  rfl

def diagonal (g : Matrix) : Prop :=
  ∀ i j, i < rank g → j < rank g → i ≠ j → g.coefficient (i * rank g + j) = (0, 0)

theorem same_basis (g : Matrix) (basis : Nat) (distinct : g.targets.Nodup) :
    liftIndex g basis (localRow g basis) = basis := by
  unfold liftIndex localRow
  apply Nat.eq_of_testBit_eq
  intro q
  by_cases member : q ∈ g.targets
  · obtain ⟨j, hj, eq⟩ := List.getElem_of_mem member
    rw [← eq, GpuDensityLayout.source_replace_selected _ _ _ distinct ⟨j,hj⟩]
    exact GpuDensityLayout.source_pack_selected _ _ ⟨j,hj⟩
  · exact GpuDensityLayout.source_replace_other _ _ _ _ member

theorem diagonal_reaches_same_action (g : Matrix) (input : Nat → Amplitude) (basis : Nat)
    (ordered : g.targets.Nodup) (h : diagonal g) :
    ScalarAngle.phaseMul (g.coefficient (NativeCpuOwnedUnitary.diagonalSlot basis g.targets))
      (input basis) = applyExact g input basis := by
  have rowValid : localRow g basis < rank g := by
    unfold localRow rank
    exact GpuDensityLayout.source_pack_in_range _ _
  rw [source_slot]
  unfold applyExact
  rw [sum_single _ (localRow g basis), ite_eq_left rowValid]
  · rw [same_basis g basis ordered]
  · intro col valid other
    rw [h _ _ rowValid valid other]
    simp [ScalarAngle.phaseMul, Rat.zero_mul] <;> grind

/-- Take the same owned gate at its original position in the selected Rust run,
not a reconstructed matrix or a phase from another occurrence. -/
theorem planned_matrix_phase (policy : Matrix → PlanModel.Family)
    (program : List Matrix) (cursor : Nat) (starts : cursor < program.length)
    (basis j : Nat)
    (within : j < (NativePlan.next policy program[cursor] (program.drop (cursor+1))).1.payload.length) :
    let block := (NativePlan.next policy program[cursor] (program.drop (cursor+1))).1
    (program[cursor+j]?).map (fun g => g.coefficient (localRow g basis * rank g + localRow g basis)) =
      some (block.payload[j].coefficient
        (NativeCpuOwnedUnitary.diagonalSlot basis block.payload[j].targets)) := by
  dsimp only
  have segment := (Refinement.active_segment policy program cursor starts).2.2.1
  generalize heq : (NativePlan.next policy program[cursor] (program.drop (cursor+1))).1 = b at *
  have getter : program[cursor+j]? = b.payload[j]? := by
    have k : j < cursor + b.payload.length - cursor := by omega
    rw [segment, List.getElem?_take_of_lt k, List.getElem?_drop]
  rw [getter, List.getElem?_eq_getElem within, Option.map_some, source_slot]

/-- The reference must read the actual original matrix at the source's
row-major slot and the same spectator column. It is not a comparison
between two paths that both call the reference under test. -/
theorem generic_source_row (g : Matrix) (input : Nat → Amplitude) (basis : Nat)
    (distinct : g.targets.Nodup) :
    applyExact g input basis =
      sumColumns (rank g) fun col =>
        ScalarAngle.phaseMul
          (g.coefficient (NativeCpuOwnedUnitary.coefficientSlot (localRow g basis) (rank g) col))
          (input (NativeCpuOwnedUnitary.genericAddress (liftIndex g basis 0) col g.targets)) := by
  unfold applyExact NativeCpuOwnedUnitary.coefficientSlot
  apply sum_congr
  intro col _
  rw [generic_source_address g basis col distinct]

/-- Sole source choice of the shared callback traversal. The existing
GateOrder proof of the forward body supplies the driver semantics. -/
theorem source_visits_forward (gates : List G) :
    NativeCpuOwnedUnitary.gateWalk gates = gates := rfl

theorem source_direct_order (gates : List Matrix) (input : Nat → Amplitude) :
    (NativeCpuOwnedUnitary.gateWalk gates).foldl (fun state g => applyExact g state) input =
      CircuitOrderSpec.execute (fun state g => applyExact g state) gates input := by
  rw [source_visits_forward, CircuitOrderSpec.execute_fold]

/-- Classification is on the stored payload, before a CPU precision cast.
More than two targets are an inventory barrier, not a gate rejection. -/
theorem ordered_route (arity : Nat) (small : arity ≤ 2) :
    PlanModel.contract (NativeCpuOwnedUnitary.ownerRoute true arity) = .diagonal := by
  simp [NativeCpuOwnedUnitary.ownerRoute, small, PlanModel.contract]

theorem larger_keeps_generic_gate (arity : Nat) (large : 2 < arity) :
    PlanModel.contract (NativeCpuOwnedUnitary.ownerRoute true arity) = .inventoryBarrier := by
  simp [NativeCpuOwnedUnitary.ownerRoute, Nat.not_le.mpr large, PlanModel.contract]

-- For stored coefficients as exact numbers, a diagonal block accumulates
-- phases in source order and reads/writes the original basis only once.
def phaseFold (gates : List Matrix) (input : Nat → Amplitude) (basis : Nat) : Amplitude :=
  ScalarAngle.phaseMul
    (gates.foldl (fun total g => ScalarAngle.phaseMul total
      (g.coefficient (NativeCpuOwnedUnitary.diagonalSlot basis g.targets))) (1, 0))
    (input basis)

private theorem phase_assoc (a b c : Amplitude) :
    ScalarAngle.phaseMul (ScalarAngle.phaseMul a b) c =
      ScalarAngle.phaseMul a (ScalarAngle.phaseMul b c) := by
  apply Prod.ext <;> simp [ScalarAngle.phaseMul] <;> grind

private theorem phase_comm (a b : Amplitude) :
    ScalarAngle.phaseMul a b = ScalarAngle.phaseMul b a := by
  apply Prod.ext <;> simp [ScalarAngle.phaseMul] <;> grind

private theorem fold_phase (phase : Matrix → Amplitude) (gs : List Matrix)
    (acc x : Amplitude) :
    ScalarAngle.phaseMul (gs.foldl (fun p g => ScalarAngle.phaseMul p (phase g)) acc) x =
      gs.foldl (fun p g => ScalarAngle.phaseMul (phase g) p) (ScalarAngle.phaseMul acc x) := by
  induction gs generalizing acc with
  | nil => rfl
  | cons g tail ih =>
    simp only [List.foldl_cons, ih]
    rw [phase_comm acc, phase_assoc]

private theorem exact_fold_at_basis (gs : List Matrix) (basis : Nat)
    (input : Nat → Amplitude) (admitted : ∀ g ∈ gs, g.targets.Nodup ∧ diagonal g) :
    gs.foldl (fun value g => ScalarAngle.phaseMul
      (g.coefficient (NativeCpuOwnedUnitary.diagonalSlot basis g.targets)) value) (input basis) =
      (gs.foldl (fun state g => applyExact g state) input) basis := by
  induction gs generalizing input with
  | nil => rfl
  | cons g tail ih =>
    simp only [List.foldl_cons]
    have hg := admitted g (List.mem_cons_self ..)
    rw [diagonal_reaches_same_action g input basis hg.1 hg.2]
    exact ih (applyExact g input) (fun t ht => admitted t (List.mem_cons_of_mem g ht))

theorem exact_diagonal_block (gs : List Matrix) (basis : Nat)
    (input : Nat → Amplitude) (admitted : ∀ g ∈ gs, g.targets.Nodup ∧ diagonal g) :
    phaseFold gs input basis =
      CircuitOrderSpec.execute (fun state g => applyExact g state) gs input basis := by
  unfold phaseFold
  rw [fold_phase, CircuitOrderSpec.execute_fold]
  rw [show ScalarAngle.phaseMul (1,0) (input basis) = input basis by
    apply Prod.ext <;> simp [ScalarAngle.phaseMul] <;> grind]
  exact exact_fold_at_basis gs basis input admitted

-- The typed composition uses the same source-selected blocks, including
-- non-diagonal barriers.  For the latter this exact reference leaves the
-- generic finite/rounding realization as a separate proof obligation.
def blockAction (input : Nat → Amplitude) (block : PlanModel.Block Matrix) : Nat → Amplitude :=
  if block.kind = .diagonal then phaseFold block.payload input
  else CircuitOrderSpec.execute (fun state g => applyExact g state) block.payload input

theorem exact_mixed_plan (program : List Matrix) (storedDiagonal : Matrix → Bool)
    (initial : Nat → Amplitude) (basis : Nat)
    (admitted : ∀ g, storedDiagonal g = true → g.targets.Nodup ∧ diagonal g) :
    let policy := fun g => NativeCpuOwnedUnitary.ownerRoute (storedDiagonal g) g.targets.length
    ((Refinement.collect policy program).foldl blockAction initial) basis =
      CircuitOrderSpec.execute (fun state g => applyExact g state) program initial basis := by
  let policy := fun g => NativeCpuOwnedUnitary.ownerRoute (storedDiagonal g) g.targets.length
  change ((Refinement.collect policy program).foldl blockAction initial) basis = _
  have agreement : ∀ (n : Nat) (program : List Matrix), program.length = n →
      ∀ (initial : Nat → Amplitude),
      (Refinement.collect policy program).foldl blockAction initial =
        CircuitOrderSpec.execute (fun state g => applyExact g state) program initial := by
    intro n
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro program hlen initial
      cases program with
      | nil => simp [Refinement.collect, CircuitOrderSpec.execute]
      | cons g gs =>
        rw [Refinement.collect, List.foldl_cons]
        let step := NativePlan.next policy g gs
        have shorter : step.2.length < (g :: gs).length :=
          (Refinement.source_cursor_contract policy g gs).2.2
        rw [ih step.2.length (Nat.lt_of_lt_of_le shorter (Nat.le_of_eq hlen)) step.2 rfl]
        have partition : step.1.payload ++ step.2 = g :: gs :=
          (Refinement.source_cursor_contract policy g gs).2.1
        have blockEq : blockAction initial step.1 =
            CircuitOrderSpec.execute (fun state g => applyExact g state) step.1.payload initial := by
          unfold blockAction
          split
          next selected =>
            apply funext
            intro k
            apply exact_diagonal_block
            intro m mem
            have hk : PlanModel.contract (policy g) = .diagonal := by
              change (NativePlan.next policy g gs).1.kind = .diagonal at selected
              rw [Refinement.next_matches_contract] at selected
              cases h : PlanModel.contract (policy g) <;>
                simp [PlanModel.next, h] at selected ⊢
            have dm := (Refinement.does_not_cross_boundary policy g gs .diagonal hk (Or.inl rfl)).1 m mem
            apply admitted
            have sameKind : PlanModel.contract (policy m) = .diagonal := by
              simpa [PlanModel.membership] using dm
            cases flag : storedDiagonal m
            · cases one : (m.targets.length == 1) <;>
                simp [policy, NativeCpuOwnedUnitary.ownerRoute, flag, one, PlanModel.contract] at sameKind
            · rfl
          next _ => rfl
        change CircuitOrderSpec.execute (fun state g => applyExact g state) step.2
          (blockAction initial step.1) = _
        rw [blockEq]
        simp only [CircuitOrderSpec.execute_fold]
        rw [← List.foldl_append, partition]
  exact congrFun (agreement program.length program rfl initial) basis

/-- The ordinary raw zip receives both returned components at the same basis.
This exact arithmetic theorem is not an optimized/direct floating-point
bit-equality claim. Allocation and host ABI are separate prerequisites. -/
theorem published_mixed_plan (program : List Matrix) (storedDiagonal : Matrix → Bool)
    (input : Nat → Amplitude) (n i : Nat) (active : i < 2^n)
    (admitted : ∀ g, storedDiagonal g = true → g.targets.Nodup ∧ diagonal g) :
    let policy := fun g => NativeCpuOwnedUnitary.ownerRoute (storedDiagonal g) g.targets.length
    let result := (Refinement.collect policy program).foldl
      blockAction input
    let re := List.ofFn (n := 2^n) (fun k => (result k.val).1)
    let im := List.ofFn (n := 2^n) (fun k => (result k.val).2)
    let run : Unit → Except Unit (List Rat × List Rat) := fun _ => .ok (re, im)
    ∃ host, sourcePublish (.ok ()) run (fun _ => .ok ()) 2 id = .ok host ∧
      host.length = 2^n ∧
      host[i]? = some (CircuitOrderSpec.execute (fun state g => applyExact g state) program input i) := by
  dsimp only
  let policy := fun g => NativeCpuOwnedUnitary.ownerRoute (storedDiagonal g) g.targets.length
  let result := (Refinement.collect policy program).foldl
      blockAction input
  let re := List.ofFn (n := 2^n) (fun k => (result k.val).1)
  let im := List.ofFn (n := 2^n) (fun k => (result k.val).2)
  obtain ⟨host, published, len, atIndex⟩ :=
    RawPublication.published_shape_and_basis (.ok ())
      (fun _ => (.ok (re, im) : Except Unit _)) (fun _ => .ok ()) id () re im
      2 n i rfl rfl rfl (by simp [re]) (by simp [im]) active
  refine ⟨host, published, len, ?_⟩
  have formula : result i =
      CircuitOrderSpec.execute (fun state g => applyExact g state) program input i :=
    by
      dsimp only [result]
      exact exact_mixed_plan program storedDiagonal input i admitted
  simpa [re, im, ← formula, result] using atIndex

/-- Connection to the current ordered worker's first typed refusal.  The
prefix and call failure are real leaf/refinement premises, not rollback. -/
theorem ordered_failure_no_publication
    (step : (List A × List A) → G → Except E (List A × List A))
    (pref tail : List G) (failed : G) (initial current : List A × List A)
    (fault : E) (reserve : Nat → Except E Unit) (translate : E → F) (width : Nat)
    (prefixOk : CircuitOrderSpec.executeChecked step pref initial = .ok current)
    (firstRejection : step current failed = .error fault) :
    sourcePublish (.ok initial)
      (fun state => CircuitOrderSpec.executeChecked step
        (NativeCpuOwnedUnitary.gateWalk (pref ++ failed :: tail)) state)
      reserve width translate = .error (translate fault) := by
  rw [source_visits_forward]
  exact RawPublication.kernel_failure_skips_materialization _ _ _ _ _ _
    (CircuitOrderSpec.checked_first_error step pref tail failed initial current fault
      prefixOk firstRejection)

-- Inverse image of the Rust stores. Each base gathers the two planes once
-- before any row writes. The row arithmetic may round after every operation.
section
variable {F : Type}

private def baseOf (targets : List Nat) (x : Nat) :=
  NativeDensityCell.replaceBits x 0 targets

private theorem same_block (targets : List Nat) (distinct : targets.Nodup) (x col : Nat) :
    baseOf targets (UnitaryProof.cpuInsert (baseOf targets x) col targets) = baseOf targets x := by
  unfold baseOf
  rw [UnitaryProof.same_cpu_gpu_columns _ distinct, UnitaryProof.column_replacement]
  apply Nat.eq_of_testBit_eq
  intro q
  by_cases h : q ∈ targets
  · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem h
    rw [GpuDensityLayout.source_replace_selected _ _ _ distinct ⟨j,hj⟩,
      GpuDensityLayout.source_replace_selected _ _ _ distinct ⟨j,hj⟩]
  · simp only [GpuDensityLayout.source_replace_other _ _ _ _ h]

-- The zero-target guard and the row subscript jointly select one writer.
theorem writer (targets : List Nat) (distinct : targets.Nodup) (base row x : Nat) :
    ((∀ q ∈ targets, base.testBit q = false) ∧ row < 2^targets.length ∧
      UnitaryProof.cpuInsert base row targets = x) ↔
    base = NativeDensityCell.replaceBits x 0 targets ∧
      row = NativeDensityCell.extractBits x targets := by
  constructor
  · rintro ⟨clear, within, rfl⟩
    rw [UnitaryProof.cpu_insert_matches_spec _ distinct _ _ clear,
      GpuDensityLayout.source_pack_after_replace _ _ _ distinct within]
    refine ⟨Nat.eq_of_testBit_eq ?_, rfl⟩
    intro q
    by_cases h : q ∈ targets
    · rw [clear q h]
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem h
      simp [GpuDensityLayout.source_replace_selected _ _ _ distinct ⟨j,hj⟩]
    · simp only [GpuDensityLayout.source_replace_other _ _ _ _ h]
  · rintro ⟨rfl, rfl⟩
    refine ⟨?_, GpuDensityLayout.source_pack_in_range _ _, ?_⟩
    · intro q h
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem h
      simpa using GpuDensityLayout.source_replace_selected x 0 targets distinct ⟨j,hj⟩
    · rw [UnitaryProof.same_cpu_gpu_columns _ distinct, UnitaryProof.column_replacement]
      exact same_basis ⟨targets, fun _ => (0,0)⟩ x distinct

def storeBlock (targets : List Nat) (zero : F) (add sub mul : F → F → F)
    (matrix state : Nat → F × F) (base x : Nat) :=
  if baseOf targets x = base then
    UnitaryProof.cpuRow base (NativeDensityCell.extractBits x targets)
      (2^targets.length) targets zero add sub mul matrix state
  else state x

-- No other base can change any saved column, regardless of traversal order.
private theorem untouched (targets : List Nat) (zero : F) (add sub mul : F → F → F)
    (matrix state : Nat → F × F) (bases : List Nat) (x : Nat)
    (outside : baseOf targets x ∉ bases) :
    bases.foldl (storeBlock targets zero add sub mul matrix) state x = state x := by
  induction bases generalizing state with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.mem_cons, not_or] at outside
    rw [List.foldl_cons, ih _ outside.2]
    simp [storeBlock, outside.1]

theorem in_place_rows (targets : List Nat) (distinct : targets.Nodup)
    (zero : F) (add sub mul : F → F → F) (matrix input : Nat → F × F)
    (n x : Nat) (valid : ∀ q ∈ targets, q < n) (inside : x < 2^n) :
    (List.range (2^n)).foldl (storeBlock targets zero add sub mul matrix) input x =
      UnitaryProof.cpuRow (NativeDensityCell.replaceBits x 0 targets)
        (NativeDensityCell.extractBits x targets) (2^targets.length) targets
        zero add sub mul matrix input := by
  let base := baseOf targets x
  have mem : base ∈ List.range (2^n) :=
    List.mem_range.mpr (GpuDensityLayout.source_replace_in_register _ _ _ _ valid inside)
  obtain ⟨before, after, split⟩ := List.append_of_mem mem
  have unique := List.nodup_range (n := 2^n)
  rw [split, List.nodup_append, List.nodup_cons] at unique
  have early : base ∉ before := fun h => unique.2.2 base h base (by simp) rfl
  rw [split, List.foldl_append, List.foldl_cons, untouched _ _ _ _ _ _ _ _ x unique.2.1.1]
  rw [storeBlock]
  simp only [show baseOf targets x = base from rfl, ↓reduceIte]
  let current := before.foldl (storeBlock targets zero add sub mul matrix) input
  have saved : (fun c => current (UnitaryProof.cpuInsert base c targets)) =
      (fun c => input (UnitaryProof.cpuInsert base c targets)) := by
    funext col
    apply untouched
    rw [same_block targets distinct x col]
    exact early
  unfold UnitaryProof.cpuRow
  dsimp only [current] at saved
  rw [saved]
  rfl
end

-- Specialize the storage theorem to exact arithmetic, keeping the source
-- column order and the original spectator bits in every matrix product.
theorem in_place_exact (g : Matrix) (distinct : g.targets.Nodup)
    (input : Nat → Amplitude) (n x : Nat)
    (valid : ∀ q ∈ g.targets, q < n) (inside : x < 2^n) :
    (List.range (2^n)).foldl
      (storeBlock g.targets 0 (· + ·) (· - ·) (· * ·) g.coefficient) input x =
      applyExact g input x := by
  rw [in_place_rows _ distinct _ _ _ _ _ _ _ _ valid inside,
    generic_source_row g input x distinct]
  unfold UnitaryProof.cpuRow
  let m := fun c => g.coefficient (localRow g x * rank g + c)
  let v := fun c => input (NativeCpuOwnedUnitary.genericAddress (liftIndex g x 0) c g.targets)
  suffices ∀ k, (List.range k).foldl (fun acc c =>
      NativeUnitary.update (· + ·) (· - ·) (· * ·) acc (m c) (v c)) (0, 0) =
      sumColumns k fun c => ScalarAngle.phaseMul (m c) (v c) from this (rank g)
  intro k
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [List.range_succ, List.foldl_append, sumColumns, ih]
    apply Prod.ext <;> simp [NativeUnitary.update, ScalarAngle.phaseMul, Rat.add_comm]

def inPlace (n : Nat) (input : Nat → Amplitude) (g : Matrix) :=
  (List.range (2^n)).foldl
    (storeBlock g.targets 0 (· + ·) (· - ·) (· * ·) g.coefficient) input

/-- Only compare allocated coordinates. An arbitrary value outside the
    register cannot enter a later gate, even when the target list changes. -/
theorem in_place_program (n : Nat) (program : List Matrix)
    (valid : ∀ g ∈ program, g.targets.Nodup ∧ ∀ q ∈ g.targets, q < n)
    (actual ideal : Nat → Amplitude) (same : ∀ i < 2^n, actual i = ideal i)
    (x : Nat) (inside : x < 2^n) :
    program.foldl (inPlace n) actual x =
      CircuitOrderSpec.execute (fun state g => applyExact g state) program ideal x := by
  induction program generalizing actual ideal with
  | nil => exact same x inside
  | cons g gs ih =>
    obtain ⟨distinct, range⟩ := valid g (by simp)
    rw [List.foldl_cons, CircuitOrderSpec.execute]
    apply ih (fun k h => valid k (List.mem_cons_of_mem _ h))
    intro i hi
    rw [inPlace, in_place_exact _ distinct _ _ _ range hi]
    apply sum_congr
    intro col _
    rw [same (liftIndex g i col) (GpuDensityLayout.source_replace_in_register n i col _ range hi)]

theorem shared_exact (g : Matrix) (distinct : g.targets.Nodup)
    (input : Nat → Amplitude) (n x : Nat)
    (valid : ∀ q ∈ g.targets, q < n) (inside : x < 2^n) :
    NativeUnitary.execute (2^n) (rank g) x (g.targets.map (1 <<< ·))
      0 (· + ·) (· - ·) (· * ·) g.coefficient input =
      some (x, applyExact g input x) := by
  unfold rank
  rw [UnitaryProof.generic_cpu_gpu_match_model n x _ distinct inside,
    ← in_place_exact g distinct input n x valid inside,
    in_place_rows _ distinct _ _ _ _ _ _ _ _ valid inside]

end CpuOwnedUnitary
