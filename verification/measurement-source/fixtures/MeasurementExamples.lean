import Measurement

-- Finite reference calculations; neither general laws nor implementation evidence.
namespace Measurement

example : pack 3 [2, 0] = 2 ∧ write 2 [4, 3] = 8 := by decide

-- QURI-GR-001: after the Y₂ and X₀ basis rotations the only outcome is |011⟩.
theorem grouped_pauli_order :
    let read := fun (bits : Nat) =>
      let sign := fun q => if bits.testBit q then (-1 : Int) else 1
      let yz := sign 2 * sign 1
      let zx := sign 1 * sign 0
      let yx := sign 2 * sign 0
      (yz, zx, yx, -yz - 2 * zx + 4 * yx)
    let reversed := pack 3 [2, 1, 0]
    read 3 = (-1, 1, -1, -5) ∧ reversed = 6 ∧ read reversed = (1, -1, -1, -3) := by decide

/-- info: 'Measurement.grouped_pauli_order' depends on axioms: [propext] -/
#guard_msgs in
#print axioms grouped_pauli_order

-- M-004: cumulative upper endpoints for weights [1/2, 0, 1/4, 1/4] in units of 2⁻⁵³.
theorem half_open_boundary :
    let half := 2 ^ 52
    let ends := [half, half, half + 2 ^ 51, 2 ^ 53]
    [half - 1, half, half + 1].map (fun draw => ends.findIdx (draw < ·)) = [0, 2, 2] := by
  decide

/-- info: 'Measurement.half_open_boundary' does not depend on any axioms -/
#guard_msgs in
#print axioms half_open_boundary

-- Project in units of 1/2 for amplitudes and 1/4 for mass.
private def project (state : List (Int × Int)) (qs : List Nat) (outcome : Nat) :
    List (Int × Int) × Int :=
  let kept := state.zipIdx.map fun (z, k) => if pack k qs = outcome then z else (0, 0)
  (kept, (kept.map fun z => z.1 ^ 2 + z.2 ^ 2).sum)

-- M-005: both outcomes on q0.
theorem collapse_phase :
    let state : List (Int × Int) := [(1, 0), (1, 0), (1, 0), (0, 1)]
    project state [0] 0 = ([(1, 0), (0, 0), (1, 0), (0, 0)], 2) ∧
    project state [0] 1 = ([(0, 0), (1, 0), (0, 0), (0, 1)], 2) := by decide

/-- info: 'Measurement.collapse_phase' depends on axioms: [propext] -/
#guard_msgs in
#print axioms collapse_phase

private def orderedMeasurementState : List (Int × Int) :=
  [(0, 0), (0, -1), (0, 0), (-1, 0), (1, 0), (0, 0), (0, 1), (0, 0)]

-- M-007: the same packed outcome has equal mass but different support and phase.
theorem collapse_target_order :
    let z : Int × Int := (0, 0)
    let state := orderedMeasurementState
    project state [2, 0] 1 = ([z, z, z, z, (1, 0), z, (0, 1), z], 2) ∧
    project state [0, 2] 1 = ([z, (0, -1), z, (-1, 0), z, z, z, z], 2) := by decide

/-- info: 'Measurement.collapse_target_order' depends on axioms: [propext] -/
#guard_msgs in
#print axioms collapse_target_order

-- M-008: count complete (low, high) limb pairs in first-seen order.
theorem metal_sparse_counts :
    let a : Nat × Nat := (1, 2)
    let b : Nat × Nat := (1, 1)
    let shots := [a, b, a, b, a]
    shots.eraseDups.map (fun k => (k, shots.count k)) = [(a, 3), (b, 2)] := by decide

/-- info: 'Measurement.metal_sparse_counts' does not depend on any axioms -/
#guard_msgs in
#print axioms metal_sparse_counts

-- M-006: CZ then S give q1 the relative phase i^(2*q0 + 1).
private def shotBranches (conjugate : Bool) : List (Nat × List Nat) :=
  [0, 1].map fun (q0 : Nat) =>
    let phase : Nat := 2 * q0 + 1
    let kept := if conjugate then 4 - phase else phase
    -- After S† and H, amplitude 1 + i^(kept + 3 + 2*q1) vanishes at exponent 2 mod 4.
    let support := [0, 1].filter fun (q1 : Nat) => (kept + 3 + 2 * q1) % 4 != 2
    (kept, support.map fun q1 => write (pack (q0 + 2 * q1) [0, 1]) [3, 0])

theorem shot_phase :
    shotBranches false = [(1, [0]), (3, [9])] ∧
    shotBranches true = [(3, [1]), (1, [8])] := by decide

/-- info: 'Measurement.shot_phase' depends on axioms: [propext] -/
#guard_msgs in
#print axioms shot_phase

end Measurement
