import NativeScalarCpu
import Pair.PauliAction
import Pair.PauliNumerics

namespace CpuRotationWalk
open Aeneas Aeneas.Std QulombPair PauliBasis CpuPauliTraversal

abbrev Site := Axis × Nat

def flip : Axis → Bool
  | .X | .Y => true
  | .Z => false

def maskStep (m : Nat) (s : Site) := if flip s.1 then m ||| 2^s.2 else m

theorem mask_bit (sites : List Site) (m k : Nat) :
    (sites.foldl maskStep m).testBit k = true ↔
      m.testBit k = true ∨ ∃ s ∈ sites, s.2 = k ∧ flip s.1 = true := by
  induction sites generalizing m with
  | nil => simp
  | cons s ss ih =>
    rw [List.foldl_cons, ih]
    cases h : flip s.1 <;> simp [maskStep, h, Nat.testBit_or, Nat.testBit_two_pow]; grind

theorem mask_range {n : Nat} (sites : List Site) (inside : ∀ s ∈ sites, s.2 < n) :
    sites.foldl maskStep 0 < 2^n := by
  suffices ∀ m < 2^n, sites.foldl maskStep m < 2^n from this 0 (Nat.two_pow_pos _)
  induction sites with
  | nil => exact fun _ h => h
  | cons s ss ih =>
    intro m hm
    apply ih (fun t ht => inside t (List.mem_cons_of_mem _ ht))
    unfold maskStep
    split
    · exact Nat.or_lt_two_pow hm (Nat.pow_lt_pow_right (by decide) (inside s (by simp)))
    · exact hm

def unitPhase (p : BitVec 2) : Rat × Rat :=
  match p.toNat with
  | 0 => (1,0)
  | 1 => (0,1)
  | 2 => (-1,0)
  | _ => (0,-1)

def phaseStep (wide : Bool) (acc : Rat × Rat) : Axis × Bool → Rat × Rat
  | (.X, _) => acc
  | (.Y, b) =>
    let sign := if wide then NativeScalarCpu.y64 b else NativeScalarCpu.y32 b
    (-acc.2 * sign, acc.1 * sign)
  | (.Z, b) => if b then (-acc.1, -acc.2) else acc

theorem phase_fold (wide : Bool) (sites : List (Axis × Bool)) (p : BitVec 2) :
    sites.foldl (phaseStep wide) (unitPhase p) = unitPhase (p + phasePower sites) := by
  induction sites generalizing p with
  | nil => simp [phasePower]
  | cons s ss ih =>
    have one : phaseStep wide (unitPhase p) s = unitPhase (p + localPhase s) := by
      obtain ⟨a,b⟩ := s
      clear ss ih
      have hp : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 := by decide +revert
      rcases hp with rfl|rfl|rfl|rfl <;> cases a <;> cases wide <;> cases b <;> decide +kernel
    rw [List.foldl_cons, one, ih, phasePower, BitVec.add_assoc]

def sitesAt (sites : List Site) (x : Nat) :=
  sites.map fun s => (s.1, x.testBit s.2)

def sourcePhase (wide : Bool) (sites : List Site) (x : Nat) :=
  (sitesAt sites x).foldl (phaseStep wide) (1, 0)

theorem phase_at (wide : Bool) (sites : List Site) (x : Nat) :
    sourcePhase wide sites x = unitPhase (phasePower (sitesAt sites x)) := by
  have h := phase_fold wide (sitesAt sites x) 0
  simp only [zero_add] at h
  exact h

-- A row may include the rounded arithmetic and phase at its partner.
def write (row : Nat → Nat → V → V → V) (mem : Nat → V) (i j x : Nat) :=
  if x = i then row i j (mem i) (mem j)
  else if x = j then row j i (mem j) (mem i)
  else mem x

private theorem rows (row : Nat → Nat → V → V → V) (mask p : Nat)
    (pivot : mask.testBit p = true) (indices : List Nat) (once : indices.Nodup)
    (mem : Nat → V) (x : Nat) :
    indices.foldl (fun s i => if i.testBit p then s else write row s i (i ^^^ mask)) mem x =
      if representative mask p x ∈ indices then row x (x ^^^ mask) (mem x) (mem (x ^^^ mask))
      else mem x := by
  induction indices generalizing mem with
  | nil => simp
  | cons i rest ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp once
    rw [List.foldl_cons, ih tail]
    simp only [List.mem_cons]
    by_cases hit : representative mask p x = i
    · subst i
      obtain ⟨which, _⟩ := orbit_exact (i := x) pivot
      have low : (representative mask p x).testBit p = false := by
        unfold representative
        cases h : x.testBit p <;> simp [h, Nat.testBit_xor, pivot]
      simp only [fresh, low, Bool.false_eq_true, ↓reduceIte, true_or, write]
      split
      · next eq => rw [← eq]
      · next ne =>
        have eq := which.resolve_left ne
        have partner : x ^^^ mask = representative mask p x := by
          exact (congrArg (fun y => y ^^^ mask) eq).trans (by simp)
        simp [eq.symm, partner]
    · cases bit : i.testBit p with
      | true => simp [hit]
      | false =>
        have miss : x ≠ i ∧ x ≠ i ^^^ mask :=
          ⟨fun eq => hit (orbit_unique pivot bit (.inl eq)),
           fun eq => hit (orbit_unique pivot bit (.inr eq))⟩
        have other : x ^^^ mask ≠ i ∧ x ^^^ mask ≠ i ^^^ mask := by
          have ne : representative mask p (x ^^^ mask) ≠ i := by
            rw [(orbit_exact (i := x) pivot).2]; exact hit
          exact ⟨fun eq => ne (orbit_unique pivot bit (.inl eq)),
            fun eq => ne (orbit_unique pivot bit (.inr eq))⟩
        simp [hit, write, miss.1, miss.2, other.1, other.2]

theorem paired {V : Type} (row : Nat → Nat → V → V → V)
    (inst : core.ops.function.FnMut (Nat → V) (Usize × Usize) Unit)
    (live : ∀ s i j, inst.call_mut s (i,j) = .ok ((), write row s i.val j.val))
    (len mask pivot : Usize) (n p : Nat) (size : len.val = 2^n)
    (fits : mask.val < 2^n) (bit : mask.val.testBit p = true) (one : pivot.val = 2^p)
    (mem : Nat → V) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair inst len mask pivot mem
      ⦃ final => ∀ x, x < len.val →
        final x = row x (x ^^^ mask.val) (mem x) (mem (x ^^^ mask.val)) ⦄ := by
  apply WP.spec_mono (actual_walk_is_zero_bit_orbit_order inst _ live len mask pivot p one mem)
  intro final eq x inside
  have bound := (representatives_in_range fits (size ▸ inside : x < 2^n) bit).1
  rw [eq, rows row _ _ bit _ List.nodup_range, ite_eq_left (List.mem_range.mpr (size.symm ▸ bound))]

theorem diagonal {V : Type} (row : Nat → Nat → V → V → V)
    (inst : core.ops.function.FnMut (Nat → V) (Usize × Usize) Unit)
    (live : ∀ s i j, inst.call_mut s (i,j) = .ok ((), write row s i.val i.val))
    (len : Usize) (mem : Nat → V) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair inst len 0#usize 0#usize mem
      ⦃ final => ∀ x, x < len.val → final x = row x x (mem x) (mem x) ⦄ := by
  apply WP.spec_mono (actual_walk_is_each_basis_for_zero_mask inst
    (fun state i _ => write row state i i) live len mem)
  intro final eq x inside
  have visit (indices : List Nat) (once : indices.Nodup) (s : Nat → V) :
      indices.foldl (fun state i => write row state i i) s x =
        if x ∈ indices then row x x (s x) (s x) else s x := by
    induction indices generalizing s with
    | nil => simp
    | cons i rest ih =>
      obtain ⟨fresh, tail⟩ := List.nodup_cons.mp once
      rw [List.foldl_cons, ih tail]
      by_cases hit : x = i
      · subst i; simp [fresh, write]
      · simp [hit, write]
  rw [eq, visit _ List.nodup_range, ite_eq_left (List.mem_range.mpr inside)]

-- The two destination rows at each precision consume the phase at the
-- original partner. In the zero-mask case both indices coincide.
theorem phase_sites (x y : Nat) :
    NativeScalarCpu.rotationPhaseSites x y = [y, y, y, y] := rfl

theorem exact_row (c s : Rat) (a b : Rat × Rat) (phase : Nat → Rat × Rat)
    (x y k : Nat) (site : k ∈ NativeScalarCpu.rotationPhaseSites x y) :
    NativeScalarCpu.rotationRow c s a b (phase k) = PauliAngle.mix c s a b (phase y) := by
  rw [phase_sites] at site
  have same : k = y := by simpa using site
  rw [same]
  simp only [NativeScalarCpu.rotationRow, PauliAngle.mix, PauliAngle.add, ScalarAngle.scale,
    ScalarAngle.phaseMul, PauliAngle.minusI, Prod.mk.injEq]
  grind

theorem exact_paired (c s : Rat) (wide : Bool) (sites : List Site) (site : Nat → Nat → Nat)
    (chosen : ∀ x y, site x y ∈ NativeScalarCpu.rotationPhaseSites x y)
    (inst : core.ops.function.FnMut (Nat → Rat × Rat) (Usize × Usize) Unit)
    (live : ∀ state i j, inst.call_mut state (i,j) = .ok ((), write
      (fun x y a b => NativeScalarCpu.rotationRow c s a b (sourcePhase wide sites (site x y))) state i.val j.val))
    (len mask pivot : Usize) (n p : Nat) (size : len.val = 2^n)
    (insideSites : ∀ s ∈ sites, s.2 < n) (maskData : mask.val = sites.foldl maskStep 0)
    (bit : mask.val.testBit p = true) (one : pivot.val = 2^p)
    (mem : Nat → Rat × Rat) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair inst len mask pivot mem
      ⦃ final => ∀ x, x < len.val → final x =
        PauliAngle.mix c s (mem x) (mem (x ^^^ mask.val))
          (unitPhase (phasePower (sitesAt sites (x ^^^ mask.val)))) ⦄ := by
  have fits : mask.val < 2^n := maskData.symm ▸ mask_range sites insideSites
  apply WP.spec_mono (paired _ inst live len mask pivot n p size fits bit one mem)
  intro final eq x inside
  rw [eq x inside, exact_row c s _ _ (sourcePhase wide sites) x _ _ (chosen x _), phase_at]

#print axioms exact_paired
#print axioms paired
#print axioms diagonal
end CpuRotationWalk
