import Pair.Funs

open Aeneas Aeneas.Std QulombPair

namespace CpuPauliTraversal

def abstractStep {S : Type} (mask pivot : Nat) (visit : S → Nat → Nat → S)
    (s : S) (i : Nat) : S :=
  if i &&& pivot = 0 then visit s i (i ^^^ mask) else s

theorem actual_visits_rotation_pairs {S : Type}
    (inst : core.ops.function.FnMut S (Usize × Usize) Unit)
    (visit : S → Nat → Nat → S)
    (implements : ∀ s i j, inst.call_mut s (i, j) = .ok ((), visit s i.val j.val))
    (len mask pivot : Usize) (initial : S) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair inst len mask pivot initial
      ⦃ final => final = (List.range len.val).foldl (abstractStep mask.val pivot.val visit) initial ⦄ := by
  let action := abstractStep mask.val pivot.val visit
  let inv : S × Usize → Prop := fun (s,i) => i.val ≤ len.val ∧
    s = (List.range i.val).foldl action initial
  let measure : S × Usize → Nat := fun (_,i) => len.val - i.val
  unfold simulator.cpu.kernels.pauli.for_each_rotation_pair
    simulator.cpu.kernels.pauli.for_each_rotation_pair_loop
  apply loop.spec_decr_nat measure inv
  · rintro ⟨s,i⟩ ⟨bounds, trace⟩
    unfold simulator.cpu.kernels.pauli.for_each_rotation_pair_loop.body
    have max : len.val ≤ Usize.max := by scalar_tac
    by_cases h : i < len
    · have hi : i.val < len.val := by scalar_tac
      simp only [h, ↓reduceIte, Std.lift, Std.bind_ok]
      have effect : (if i &&& pivot = 0#usize
                then do
                  let (_, s') ← inst.call_mut s (i, i ^^^ mask)
                  Result.ok s'
                else Result.ok s) ⦃ next => next = action s i.val ⦄ := by
        by_cases b : i &&& pivot = 0#usize
        · have hb : i.val &&& pivot.val = 0 := by
            have := congrArg UScalar.val b
            simpa using this
          simp [b, implements, action, abstractStep, hb, WP.spec_ok]
        · have hb : i.val &&& pivot.val ≠ 0 := by
            intro he
            apply b
            scalar_tac
          simp [b, action, abstractStep, hb, WP.spec_ok]
      apply WP.spec_bind effect
      intro next hnext
      step
      refine ⟨⟨by omega, ?_⟩, ?_⟩
      · simp only [source1_post, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
        rw [← trace, hnext]
      · change len.val - source1.val < len.val - i.val
        omega
    · have heq : i.val = len.val := by scalar_tac
      simp [h, WP.spec_ok, ← heq, trace, action]
  · simp [inv]

/-- info: 'CpuPauliTraversal.actual_visits_rotation_pairs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_visits_rotation_pairs

end CpuPauliTraversal
namespace PauliBasis

def representative (m p i : Nat) : Nat := if i.testBit p then i ^^^ m else i

private theorem pivot_flips {m p : Nat} (pivot : m.testBit p = true) (i : Nat) :
    (i ^^^ m).testBit p = !(i.testBit p) := by
  rw [Nat.testBit_xor, pivot]
  cases i.testBit p <;> rfl

theorem representatives_in_range {n m p i : Nat} (hmask : m < 2^n) (hindex : i < 2^n)
    (pivot : m.testBit p = true) :
    let r := representative m p i
    r < 2^n ∧ r.testBit p = false ∧ (r ^^^ m) < 2^n ∧ (r ^^^ m).testBit p = true := by
  have rbit : (representative m p i).testBit p = false := by
    unfold representative
    cases h : i.testBit p <;> simp [h, pivot_flips pivot]
  have range : representative m p i < 2^n := by
    unfold representative
    split
    · exact Nat.xor_lt_two_pow hindex hmask
    · exact hindex
  exact ⟨range, rbit, Nat.xor_lt_two_pow range hmask, by rw [pivot_flips pivot, rbit]; rfl⟩

theorem orbit_exact {m p i : Nat} (pivot : m.testBit p = true) :
    let r := representative m p i
    (i = r ∨ i = r ^^^ m) ∧ representative m p (i ^^^ m) = r := by
  unfold representative
  rw [pivot_flips pivot]
  cases i.testBit p <;> simp

theorem orbit_unique {m p i r : Nat} (pivot : m.testBit p = true)
    (canonical : r.testBit p = false) (contains : i = r ∨ i = r ^^^ m) :
    representative m p i = r := by
  rcases contains with rfl | rfl
  · simp [representative, canonical]
  · simp [representative, pivot_flips pivot, canonical]

/-- info: 'PauliBasis.representatives_in_range' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms representatives_in_range
/-- info: 'PauliBasis.orbit_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms orbit_exact
/-- info: 'PauliBasis.orbit_unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms orbit_unique

end PauliBasis

namespace PauliBasis

inductive Axis where | X | Y | Z

def localPhase : Axis × Bool → BitVec 2
  | (.X, _) => 0
  | (.Y, false) => 1
  | (.Y, true) => 3
  | (.Z, false) => 0
  | (.Z, true) => 2

def pairedSite : Axis × Bool → Axis × Bool
  | (.X, b) => (.X, !b)
  | (.Y, b) => (.Y, !b)
  | (.Z, b) => (.Z, b)

def phasePower : List (Axis × Bool) → BitVec 2
  | [] => 0
  | head :: rest => localPhase head + phasePower rest

/-- Exponents label powers of i; adding them models multiplication of phases. -/
private theorem localPhaseConjugates (site : Axis × Bool) :
    localPhase site + localPhase (pairedSite site) = 0 := by
  rcases site with ⟨p,b⟩
  cases p <;> cases b <;> decide

theorem partner_phase_is_inverse (sites : List (Axis × Bool)) :
    phasePower sites + phasePower (sites.map pairedSite) = 0 := by
  induction sites with
  | nil => decide
  | cons hd tl ih =>
    have h := localPhaseConjugates hd
    simp only [phasePower, List.map_cons]
    calc
      localPhase hd + phasePower tl + (localPhase (pairedSite hd) + phasePower (tl.map pairedSite))
          = (localPhase hd + localPhase (pairedSite hd)) +
              (phasePower tl + phasePower (tl.map pairedSite)) := by
                ac_rfl
      _ = 0 := by simp [h, ih]

/-- info: 'PauliBasis.partner_phase_is_inverse' depends on axioms: [propext] -/
#guard_msgs in
#print axioms partner_phase_is_inverse

end PauliBasis

namespace CpuPauliTraversal

theorem pivot_zero_mask_iff (i p : Nat) : i &&& 2^p = 0 ↔ i.testBit p = false := by
  constructor
  · intro h
    have hbit := congrArg (fun n : Nat => n.testBit p) h
    simpa [Nat.testBit_and, Nat.testBit_two_pow_self] using hbit
  · intro h
    apply Nat.eq_of_testBit_eq
    intro j
    rw [Nat.testBit_and, Nat.testBit_two_pow]
    by_cases hj : p = j
    · subst j; simp [h]
    · simp [hj]

theorem actual_walk_is_zero_bit_orbit_order {S : Type}
    (inst : core.ops.function.FnMut S (Usize × Usize) Unit)
    (visit : S → Nat → Nat → S)
    (implements : ∀ s i j, inst.call_mut s (i, j) = .ok ((), visit s i.val j.val))
    (len mask pivot : Usize) (p : Nat) (h : pivot.val = 2^p)
    (initial : S) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair inst len mask pivot initial
      ⦃ final => final = (List.range len.val).foldl
         (fun state i => if i.testBit p then state else visit state i (i ^^^ mask.val))
         initial ⦄ := by
  apply WP.spec_mono (actual_visits_rotation_pairs inst visit implements len mask pivot initial)
  intro final hf
  rw [hf]
  congr 1
  funext state i
  unfold abstractStep
  simp only [h, pivot_zero_mask_iff]
  cases i.testBit p <;> rfl

theorem actual_walk_is_each_basis_for_zero_mask {S : Type}
    (inst : core.ops.function.FnMut S (Usize × Usize) Unit)
    (visit : S → Nat → Nat → S)
    (implements : ∀ s i j, inst.call_mut s (i, j) = .ok ((), visit s i.val j.val))
    (len : Usize) (initial : S) :
    simulator.cpu.kernels.pauli.for_each_rotation_pair inst len 0#usize 0#usize initial
      ⦃ final => final = (List.range len.val).foldl (fun state i => visit state i i) initial ⦄ := by
  apply WP.spec_mono (actual_visits_rotation_pairs inst visit implements len 0#usize 0#usize initial)
  intro final hf
  rw [hf]
  congr 1
  funext st i
  change abstractStep 0 0 visit st i = _
  simp [abstractStep]

/-- info: 'CpuPauliTraversal.actual_walk_is_zero_bit_orbit_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_walk_is_zero_bit_orbit_order
/-- info: 'CpuPauliTraversal.actual_walk_is_each_basis_for_zero_mask' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_walk_is_each_basis_for_zero_mask

end CpuPauliTraversal
