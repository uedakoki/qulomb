import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.EquivFin
import MetalRaceHash

namespace TerminalRaceReference

/-- Empirical independence under a uniform finite seed: joint mass equals
the product of marginal masses. This definition does not specify an RNG. -/
def CountsIndependent {Seed Value : Type} [Fintype Seed] [DecidableEq Value]
    (left right : Seed → Value) : Prop :=
  ∀ x y : Value,
    ((Finset.univ.filter fun s => left s = x ∧ right s = y).card) *
      Fintype.card Seed =
    (Finset.univ.filter fun s => left s = x).card *
      (Finset.univ.filter fun s => right s = y).card

/-- An impossible shared event with individually positive marginal mass
contradicts independence, regardless of the sampler implementation. -/
theorem missing_joint_event {Seed Value : Type} [Fintype Seed] [DecidableEq Value]
    (left right : Seed → Value) (x y : Value)
    (leftPossible : ∃ s, left s = x) (rightPossible : ∃ s, right s = y)
    (neverTogether : ∀ s, ¬ (left s = x ∧ right s = y)) :
    ¬ CountsIndependent left right := by
  intro iid
  have joint : (Finset.univ.filter fun s => left s = x ∧ right s = y).card = 0 := by
    rw [Finset.card_eq_zero]
    exact Finset.filter_false_of_mem fun s _ => neverTogether s
  have l : 0 < (Finset.univ.filter fun s => left s = x).card := by
    obtain ⟨s, hs⟩ := leftPossible
    exact Finset.card_pos.mpr ⟨s, by simp [hs]⟩
  have r : 0 < (Finset.univ.filter fun s => right s = y).card := by
    obtain ⟨s, hs⟩ := rightPossible
    exact Finset.card_pos.mpr ⟨s, by simp [hs]⟩
  have both := iid x y
  rw [joint, Nat.zero_mul] at both
  exact (Nat.ne_of_gt (Nat.mul_pos l r)) both.symm

open MetalRaceHash

theorem raw_seed_injective (shot basis : Lane) :
    Function.Injective (fun seed => raw seed shot basis) := by
  have hm : Function.Injective mix := fun a b h => by
    simpa only [mix_inverse] using congrArg unmix h
  intro a b eq
  change mix (mix (mix (a ^^^ 0x9e3779b9) ^^^ shot ^^^ 0x243f6a88) ^^^ basis ^^^ 0x85ebca6b) =
    mix (mix (mix (b ^^^ 0x9e3779b9) ^^^ shot ^^^ 0x243f6a88) ^^^ basis ^^^ 0x85ebca6b) at eq
  have e1 := (BitVec.xor_left_inj _).mp (hm eq)
  have e2 := (BitVec.xor_left_inj _).mp e1
  have e3 := (BitVec.xor_left_inj _).mp (hm e2)
  have e4 := (BitVec.xor_left_inj _).mp e3
  exact (BitVec.xor_left_inj _).mp (hm e4)

scoped instance : Fintype Lane :=
  Fintype.ofEquiv (Fin (2^32)) ⟨BitVec.ofFin, BitVec.toFin, BitVec.toFin_ofFin, BitVec.ofFin_toFin⟩

/-- Under a uniform finite seed at a fixed shot and basis, every raw
word occurs exactly once over all seeds. No enumeration is involved. -/
theorem raw_word_once (shot basis v : Lane) :
    (Finset.univ.filter fun seed : Lane => raw seed shot basis = v).card = 1 := by
  obtain ⟨s, hs⟩ := Finite.surjective_of_injective (raw_seed_injective shot basis) v
  have singleton : (Finset.univ.filter fun seed : Lane => raw seed shot basis = v) = {s} := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · exact fun h => raw_seed_injective shot basis (h.trans hs.symm)
    · intro h
      simpa only [h] using hs
  simp [singleton]

/-- For every distinct pair of basis positions in the 32-bit Metal path,
any nonzero, non-special code is individually reachable but cannot be a
shared code for the same shot. This refutes iid on the actual finite grid;
it does not claim a bound on the weighted winner distribution. -/
theorem metal_codes_not_independent (shot i j v : Lane) (different : i ≠ j)
    (nonzero : v ≠ 0) (notOne : v ≠ 1) :
    ¬ CountsIndependent (fun s => MetalRaceHash.code (raw s shot i)) (fun s => MetalRaceHash.code (raw s shot j)) := by
  apply missing_joint_event _ _ v v
  · obtain ⟨s, hs⟩ := Finite.surjective_of_injective (raw_seed_injective shot i) v
    refine ⟨s, ?_⟩
    change raw s shot i = v at hs
    rw [hs]
    unfold MetalRaceHash.code
    split
    · rename_i h
      exact False.elim (nonzero h)
    · rfl
  · obtain ⟨s, hs⟩ := Finite.surjective_of_injective (raw_seed_injective shot j) v
    refine ⟨s, ?_⟩
    change raw s shot j = v at hs
    rw [hs]
    unfold MetalRaceHash.code
    split
    · rename_i h
      exact False.elim (nonzero h)
    · rfl
  · exact fun s => no_joint_equal_code_above_one s shot i j v different notOne

#print axioms missing_joint_event
#print axioms raw_word_once
#print axioms metal_codes_not_independent

def excludedNativeSeed : Lane := 0xffffffff#32

/-- Native seeds of one nonempty, selected QURI/Metal standard call if the
NumPy draw is modeled by its documented half-open interval. This is not the
space of user seeds, or the distribution conditional on a generator history. -/
def numpyNativeSeeds : Finset Lane := Finset.univ.erase excludedNativeSeed

theorem native_seed_in_window (s : Lane) :
    s ∈ numpyNativeSeeds ↔ s.toNat < 2^32 - 1 := by
  simp only [numpyNativeSeeds, Finset.mem_erase, Finset.mem_univ, and_true]
  have natNe : s ≠ excludedNativeSeed ↔ s.toNat ≠ excludedNativeSeed.toNat :=
    not_congr BitVec.toNat_inj.symm
  have top : excludedNativeSeed.toNat = 2^32 - 1 := by decide
  rw [natNe, top]
  have fits : s.toNat < 2^32 := s.toFin.isLt
  omega

theorem native_seed_count : numpyNativeSeeds.card = 2^32 - 1 := by
  have laneCard : Fintype.card Lane = 2^32 := by
    rw [Fintype.card_congr
      (show Lane ≃ Fin (2^32) from ⟨BitVec.toFin, BitVec.ofFin, BitVec.ofFin_toFin,
        BitVec.toFin_ofFin⟩)]
    exact Fintype.card_fin _
  rw [numpyNativeSeeds, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, laneCard]

/-- The unique excluded raw word is the image of the excluded native seed.
Every other raw word still has exactly one preimage in the half-open window. -/
theorem native_raw_word_count (shot basis v : Lane) :
    (numpyNativeSeeds.filter fun seed => raw seed shot basis = v).card =
      if raw excludedNativeSeed shot basis = v then 0 else 1 := by
  rw [numpyNativeSeeds, Finset.filter_erase]
  have member :
      excludedNativeSeed ∈ (Finset.univ.filter fun seed => raw seed shot basis = v) ↔
        raw excludedNativeSeed shot basis = v := by simp
  by_cases h : raw excludedNativeSeed shot basis = v
  · rw [Finset.card_erase_of_mem (member.mpr h), raw_word_once]
    simp [h]
  · rw [Finset.erase_eq_of_notMem (fun present => h (member.mp present)), raw_word_once]
    simp [h]

/-- Non-special codes other than the two omitted words have positive
marginals but cannot be shared by these distinct basis coordinates. -/
theorem native_metal_codes_not_independent (shot i j v : Lane) (different : i ≠ j)
    (nonzero : v ≠ 0) (notOne : v ≠ 1)
    (leftPresent : raw excludedNativeSeed shot i ≠ v)
    (rightPresent : raw excludedNativeSeed shot j ≠ v) :
    ¬ CountsIndependent
      (fun s : {s // s ∈ numpyNativeSeeds} => MetalRaceHash.code (raw s.val shot i))
      (fun s : {s // s ∈ numpyNativeSeeds} => MetalRaceHash.code (raw s.val shot j)) := by
  have reachable (b : Lane) (present : raw excludedNativeSeed shot b ≠ v) :
      ∃ s : {s // s ∈ numpyNativeSeeds}, MetalRaceHash.code (raw s.val shot b) = v := by
    have count := native_raw_word_count shot b v
    simp only [present, ite_false] at count
    obtain ⟨s, hs⟩ := Finset.card_pos.mp (by omega :
      0 < (numpyNativeSeeds.filter fun seed => raw seed shot b = v).card)
    obtain ⟨member, eq⟩ := Finset.mem_filter.mp hs
    refine ⟨⟨s, member⟩, ?_⟩
    change MetalRaceHash.code (raw s shot b) = v
    rw [eq]
    unfold MetalRaceHash.code
    split
    · rename_i impossible
      exact False.elim (nonzero impossible)
    · rfl
  exact missing_joint_event _ _ v v
    (reachable i leftPresent) (reachable j rightPresent)
    (fun s => no_joint_equal_code_above_one s.val shot i j v different notOne)

#print axioms native_seed_in_window
#print axioms native_seed_count
#print axioms native_raw_word_count
#print axioms native_metal_codes_not_independent
end TerminalRaceReference
