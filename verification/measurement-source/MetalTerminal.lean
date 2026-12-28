import TerminalRoutes
import ActualRace
import TerminalHistogram
import CompactCounts
import MetalRaceHash

namespace MachineWinner

structure Clock where
  index : Nat
  score : Nat

def optimal (x y : Clock) : Prop :=
  x.score < y.score ∨ x.score = y.score ∧ x.index ≤ y.index

private theorem dominates_self (x : Clock) : optimal x x := by
  exact Or.inr ⟨rfl, Nat.le_refl _⟩

private theorem dominates_trans {x y z : Clock} :
    optimal x y → optimal y z → optimal x z := by
  rintro (a | ⟨a, ai⟩) (b | ⟨b, bi⟩)
  · exact Or.inl (Nat.lt_trans a b)
  · exact Or.inl (by omega)
  · exact Or.inl (a ▸ b)
  · exact Or.inr ⟨a.trans b, Nat.le_trans ai bi⟩

def step (best next : Clock) : Clock :=
  if generatedPrefer next.score best.score then next else best

def select (first : Clock) (rest : List Clock) : Clock := rest.foldl step first

theorem emitted_scan_first_minimum (first : Clock) (rest : List Clock)
    (inOrder : (first :: rest).Pairwise fun a b => a.index < b.index) :
    select first rest ∈ (first :: rest) ∧
      ∀ competitor ∈ first :: rest, optimal (select first rest) competitor := by
  induction rest generalizing first with
  | nil =>
    simp [select]
    exact dominates_self first
  | cons next tail ih =>
    have ⟨earlier, tailOrdered⟩ := List.pairwise_cons.mp inOrder
    have ⟨_, tailSorted⟩ := List.pairwise_cons.mp tailOrdered
    have firstTail : (first :: tail).Pairwise (fun a b => a.index < b.index) :=
      List.pairwise_cons.mpr ⟨fun a h => earlier a (List.mem_cons_of_mem _ h), tailSorted⟩
    have eq : select first (next :: tail) = select (step first next) tail := rfl
    rw [eq]
    by_cases wins : next.score < first.score
    · have advance : step first next = next := by simp [step, generatedPrefer, wins]
      rw [advance]
      obtain ⟨chosen, optimalToRest⟩ := ih next tailOrdered
      exact ⟨List.mem_cons_of_mem first chosen, by
        intro x hx
        rcases List.mem_cons.mp hx with eq | other
        · subst x
          exact dominates_trans (optimalToRest next (by simp)) (Or.inl wins)
        · exact optimalToRest x other⟩
    · have retain : step first next = first := by simp [step, generatedPrefer, wins]
      rw [retain]
      obtain ⟨chosen, optimalToRest⟩ := ih first firstTail
      constructor
      · rcases List.mem_cons.mp chosen with hf | inTail
        · exact List.mem_cons.mpr (Or.inl hf)
        · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ inTail)
      · intro x hx
        rcases List.mem_cons.mp hx with eq | hx
        · subst x
          exact optimalToRest first (by simp)
        · rcases List.mem_cons.mp hx with eq | hx
          · subst x
            have f0 := earlier next (by simp)
            have better : optimal first next := by
              unfold optimal
              omega
            exact dominates_trans (optimalToRest first (by simp)) better
          · exact optimalToRest x (by simp [hx])

-- Zero-mass positions are omitted by the captured shader's positive-support
-- test. A successful input with at least one such candidate naturally picks
-- only a member, independently of anything about the random clock law.
theorem only_supported (first : Clock) (rest : List Clock) (support : Nat → Prop)
    (safe : ∀ a ∈ first :: rest, support a.index)
    (inOrder : (first :: rest).Pairwise fun a b => a.index < b.index) :
    support (select first rest).index :=
  safe _ (emitted_scan_first_minimum first rest inOrder).1

-- When each positive candidate has a common ideal/machine band, strict
-- separation rules out compound mis-ordering regardless of randomness.
theorem certified_winner_of_separated_score
    (first : Clock) (rest : List Clock) (low high ideal : Nat → Nat) (w : Clock)
    (inOrder : (first :: rest).Pairwise fun a b => a.index < b.index)
    (wMem : w ∈ first :: rest)
    (actualBand : ∀ c ∈ first :: rest, low c.index ≤ c.score ∧ c.score ≤ high c.index)
    (idealBand : ∀ c ∈ first :: rest, low c.index ≤ ideal c.index ∧ ideal c.index ≤ high c.index)
    (sep : ∀ c ∈ first :: rest, c.index ≠ w.index → high w.index < low c.index) :
    (select first rest).index = w.index ∧
      (∀ c ∈ first :: rest, c.index ≠ w.index → ideal w.index < ideal c.index) := by
  obtain ⟨selected, live⟩ := emitted_scan_first_minimum first rest inOrder
  constructor
  · apply Classical.byContradiction
    intro different
    have h1 := (actualBand _ selected).1
    have h2 := (actualBand _ wMem).2
    have h3 := sep _ selected different
    have win := live w wMem
    unfold optimal at win
    omega
  · intro c hc diff
    have h1 := (idealBand w wMem).2
    have h2 := (idealBand c hc).1
    have h3 := sep c hc diff
    omega

-- Reverse linearization order: the head is the last fetch_add.
def dense (width : Nat) (history : List Nat) : List Nat :=
  history.foldr (fun i acc => acc.modify i generatedIncrement) (List.replicate width 0)

theorem dense_counts (width : Nat) (history : List Nat) (limit : history.length < 2^32)
    (valid : ∀ i ∈ history, i < width) :
    dense width history = TerminalHistogram.counts width history ∧
      ∀ n ∈ dense width history, n < 2^32 := by
  suffices same : dense width history = TerminalHistogram.counts width history by
    refine ⟨same, ?_⟩
    rw [same]
    intro n hn
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hn
    exact Nat.lt_of_le_of_lt List.count_le_length limit
  induction history with
  | nil =>
    apply List.ext_getElem
    · simp [dense, TerminalHistogram.counts]
    · intros; simp [dense, TerminalHistogram.counts]
  | cons i tail ih =>
    have key := valid i (by simp)
    have inside : i < (TerminalHistogram.counts width tail).length := by
      simpa [TerminalHistogram.counts_length] using key
    have prev := ih (by simp at limit; omega) (fun x h => valid x (by simp [h]))
    change (dense width tail).modify i _ = _
    rw [prev, List.modify_eq_set, List.getElem?_eq_getElem inside, TerminalHistogram.one_more]
    simp [TerminalHistogram.counts, generatedIncrement]

#print axioms dense_counts

-- The atomic execution is assumed to linearize once per active shot, with
-- no wrap and all indices in range. Its unspecified scheduling order cannot
-- change the logical counts or create extra rows.
theorem atomic_output_invariant (width : Nat) (scheduled reference : List Nat)
    (permutation : scheduled.Perm reference) (valid : ∀ i ∈ reference, i < width) :
    TerminalHistogram.counts width scheduled = TerminalHistogram.counts width reference ∧
      (TerminalHistogram.counts width scheduled).sum = reference.length := by
  have same : TerminalHistogram.counts width scheduled = TerminalHistogram.counts width reference := by
    unfold TerminalHistogram.counts
    congr
    funext key
    exact permutation.count_eq key.val
  exact ⟨same, same ▸ TerminalHistogram.preserves_shots width reference valid⟩

#print axioms certified_winner_of_separated_score
#print axioms atomic_output_invariant

#print axioms emitted_scan_first_minimum
#print axioms only_supported
end MachineWinner
namespace CheckActualRace
open MetalRaceHash

theorem emitted_hash_matches (seed shot basis : Lane) :
    generatedRaw seed shot basis = raw seed shot basis := rfl

theorem emitted_endpoint_matches (seed shot basis : Lane) :
    generatedCode seed shot basis = code (raw seed shot basis) := rfl

theorem emitted_endpoint_ne_zero (seed shot basis : Lane) :
    generatedCode seed shot basis ≠ 0 := by
  rw [emitted_endpoint_matches]
  unfold code
  split <;> simp_all

theorem emitted_no_joint_repeated_nonunit_code (seed shot i j v : Lane)
    (distinct : i ≠ j) (value : v ≠ 1) :
    ¬ (generatedCode seed shot i = v ∧ generatedCode seed shot j = v) := by
  simp only [emitted_endpoint_matches]
  exact no_joint_equal_code_above_one seed shot i j v distinct value

theorem emitted_tie_keeps_previous (score : Nat) : generatedPrefer score score = false := by
  simp [generatedPrefer]

#print axioms emitted_hash_matches
#print axioms emitted_endpoint_ne_zero
#print axioms emitted_no_joint_repeated_nonunit_code
#print axioms emitted_tie_keeps_previous
end CheckActualRace

namespace MetalTerminal

-- A 1D grid with exactly ceil(work/units) threadgroups. Covers padded
-- lanes too: in particular, u32::MAX shots may launch 2^32 invocations.
theorem grid {work units groups : Nat} (sized : units ∣ 2^32) (nonzero : units > 0)
    (admitted : work < 2^32) (rounded : work ≤ groups * units)
    (minimal : groups * units < work + units) :
    (∀ i, (generatedShot i work = true ↔ i < work) ∧
      (generatedWeight i work = true ↔ i < work) ∧ (generatedCompact i = true ↔ i = 0)) ∧
    (∀ b < groups, ∀ k < units, b * units + k < 2^32) ∧
      (∀ i < work, i / units < groups ∧ i % units < units ∧
         i / units * units + i % units = i) ∧
      (∀ b < groups, ∀ k < units,
        (b * units + k) / units = b ∧ (b * units + k) % units = k) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i; simp [generatedShot, generatedWeight, generatedCompact]
  · intro b hb k hk
    have bound : groups ≤ 2^32 / units := by
      apply Classical.byContradiction; intro gt
      have lower := Nat.mul_le_mul_right units (Nat.lt_of_not_ge gt : 2^32 / units < groups)
      rw [Nat.succ_mul, Nat.div_mul_cancel sized] at lower
      omega
    have last := Nat.mul_le_mul_right units (Nat.lt_of_lt_of_le hb bound : b < 2^32 / units)
    rw [Nat.succ_mul, Nat.div_mul_cancel sized] at last
    omega
  · intro i hi
    exact ⟨(Nat.div_lt_iff_lt_mul nonzero).2 (Nat.lt_of_lt_of_le hi rounded),
      Nat.mod_lt _ nonzero, by simpa [Nat.mul_comm, Nat.add_comm] using Nat.mod_add_div i units⟩
  · intro b _ k hk
    constructor
    · exact Nat.div_eq_of_lt_le (Nat.le_add_right _ _) (by rw [Nat.succ_mul]; omega)
    · rw [Nat.mul_comm b units, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]

-- One live row consumes two disjoint u32 slots. Even at the capacity
-- limit the compact row index and metadata fit (not a byte-address proof).
theorem compact_step (used capacity : Nat) (cap : capacity ≤ 2^24) :
    (generatedFull used capacity = true ↔ capacity - used = 0) ∧
    (used < capacity →
      generatedOffset used = (2*used, 2*used + 1) ∧ 2*used + 1 < 2*capacity ∧
        2*capacity < 2^32 ∧ used+1 < 2^32) := by
  simp only [generatedFull, generatedOffset, Prod.mk.injEq, decide_eq_true_eq]
  omega

-- Mathematical action of the recorded ideal store only: not target FP.
theorem ideal_weight (re im shots : Rat) :
    generatedIdeal re im shots = (re*re + im*im) * shots := by
  unfold generatedIdeal
  grind

#print axioms grid
#print axioms compact_step
#print axioms ideal_weight
open MachineWinner TerminalRoutes

-- The score callback receives exactly the emitted discrete code and its
-- basis. A monotone rank of the target scores suffices for comparison.
def winner (seed : BitVec 32) (score : Nat → BitVec 32 → Nat) (first : Nat)
    (rest : List Nat) (shot : Nat) : Nat :=
  let mk := fun i => Clock.mk i (score i (generatedCode seed (.ofNat 32 shot) (.ofNat 32 i)))
  (select (mk first) (rest.map mk)).index

theorem native_ideal (shots : Nat) (positive : 0 < shots) (fits : shots ≤ 2^24)
    (re im : Rat) :
    sourceIdeal "metal" shots = [.convert, .nativeIdeal] ∧
      generatedIdeal re im shots = (re*re + im*im) * shots := by
  rw [metal_ideal_width_routing shots positive (by omega), ite_eq_left fits]
  exact ⟨rfl, ideal_weight _ _ _⟩

-- Rows fit in both dense width and shots. Only the independent wire limit
-- can truncate the compact table; in that case the partial result is not
-- a successful public return value.
private theorem live_bound (xs : List Nat) (start : Nat) :
    let live := ((xs.zipIdx start).map Prod.swap).filter fun p => decide (p.2 ≠ 0)
    live.length ≤ xs.length ∧ live.length ≤ xs.sum ∧ (live.map Prod.snd).sum = xs.sum := by
  induction xs generalizing start with
  | nil => simp
  | cons x xs ih =>
    specialize ih (start+1)
    by_cases h : x = 0
    · simp [h] at ih ⊢; omega
    · simp [h] at ih ⊢; omega

theorem standard_history (seed : BitVec 32) (score : Nat → BitVec 32 → Nat)
    (width first : Nat) (rest schedule : List Nat) (shots : Nat)
    (positive : 0 < shots) (limit : shots < 2^32) (narrow : width < 2^32)
    (sorted : (first :: rest).Pairwise (· < ·))
    (valid : ∀ i ∈ first :: rest, i < width)
    (linear : schedule.Perm (List.range shots)) :
    let choose := winner seed score first rest
    let hist := dense width (schedule.map choose)
    let reference := TerminalHistogram.counts width ((List.range shots).map choose)
    let live := (reference.zipIdx.map Prod.swap).filter fun p => decide (p.2 ≠ 0)
    let cap := min (min width shots) (2^24)
    let over := 2^24 < live.length
    sourceStandard "metal" false shots (if over then .other else .ok) =
      [.convert, .nextNativeSeed, .nativeCount] ++ (if over then [.propagate] else []) ∧
      (∀ i ∈ first :: rest, (BitVec.ofNat 32 i).toNat = i) ∧
      (∀ j ∈ schedule, (BitVec.ofNat 32 j).toNat = j) ∧
      hist = reference ∧ hist.sum = shots ∧ (live.map Prod.snd).sum = shots ∧
      live.Pairwise (fun a b => a.1 < b.1) ∧
      CompactCounts.scan generatedKeep generatedFull generatedPack
        (hist.zipIdx.map Prod.swap) 0 cap = (live.take cap, decide (2^24 < live.length)) := by
  intro choose hist reference live cap over
  have supported : ∀ j, choose j < width := by
    intro j
    let mk := fun i => Clock.mk i (score i (generatedCode seed (.ofNat 32 j) (.ofNat 32 i)))
    apply only_supported (mk first) (rest.map mk) (· < width)
    · intro c hc
      change c ∈ (first :: rest).map mk at hc
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hc
      exact valid i hi
    · change ((first :: rest).map mk).Pairwise _
      exact List.pairwise_map.mpr sorted
  have bounded : ∀ i ∈ (List.range shots).map choose, i < width := by
    intro i hi
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp hi
    exact supported j
  have perm := linear.map choose
  have denseEq : hist = reference := by
    have len : (schedule.map choose).length < 2^32 := by
      rw [perm.length_eq, List.length_map, List.length_range]
      exact limit
    have ok : ∀ i ∈ schedule.map choose, i < width := fun i hi => bounded i (perm.mem_iff.mp hi)
    exact (dense_counts width _ len ok).1.trans (atomic_output_invariant width _ _ perm bounded).1
  have total : reference.sum = shots := by
    simpa using TerminalHistogram.preserves_shots width _ bounded
  have ⟨len, mass, sum⟩ := live_bound reference 0
  have small : live.length ≤ min width shots := by
    rw [total] at mass
    rw [show reference.length = width from TerminalHistogram.counts_length _ _] at len
    exact Nat.le_min.mpr ⟨len, mass⟩
  refine ⟨?_, ?_, ?_, denseEq, denseEq ▸ total, sum.trans total, ?_, ?_⟩
  · have active : shots ≠ 0 := by omega
    have allowed : ¬ shots > nativeLimit := by unfold nativeLimit; omega
    have hostAllowed : ¬ shots > hostLimit := by unfold hostLimit; omega
    by_cases fail : over <;> simp [sourceStandard, sourceNativeDevices, active, allowed, hostAllowed, fail]
  · intro i hi
    exact Nat.mod_eq_of_lt (Nat.lt_trans (valid i hi) narrow)
  · intro j hj
    exact Nat.mod_eq_of_lt (Nat.lt_trans (List.mem_range.mp (linear.mem_iff.mp hj)) limit)
  · have keys : (reference.zipIdx.map Prod.snd).Pairwise (· < ·) := by
      rw [List.zipIdx_map_snd, ← List.range_eq_range']
      exact List.pairwise_lt_range
    exact List.Pairwise.filter _ (List.pairwise_map.mpr (List.pairwise_map.mp keys))
  · rw [denseEq, ← show decide (cap < live.length) = decide (2^24 < live.length) by
        simp only [decide_eq_decide]; omega]
    exact CompactCounts.metal_capacity _ cap 0

#print axioms native_ideal
#print axioms standard_history
end MetalTerminal
