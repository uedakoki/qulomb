import ActualMidMeasurement
import ActualSeededTrace
import Draw
import MeasurementSeed
import SeededMass

open scoped BigOperators

namespace SeededTrace
open MidMeasurement (sourceMix sourceStream)
abbrev Word := BitVec 32

-- Share the live first two rounds. The definitional equation below
-- checks this factorization against the actual extracted sourceStream.
def narrowClass (lo hi : Word) : Word :=
  sourceMix (sourceMix (lo ^^^ 0xa511e9b3) ^^^ hi ^^^ 0x63d835a9)

def narrowAt (key shot ordinal : Word) : Word :=
  sourceMix (sourceMix (key ^^^ shot ^^^ 0x9e3779b9) ^^^ ordinal ^^^ 0x85ebca6b)

theorem narrow_hash_is_factored (lo hi shot ordinal : Word) :
    sourceStream lo hi shot ordinal = narrowAt (narrowClass lo hi) shot ordinal := rfl

theorem wide_high_is_narrow (lo hi shot ordinal : Word) :
    WideDraw.high lo hi shot ordinal = sourceStream lo hi shot ordinal := rfl

theorem wide_word_after_fixed_coords_determines_seed (shot ordinal : Word) :
    Function.Injective (fun seed : Word × Word => WideDraw.draw seed.1 seed.2 shot ordinal) :=
  WideDraw.fixedCoordinatesInjective shot ordinal

def matchingHigh (lo hi alternativeLo : Word) : Word :=
  sourceMix (alternativeLo ^^^ 0xa511e9b3) ^^^ sourceMix (lo ^^^ 0xa511e9b3) ^^^ hi

theorem cross_lane_alias (lo hi other shot ordinal : Word) :
    sourceStream lo hi shot ordinal =
      sourceStream other (matchingHigh lo hi other) shot ordinal := by
  rw [narrow_hash_is_factored, narrow_hash_is_factored]
  unfold narrowClass matchingHigh
  simp [← BitVec.xor_assoc]

/-- The complete row (state and classical flags) can depend on the draw
    only through the corresponding local operation. Local errors are
    absorbed at logical publication, not a claim of GPU fail-stop. -/
inductive Command (R E : Type) where
  | gate (run : R → Except E R)
  | measure (wide : Bool) (run : BitVec 64 → R → Except E R)

def trace (draw : Bool → Word → Word → BitVec 64)
    (shot ordinal : Word) (row : R) : List (Command R E) → Except E R
  | [] => .ok row
  | .gate run :: rest => (run row).bind fun next => trace draw shot ordinal next rest
  | .measure wide run :: rest =>
    (run (draw wide shot ordinal) row).bind fun next =>
      trace draw shot (ordinal + 1) next rest

def narrowOnly (cmds : List (Command R E)) : Prop :=
  ∀ cmd ∈ cmds, ∀ wide f, cmd = .measure wide f → wide = false

def deviceDraw (lo hi : Word) (wide : Bool) (shot ordinal : Word) : BitVec 64 :=
  if wide then WideDraw.draw lo hi shot ordinal else
    (0 : Word) ++ sourceStream lo hi shot ordinal

def narrowDraw (key : Word) (_ : Bool) (shot ordinal : Word) : BitVec 64 :=
  (0 : Word) ++ narrowAt key shot ordinal

private theorem trace_of_equal_narrow_draws
    (left right : Bool → Word → Word → BitVec 64)
    (agree : ∀ s n, left false s n = right false s n)
    (shot ordinal : Word) (init : R) (cmds : List (Command R E)) (narrow : narrowOnly cmds) :
    trace left shot ordinal init cmds = trace right shot ordinal init cmds := by
  induction cmds generalizing ordinal init with
  | nil => rfl
  | cons cmd rest ih =>
    have remaining : narrowOnly rest := fun c mem w f eq =>
      narrow c (List.mem_cons_of_mem _ mem) w f eq
    cases cmd with
    | gate run =>
      simp only [trace]
      cases run init with
      | error _ => rfl
      | ok next => exact ih ordinal next remaining
    | measure wide run =>
      have w := narrow (.measure wide run) (by simp) wide run rfl
      subst wide
      simp only [trace, agree]
      cases run (right false shot ordinal) init with
      | error _ => rfl
      | ok next => exact ih (ordinal + 1) next remaining

theorem narrow_trace_factors (lo hi shot ordinal : Word) (init : R)
    (cmds : List (Command R E)) (narrow : narrowOnly cmds) :
    trace (deviceDraw lo hi) shot ordinal init cmds =
    trace (narrowDraw (narrowClass lo hi)) shot ordinal init cmds :=
  trace_of_equal_narrow_draws (deviceDraw lo hi) (narrowDraw (narrowClass lo hi))
    (fun _ _ => rfl) shot ordinal init cmds narrow

theorem source_cpu_advance (s : BitVec 64) :
    actualCpuAdvance s = MeasurementSeed.advance s := by
  change s * (6364136223846793005 : BitVec 64) + 1 = 6364136223846793005 * s + 1
  rw [BitVec.mul_comm s]

theorem source_cpu_grid (s : BitVec 64) :
    actualCpuTick s = (MeasurementSeed.advance s).toNat / 2048 := by
  rw [actualCpuTick, source_cpu_advance]

def cpuCursor (s : BitVec 64) : Nat → BitVec 64
  | 0 => s
  | n + 1 => cpuCursor (actualCpuAdvance s) n

theorem cpuCursor_add (s : BitVec 64) (a b : Nat) :
    cpuCursor (cpuCursor s a) b = cpuCursor s (a+b) := by
  induction a generalizing s with
  | zero => simp [cpuCursor]
  | succ a ih =>
    simp only [cpuCursor, Nat.succ_add]
    exact ih _

/-- On a completed shot, every valid measurement uses one draw, even
    a certain one. State and the classical buffer, not this cursor,
    restart. This only models cursor position before the first error. -/
def completeShots (s : BitVec 64) (measurements : Nat) : Nat → BitVec 64
  | 0 => s
  | n + 1 => completeShots (cpuCursor s measurements) measurements n

theorem completed_prefix_cursor (s : BitVec 64) (measurements shots : Nat) :
    completeShots s measurements shots = cpuCursor s (shots * measurements) := by
  induction shots generalizing s with
  | zero => simp [completeShots, cpuCursor]
  | succ n ih =>
    rw [completeShots, ih, cpuCursor_add, Nat.succ_mul, Nat.add_comm measurements]

abbrev NarrowSeeds := Fin (2^32)
abbrev IdealKeys33 := Fin (2^33)

def narrowMissing (outcome : Word → Option IdealKeys33) : Finset IdealKeys33 :=
  Finset.univ.filter fun k => some k ∉ (Finset.univ.image
    (fun s : NarrowSeeds => outcome (BitVec.ofFin s)))

theorem narrow_33_outside_support (outcome : Word → Option IdealKeys33) :
    (narrowMissing outcome).card ≥ 2^32 := by
  have h := SeededMass.missing_keys (fun s : NarrowSeeds => outcome (BitVec.ofFin s))
  simp only [Fintype.card_fin] at h
  change (narrowMissing outcome).card + 2^32 ≥ 2^33 at h
  omega

/-- Failure remains in the ambient outcome set, not a postselection. -/
theorem narrow_33_half (outcome : Word → Option IdealKeys33)
    (p q : Option IdealKeys33 → ℚ)
    (sameMass : (∑ a, p a) = ∑ a, q a)
    (absent : ∀ k ∈ narrowMissing outcome, p (some k) = 0)
    (fair : ∀ k : IdealKeys33, q (some k) = (1 : ℚ) / 2^33) :
    (1 : ℚ) / 2 ≤ SeededMass.tv p q := by
  have size : (2 : ℚ)^32 ≤ ((narrowMissing outcome).card : ℚ) := by
    exact_mod_cast narrow_33_outside_support outcome
  have gap := SeededMass.uniform_absence (narrowMissing outcome) p q
    ((1 : ℚ) / 2^33) (by positivity) sameMass absent fair
  have coeff : ((1 : ℚ) / 2) = (2 : ℚ)^32 * ((1 : ℚ) / 2^33) := by norm_num
  rw [coeff]
  exact (mul_le_mul_of_nonneg_right size (by positivity)).trans gap

#print axioms cross_lane_alias
#print axioms narrow_trace_factors
#print axioms narrow_33_half
#print axioms completed_prefix_cursor

end SeededTrace
