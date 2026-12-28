import CudaAdmission
import ShotOutcomeWidth

namespace DistributionCuda.Entry
open ShotOutcomeWidth

-- The caller supplies limits and individual launch/allocation replies, never a size.
namespace Workspace
inductive Backend where
  | metal (alignment : Nat) | cuda
  deriving DecidableEq

inductive Check where
  | overflow | page | grid (level operand : Nat) | storage (device : Backend)
  deriving DecidableEq

inductive GridError where
  | overflow | unsupported | backend

def aligned (bytes alignment : Nat) :=
  if bytes % alignment = 0 then bytes else bytes + (alignment - bytes % alignment)

def tile (n : Nat) := (n + ActualWideRank.tileSize - 1) / ActualWideRank.tileSize

def levels : Nat → Nat → Option (List Nat)
  | 0, _ => none
  | fuel+1, n =>
    let next := tile n
    if next = 1 then some [next] else (levels fuel next).map (next :: ·)

-- Six slots cover every representable power of two. This is not an arity gate.
theorem fits (fuel n : Nat) (positive : 1 < n) (bound : n ≤ 4096^fuel) :
    ∃ counts, levels fuel n = some counts ∧ counts.sum ≤ n ∧ counts.sum ≤ 2 * tile n := by
  induction fuel generalizing n with
  | zero => simp at bound; omega
  | succ fuel ih =>
    rw [levels]
    have step : 0 < tile n ∧ 2 * tile n ≤ n ∧ tile n ≤ 4096^fuel := by
      rw [Nat.pow_succ] at bound
      unfold tile ActualWideRank.tileSize
      omega
    by_cases last : tile n = 1
    · exact ⟨[1],by simp [last],by simp; omega,by simp; omega⟩
    obtain ⟨rest,h,size,_⟩ := ih (tile n) (by omega) step.2.2
    exact ⟨tile n :: rest,by simp [last,h],by rw [List.sum_cons]; omega,
      by rw [List.sum_cons]; omega⟩

def bytes (rows : Nat) (counts : List Nat) :=
  rows * counts.sum * (ActualWideRank.limbs + 1) * 4

theorem smaller (rows bins : Nat) (wide : 2^32 < bins) (host : bins < 2^64) :
    ∃ counts, levels 6 bins = some counts ∧ bytes rows counts ≤ rows * bins * 4 := by
  obtain ⟨counts,layout,_,size⟩ := fits 6 bins (by omega) (by omega)
  refine ⟨counts,layout,?_⟩
  unfold bytes ActualWideRank.limbs
  rw [Nat.mul_assoc rows counts.sum]
  apply Nat.mul_le_mul_right
  apply Nat.mul_le_mul_left
  unfold tile ActualWideRank.tileSize at size
  omega

-- A later, smaller measurement reuses the maximum tree, including a shorter root path.
theorem monotone (fuel x y : Nat) (pos : 1 < x) (le : x ≤ y)
    (small large : List Nat) (sx : levels fuel x = some small)
    (sy : levels fuel y = some large) : small.sum ≤ large.sum := by
  induction fuel generalizing x y small large with
  | zero => cases sx
  | succ fuel ih =>
    have step : 0 < tile x ∧ tile x ≤ tile y := by
      unfold tile ActualWideRank.tileSize
      omega
    rw [levels] at sx sy
    by_cases endX : tile x = 1
    · simp only [endX,↓reduceIte,Option.some.injEq] at sx
      subst small
      split at sy
      · cases sy; simp; omega
      · cases h : levels fuel (tile y) <;> rw [h] at sy <;> cases sy
        simp; omega
    have endY : tile y ≠ 1 := by omega
    simp only [endX,endY,↓reduceIte] at sx sy
    cases hx : levels fuel (tile x) <;> rw [hx] at sx <;> cases sx
    cases hy : levels fuel (tile y) <;> rw [hy] at sy <;> cases sy
    exact Nat.add_le_add step.2 (ih _ _ (by omega) step.2 _ _ hx hy)

theorem reuse (rows k peak : Nat) (wide : 32 < k) (le : k ≤ peak) (host : peak < 64) :
    ∃ counts largest, levels 6 (2^k) = some counts ∧ levels 6 (2^peak) = some largest ∧
      bytes rows counts ≤ bytes rows largest ∧ bytes rows largest ≤ rows * 2^peak * 4 := by
  have low := Nat.pow_lt_pow_right (by decide : (1:Nat) < 2) wide
  have high := Nat.pow_lt_pow_right (by decide : (1:Nat) < 2) host
  have order := Nat.pow_le_pow_right (by decide : (0:Nat) < 2) le
  obtain ⟨xs,hx,_⟩ := smaller rows (2^k) low (by omega)
  obtain ⟨ys,hy,cap⟩ := smaller rows (2^peak) (by omega) high
  exact ⟨xs,ys,hx,hy,Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
    (Nat.mul_le_mul_left rows (monotone 6 _ _ (by omega) order xs ys hx hy))),cap⟩

theorem aligned_mono (x y a : Nat) (order : x ≤ y) (positive : 0 < a) :
    aligned x a ≤ aligned y a := by
  have dx := Nat.div_add_mod x a
  have dy := Nat.div_add_mod y a
  have small := Nat.mod_lt x positive
  have le := Nat.div_le_div_right (c := a) order
  rcases Nat.eq_or_lt_of_le le with eq | lt
  · rw [eq] at dx
    unfold aligned
    split <;> split <;> omega
  · have gap := Nat.mul_le_mul_left a lt
    rw [Nat.mul_succ] at gap
    have rem := Nat.mod_lt y positive
    unfold aligned
    split <;> split <;> omega

-- A stable page limit cannot first be exceeded here after the larger
-- probability page passed. Allocation and launch can still fail.
theorem page_covered (rows bins a cap : Nat) (wide : 2^32 < bins) (host : bins < 2^64)
    (positive : 0 < a) (prior : aligned (rows * bins * 4) a ≤ cap) :
    ∃ counts, levels 6 bins = some counts ∧ aligned (bytes rows counts) a ≤ cap := by
  obtain ⟨counts,h,size⟩ := smaller rows bins wide host
  exact ⟨counts,h,Nat.le_trans (aligned_mono _ _ _ size positive) prior⟩

abbrev Step := Check × Nat

def steps (device : Backend) (rows bins operand : Nat) : List Step :=
  if rows = 0 ∨ sourceOutcomeWords bins = 1 then [] else
  match levels 6 bins with
  | none => [(.overflow,0)]
  | some counts =>
    let size := bytes rows counts
    let asked := match device with | .metal a => aligned size a | .cuda => size
    if asked ≥ 2^64 then [(.overflow,asked)] else
    [(.page,asked)] ++
      counts.zipIdx.map (fun (count,i) => (.grid i (max (size/4) operand),rows * count)) ++
      [(.storage device,size)]

theorem route (device : Backend) (rows operand k selected stale : Nat)
    (active : rows ≠ 0) (host : k < 64) (valid : selected < 2^k) :
    (steps device rows (2^k) operand = [] ↔ k ≤ 32) ∧
    loadOutcome (2^k) (storeOutcome (2^k) selected stale) = selected := by
  refine ⟨?_,native_result_roundtrip k selected stale host valid⟩
  unfold steps
  simp only [active,false_or,narrow_mode_iff]
  split
  · simp_all
  · cases device <;> cases levels 6 (2^k) <;> simp_all <;> split <;> simp_all

def check (cap : Nat) (grid : Nat → Nat → Nat → Except GridError Unit)
    (allocate : Nat → Bool) (site : Check) (units : Nat) : Except Native Unit :=
  match site with
  | .overflow => .error .ResourceSizeOverflow
  | .page => if cap < units then .error (.ResourceLimitExceeded units cap) else .ok ()
  | .grid i operand => (grid i units operand).mapError fun
    | .overflow => .ResourceSizeOverflow
    | .unsupported => .UnsupportedCapability
    | .backend => .BackendExecutionFailed
  | .storage device =>
    if allocate units then .ok () else
    match device with
    | .metal _ => .error .BackendExecutionFailed
    | .cuda => .error (.ResourceAllocationFailed units)

-- Finite checks use byte counts only. The probability page precedes the tree.
private def simulate (device : Backend) (rows cap : Nat) (badGrid : Option Nat)
    (storage : Bool) : Option Surface :=
  let probability := rows * 2^33 * 4
  let visits := (Check.page,probability) :: steps device rows (2^33) (probability/4)
  let visit := fun (entry : Step) (size : Nat) =>
    check cap (fun i _ _ => if some i = badGrid then .error .overflow else .ok ())
      (fun _ => storage) entry.1 size
  match (DeviceResources.acquire Prod.snd visit (fun _ => .ok ()) visits []).1 with
  | .error e => some (expose e)
  | .ok _ => none

example : steps .cuda 1 (2^32) (2^32) = [] := by decide
example : steps (.metal 256) 3 (2^33) (3 * 2^33) =
    [(.page,302063872),(.grid 0 (3 * 2^33),3 * 2^21),(.grid 1 (3 * 2^33),1536),
      (.grid 2 (3 * 2^33),3),(.storage (.metal 256),302063760)] := by decide

example : simulate .cuda 1 (2^35-1) (some 0) false =
    some (expose (.ResourceLimitExceeded (2^35) (2^35-1))) := by decide
example : simulate .cuda 1 (2^35) (some 1) false =
    some (expose .ResourceSizeOverflow) := by decide
example : simulate .cuda 1 (2^35) none false =
    some (expose (.ResourceAllocationFailed 100687920)) := by decide
example : simulate (.metal 256) 3 (3 * 2^35) none false =
    some (expose .BackendExecutionFailed) := by decide

-- Only 33 descriptors and two words are evaluated, never a state-sized vector.
theorem high_key :
    simulate .cuda 1 (2^35) none true = none ∧
    simulate (.metal 256) 3 (3 * 2^35) none true = none ∧
    MeasurementHistory.key 2 [(loadOutcome (2^33) (storeOutcome (2^33) (2^32) 0),
      List.range 33,List.range 33)] = 2^32 := by
  rw [wide_target32_survives.1]
  decide

#print axioms page_covered
#print axioms high_key
#print axioms reuse
#print axioms route
#print axioms smaller
end Workspace
end DistributionCuda.Entry
