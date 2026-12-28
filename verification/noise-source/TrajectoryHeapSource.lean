import TrajectoryHeapSpec
import TrajectoryStatePath

/-! Correspondence to the fixed Rust terminal selector projection, not a
reconstruction of GPU driver semantics or of the floating-point error budget.
The independent complete heap and its addressed Born key are in HeapSpec. -/
namespace TrajectoryHeapSource

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def exactChild (node : Nat) (left threshold : F) : Nat × F :=
  if threshold < left then (node*2,threshold) else (node*2+1,threshold-left)

-- Read the left and right child at the complete heap node. An exact
-- successfully admitted threshold means source zero guards agree with
-- independent half-open partition, including the residual when left=0.
theorem native_exact_child (node : Nat) {left right threshold : F}
    (leftNonnegative : 0 ≤ left) (lower : 0 ≤ threshold) (upper : threshold < left+right) :
    NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun a b => decide (a < b))
      (·-·) node left right threshold = exactChild node left threshold := by
  by_cases le : left ≤ 0
  · have zero : left = 0 := le_antisymm le leftNonnegative
    simp [NativeTrajectory.terminalStep,exactChild,zero,not_lt_of_ge lower]
  · by_cases re : right ≤ 0
    · have leftwards : threshold < left := by linarith
      simp [NativeTrajectory.terminalStep,exactChild,le,re,leftwards]
    · simp [NativeTrajectory.terminalStep,exactChild,le,re]

-- A recorded projected read/compare/subtract with its local residuals
-- takes the same child as the independent exact heap, under explicit
-- finite comparison margins. Does not prove the actual read contents.
theorem bounded_partition_child (node : Nat) (sub : F → F → F)
    {left right threshold aLeft aRight aThreshold eLeft eRight eThreshold eSub : F}
    (leftNonnegative : 0 ≤ left) (lower : 0 ≤ threshold) (upper : threshold < left+right)
    (leftClose : |aLeft-left| ≤ eLeft) (rightClose : |aRight-right| ≤ eRight)
    (thresholdClose : |aThreshold-threshold| ≤ eThreshold)
    (leftMargin : left ≤ -eLeft ∨ eLeft < left)
    (rightMargin : right ≤ -eRight ∨ eRight < right)
    (compareMargin : left-threshold ≤ -(eLeft+eThreshold) ∨ eLeft+eThreshold < left-threshold)
    (localSub : |sub aThreshold aLeft-(aThreshold-aLeft)| ≤ eSub) :
    let actual := NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun a b => decide (a < b))
      sub node aLeft aRight aThreshold
    let ideal := exactChild node left threshold
    actual.1 = ideal.1 ∧ |actual.2-ideal.2| ≤ eSub+eThreshold+eLeft := by
  simpa only [native_exact_child node leftNonnegative lower upper] using
    (TrajectoryStatePath.terminal_step node sub leftClose rightClose thresholdClose
      leftMargin rightMargin compareMargin localSub)

-- Replay the freshly lowered Rust order on independently constructed
-- exact child masses. The recursion here is the complete tree's depth,
-- not an assumption about when a hardware loop has to stop.
open TrajectoryHeapSpec in
def nativeAddress {depth : Nat} : Complete F depth → F → Nat → Nat
  | .leaf _, _, node => node
  | .fork l r, threshold, node =>
    let next := NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun a b => decide (a < b))
      (·-·) node (mass l) (mass r) threshold
    if next.1 = node*2 then nativeAddress l next.2 next.1 else nativeAddress r next.2 next.1

open TrajectoryHeapSpec in
theorem native_address_exact {depth : Nat} (tree : Complete F depth) (threshold : F) (node : Nat)
    (nonnegative : ∀ w ∈ weights tree, 0 ≤ w) (lower : 0 ≤ threshold) (upper : threshold < mass tree) :
    nativeAddress tree threshold node = address tree threshold node := by
  induction tree generalizing threshold node with
  | leaf w => rfl
  | @fork d l r ihl ihr =>
    have hl : ∀ w ∈ weights l, 0 ≤ w := fun w hw => nonnegative w (by simp [weights,hw])
    have hr : ∀ w ∈ weights r, 0 ≤ w := fun w hw => nonnegative w (by simp [weights,hw])
    have pl : 0 ≤ mass l := List.sum_nonneg hl
    rw [mass_fork] at upper
    have cell := native_exact_child node pl lower upper
    have index : 2*node = node*2 := by omega
    by_cases hit : threshold < mass l
    · simpa only [nativeAddress,address,cell,exactChild,hit,ite_eq_left,index] using
        ihl threshold (node*2) hl lower hit
    · have goRight : ¬ node*2+1 = node*2 := by omega
      have lowerRight : 0 ≤ threshold-mass l := sub_nonneg.mpr (le_of_not_gt hit)
      have upperRight : threshold-mass l < mass r := by linarith
      simpa only [nativeAddress,address,cell,exactChild,hit,ite_false,goRight,index] using
        ihr (threshold-mass l) (node*2+1) hr lowerRight upperRight

open TrajectoryHeapSpec in
theorem exact_source_born_key {n : Nat} (depth : Nat) (v : TrajectorySpec.State n F)
    (dimension : n = 2^depth) (draw : F)
    (nonzero : 0 < TrajectorySpec.mass v) (lo : 0 ≤ draw) (hi : draw < 1) :
    ∃ (tree : Complete F depth) (i : Fin n),
      weights tree = List.ofFn (TrajectorySpec.born v) ∧
      TrajectorySpec.terminal v draw i ∧
      nativeAddress tree (draw*mass tree) 1 = n+i.val ∧
      nativeAddress tree (draw*mass tree) 1-n = i.val ∧
      nativeAddress tree (draw*mass tree) 1 < 2*n := by
  obtain ⟨tree,key,leaves,spec,encoded,decoded,bound⟩ :=
    addressed_born_key depth v dimension draw nonzero lo hi
  have norm : 0 < mass tree := by simpa [mass,leaves,TrajectorySpec.mass] using nonzero
  have allWeights : ∀ w ∈ weights tree, 0 ≤ w := by
    intro w hw
    rw [leaves] at hw
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hw
    exact TrajectorySpec.born_nonnegative v i
  have exactAddress := native_address_exact tree (draw*mass tree) 1 allWeights
    (mul_nonneg lo norm.le) (by simpa using mul_lt_mul_of_pos_right hi norm)
  exact ⟨tree,key,leaves,spec,by rwa [exactAddress],by rwa [exactAddress],by rwa [exactAddress]⟩

#print axioms native_exact_child
#print axioms bounded_partition_child
#print axioms exact_source_born_key
end TrajectoryHeapSource
