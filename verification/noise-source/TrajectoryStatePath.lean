import TrajectoryNormalizationBound
import GpuTrajectoryProtocol
import TrajectoryTerminal
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset

namespace TrajectoryStatePath

open scoped BigOperators
open TrajectoryNormalizationBound

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

-- The current operand/order proof expands the selected Kraus action's
-- output into real and imaginary rows. Budget the local arithmetic on the
-- *stored* inputs separately from the previous state's discrepancy.
theorem action_row {J : Type} (indices : Finset J) (k exact stored : J → F)
    (computed δ localError : F)
    (previous : ∀ j ∈ indices, |stored j-exact j| ≤ δ)
    (rounding : |computed-(∑ j ∈ indices, k j*stored j)| ≤ localError) :
    |computed-(∑ j ∈ indices, k j*exact j)| ≤ localError+(∑ j ∈ indices, |k j|)*δ := by
  let midpoint := ∑ j ∈ indices, k j*stored j
  let ideal := ∑ j ∈ indices, k j*exact j
  have differs : |midpoint-ideal| ≤ (∑ j ∈ indices, |k j|)*δ := by
    dsimp only [midpoint,ideal]
    rw [← Finset.sum_sub_distrib, Finset.sum_mul]
    apply (Finset.abs_sum_le_sum_abs ..).trans
    apply Finset.sum_le_sum
    intro j hj
    rw [← mul_sub,abs_mul]
    exact mul_le_mul_of_nonneg_left (previous j hj) (abs_nonneg _)
  change |computed-ideal| ≤ _
  rw [show computed-ideal = (computed-midpoint)+(midpoint-ideal) by ring]
  exact (abs_add_le ..).trans (add_le_add rounding differs)

def stateClose (len : Nat) (e : F) (stored ideal : Nat → Cell F) : Prop :=
  ∀ i < len, close e (stored i) (ideal i)

-- The callback read used by the actual branch is deliberately different
-- between backends. This condition imposes no second norm read on CUDA.
def usedMass {E} (backend : GpuTrajectoryProtocol.Backend) (row : List F)
    (norm : GpuTrajectoryProtocol.State F → Except E F) (scratch : GpuTrajectoryProtocol.State F)
    (branch : Nat) (invalid : E) : Except E F :=
  match backend with
  | .metal => norm scratch
  | .cuda => match row[branch]? with
    | some value => .ok value
    | none => .error invalid

theorem committed_normalized_components {E : Type} (backend : GpuTrajectoryProtocol.Backend)
    (prepare : GpuTrajectoryProtocol.State F → Nat → Except E (GpuTrajectoryProtocol.State F))
    (norm : GpuTrajectoryProtocol.State F → Except E F) (choose : List F → Except E Nat)
    (normalize : GpuTrajectoryProtocol.State F → F → Except E (GpuTrajectoryProtocol.State F))
    (original scratch output : GpuTrajectoryProtocol.State F) (ideal : Nat → Cell F)
    (mul : F → F → F) (invalid : E) (len count branch : Nat) (weights : List F)
    (allWeights : GpuTrajectoryProtocol.weights prepare norm original (List.range count) = .ok weights)
    (sameBranch : choose weights = .ok branch) (valid : branch < count)
    (reapply : prepare original branch = .ok scratch)
    {pRoot qRoot floor scale massErr hostErr actionErr mag mulErr : F}
    (scalar : usedMass backend weights norm scratch branch invalid = .ok (qRoot^2))
    (commits : normalize scratch (qRoot^2) = .ok output)
    (liveCells : ∀ i < len, NativeTrajectory.normalize len i mul scale scratch = some (i,output i))
    (positive : 0 < floor) (pFloor : floor ≤ pRoot) (qFloor : floor ≤ qRoot)
    (mass : |pRoot^2-qRoot^2| ≤ massErr) (host : |scale-1/qRoot| ≤ hostErr)
    (action : stateClose len actionErr scratch ideal)
    (fits : ∀ i < len, |(ideal i).1| ≤ mag ∧ |(ideal i).2| ≤ mag)
    (multiply : ∀ i < len, let (x,y) := scratch i
      |mul x scale-x*scale| ≤ mulErr ∧ |mul y scale-y*scale| ≤ mulErr) :
    GpuTrajectoryProtocol.commit original
      (GpuTrajectoryProtocol.step backend prepare norm choose normalize invalid original count)
        = (output,.ok ()) ∧
      stateClose len (mulErr+(hostErr+1/floor)*actionErr+mag*(hostErr+massErr/(2*floor^3)))
        output (fun i => ((ideal i).1*(1/pRoot),(ideal i).2*(1/pRoot))) := by
  constructor
  · have next : GpuTrajectoryProtocol.step backend prepare norm choose normalize invalid original count
        = normalize scratch (qRoot^2) := by
      cases backend with
      | metal =>
        have fresh : norm scratch = .ok (qRoot^2) := scalar
        simp [GpuTrajectoryProtocol.step, allWeights, Bind.bind, Except.bind, sameBranch,
          Nat.not_le_of_gt valid, reapply, fresh]
      | cuda =>
        cases saved : weights[branch]? with
        | none => simp [usedMass, saved] at scalar
        | some measured =>
          have same : measured = qRoot^2 := by simpa [usedMass, saved] using scalar
          simp [GpuTrajectoryProtocol.step, allWeights, Bind.bind, Except.bind, sameBranch,
            Nat.not_le_of_gt valid, reapply, saved, same, Pure.pure, Except.pure]
    rw [next,commits]
    rfl
  · intro i hi
    have ⟨out,here,near⟩ := native_lane_error len i hi mul scratch (ideal i)
      positive pFloor qFloor mass host (action i hi) (fits i hi) (multiply i hi).1 (multiply i hi).2
    have same : out = output i := congrArg Prod.snd (Option.some.inj (here.symm.trans (liveCells i hi)))
    simpa only [same] using near

-- At each real gate/branch boundary, the previous state's budget feeds
-- an independently certified local transition, not a final-state premise.
def prefixBudget (next : Nat → F → F) (initial : F) : Nat → F
  | 0 => initial
  | i+1 => next i (prefixBudget next initial i)

omit [IsStrictOrderedRing F] in
theorem successive_successful_cells (len count : Nat) (ideal stored : Nat → Nat → Cell F)
    (initial : F) (next : Nat → F → F)
    (start : stateClose len initial (stored 0) (ideal 0))
    (advance : ∀ i < count, ∀ e, stateClose len e (stored i) (ideal i) →
      stateClose len (next i e) (stored (i+1)) (ideal (i+1))) :
    ∀ i ≤ count, stateClose len (prefixBudget next initial i) (stored i) (ideal i) := by
  intro i
  induction i with
  | zero => exact fun _ => start
  | succ i ih =>
    intro inside
    exact advance i (Nat.lt_of_succ_le inside) _
      (ih (Nat.le_trans (Nat.le_succ i) inside))

-- The f32 terminal leaf computes re²+im²; its actual arithmetic residual
-- (single FMA versus separate operations included) has its own allowance.
theorem terminal_leaf {a b : Cell F} {δ mag localError probability : F}
    (near : close δ a b) (fits : |b.1| ≤ mag ∧ |b.2| ≤ mag)
    (rounding : |probability-(a.1^2+a.2^2)| ≤ localError) :
    |probability-(b.1^2+b.2^2)| ≤ localError+2*(δ*(2*mag+δ)) := by
  have square {x y : F} (diff : |x-y| ≤ δ) (bound : |y| ≤ mag) :
      |x^2-y^2| ≤ δ*(2*mag+δ) := by
    have add : |x+y| ≤ 2*mag+δ := by
      rw [show x+y = (x-y)+(y+y) by ring]
      have twice : |y+y| ≤ mag+mag := (abs_add_le y y).trans (add_le_add bound bound)
      exact (abs_add_le ..).trans (by linarith)
    rw [show x^2-y^2 = (x-y)*(x+y) by ring, abs_mul]
    exact mul_le_mul diff add (abs_nonneg _) ((abs_nonneg _).trans diff)
  rw [show probability-(b.1^2+b.2^2) =
    (probability-(a.1^2+a.2^2))+((a.1^2-b.1^2)+(a.2^2-b.2^2)) by ring]
  apply (abs_add_le ..).trans
  refine add_le_add rounding ((abs_add_le ..).trans ?_)
  simpa only [two_mul] using add_le_add (square near.1 fits.1) (square near.2 fits.2)

-- The compiled source's parent adds exactly its two ordered children.
-- Charge the local addition residual once per visited internal tree node.
theorem terminal_node {left right aLeft aRight aParent eLeft eRight localError : F}
    (l : |aLeft-left| ≤ eLeft) (r : |aRight-right| ≤ eRight)
    (rounding : |aParent-(aLeft+aRight)| ≤ localError) :
    |aParent-(left+right)| ≤ localError+eLeft+eRight := by
  rw [show aParent-(left+right) = (aParent-(aLeft+aRight))+(aLeft-left)+(aRight-right) by ring]
  exact (abs_add_le ..).trans (add_le_add ((abs_add_le ..).trans (add_le_add rounding l)) r)

-- Actual start: cast the draw, then multiply by the reduced root mass.
-- Split the cast, root reduction, and final multiplication residuals.
theorem root_threshold {draw storedDraw mass storedMass actual eDraw eMass eMul maxMass : F}
    (unit : |draw| ≤ 1) (root : |storedMass| ≤ maxMass)
    (cast : |storedDraw-draw| ≤ eDraw) (weight : |storedMass-mass| ≤ eMass)
    (rounding : |actual-storedDraw*storedMass| ≤ eMul) :
    |actual-draw*mass| ≤ eMul+eDraw*maxMass+eMass := by
  have first : |(storedDraw-draw)*storedMass| ≤ eDraw*maxMass := by
    rw [abs_mul]
    exact mul_le_mul cast root (abs_nonneg _) ((abs_nonneg _).trans cast)
  have second : |draw*(storedMass-mass)| ≤ eMass := by
    rw [abs_mul, ← one_mul eMass]
    exact mul_le_mul unit weight (abs_nonneg _) zero_le_one
  rw [show actual-draw*mass = (actual-storedDraw*storedMass)+
    (storedDraw-draw)*storedMass+draw*(storedMass-mass) by ring]
  exact (abs_add_le ..).trans (add_le_add ((abs_add_le ..).trans (add_le_add rounding first)) second)

-- Applies to the strict positive-mass guard or to signed (left-threshold).
-- Exact equality is not classified as interior unless the budget allows
-- its comparison to transfer; no near-boundary backend equality is claimed.
theorem positive_margin {ideal machine e : F} (closeScore : |machine-ideal| ≤ e)
    (margin : ideal ≤ -e ∨ e < ideal) : (0 < machine ↔ 0 < ideal) := by
  have err := abs_le.mp closeScore
  have nonneg := (abs_nonneg _).trans closeScore
  rcases margin with below | above
  · constructor <;> intro h <;> exfalso <;> linarith [err.1,err.2]
  · constructor <;> intro h <;> linarith [err.1,err.2]

-- At a strict right turn, the next recorded threshold is a local rounded
-- subtraction (not a rebuilt flat CDF); the left/zero-side paths keep it.
theorem residual_threshold {actual ideal measuredLeft exactLeft updated δ leftErr localError : F}
    (current : |actual-ideal| ≤ δ) (left : |measuredLeft-exactLeft| ≤ leftErr)
    (round : |updated-(actual-measuredLeft)| ≤ localError) :
    |updated-(ideal-exactLeft)| ≤ localError+δ+leftErr := by
  rw [show updated-(ideal-exactLeft) =
    ((updated-(actual-measuredLeft))+(actual-ideal))-(measuredLeft-exactLeft) by ring]
  exact (abs_sub ..).trans
    (add_le_add ((abs_add_le ..).trans (add_le_add round current)) left)

-- Transfer one executed terminal descent. The same child and an explicit
-- residual bound are conclusions, not unverified final path assumptions.
-- The root finite/sentinel gate and checked 64-bit result are checked separately.
theorem terminal_step (node : Nat) (sub : F → F → F)
    {left right threshold aLeft aRight aThreshold eLeft eRight eThreshold eSub : F}
    (leftClose : |aLeft-left| ≤ eLeft) (rightClose : |aRight-right| ≤ eRight)
    (thresholdClose : |aThreshold-threshold| ≤ eThreshold)
    (leftMargin : left ≤ -eLeft ∨ eLeft < left)
    (rightMargin : right ≤ -eRight ∨ eRight < right)
    (compareMargin : left-threshold ≤ -(eLeft+eThreshold) ∨ eLeft+eThreshold < left-threshold)
    (localSub : |sub aThreshold aLeft-(aThreshold-aLeft)| ≤ eSub) :
    let ideal := NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun a b => decide (a < b))
      (·-·) node left right threshold
    let actual := NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun a b => decide (a < b))
      sub node aLeft aRight aThreshold
    actual.1 = ideal.1 ∧ |actual.2-ideal.2| ≤ eSub+eThreshold+eLeft := by
  have sameLeft : aLeft ≤ 0 ↔ left ≤ 0 := by
    simpa only [not_lt] using not_congr (positive_margin leftClose leftMargin)
  have sameRight : aRight ≤ 0 ↔ right ≤ 0 := by
    simpa only [not_lt] using not_congr (positive_margin rightClose rightMargin)
  have score : |(aLeft-aThreshold)-(left-threshold)| ≤ eLeft+eThreshold := by
    rw [show (aLeft-aThreshold)-(left-threshold) = (aLeft-left)-(aThreshold-threshold) by ring]
    exact (abs_sub ..).trans (add_le_add leftClose thresholdClose)
  have sameSplit : aThreshold < aLeft ↔ threshold < left := by
    simpa only [sub_pos] using positive_margin score compareMargin
  have unchanged := thresholdClose.trans (show eThreshold ≤ eSub+eThreshold+eLeft by
    linarith [(abs_nonneg _).trans localSub,(abs_nonneg _).trans leftClose])
  by_cases hLeft : left ≤ 0
  · have hAL := sameLeft.mpr hLeft
    simp [NativeTrajectory.terminalStep,hLeft,hAL,unchanged]
  · have hAL := mt sameLeft.mp hLeft
    by_cases hRight : right ≤ 0
    · have hAR := sameRight.mpr hRight
      simp [NativeTrajectory.terminalStep,hLeft,hAL,hRight,hAR,unchanged]
    · have hAR := mt sameRight.mp hRight
      by_cases hSplit : threshold < left
      · have hAS := sameSplit.mpr hSplit
        simp [NativeTrajectory.terminalStep,hLeft,hAL,hRight,hAR,hSplit,hAS,unchanged]
      · have hAS := mt sameSplit.mp hSplit
        have rightward := residual_threshold thresholdClose leftClose localSub
        simp [NativeTrajectory.terminalStep,hLeft,hAL,hRight,hAR,hSplit,hAS,rightward]

-- Repeat the actual heap descent on the ideal visited nodes. A bound on
-- the initial threshold comes from the root mass and encoded random draw;
-- it is separate from the subtraction error charged only on right turns.
def nextNode (sub : F → F → F) (mass : Nat → F) (state : Nat × F) : Nat × F :=
  NativeTrajectory.terminalStep (fun x => decide (x ≤ 0)) (fun a b => decide (a < b))
    sub state.1 (mass (state.1*2)) (mass (state.1*2+1)) state.2

theorem same_terminal_prefix (count : Nat) (sub : F → F → F)
    (idealMass actualMass : Nat → F) (ideal actual : Nat → Nat × F)
    (leftErr rightErr subErr : Nat → F) (initial : F)
    (start : (actual 0).1 = (ideal 0).1 ∧ |(actual 0).2-(ideal 0).2| ≤ initial)
    (exactSteps : ∀ k < count, ideal (k+1) = nextNode (·-·) idealMass (ideal k))
    (actualSteps : ∀ k < count, actual (k+1) = nextNode sub actualMass (actual k))
    (bounds : ∀ k < count,
      let left := (ideal k).1*2
      let t := (ideal k).2
      let e := prefixBudget (fun j x => subErr j+x+leftErr j) initial k
      |actualMass left-idealMass left| ≤ leftErr k ∧
      |actualMass (left+1)-idealMass (left+1)| ≤ rightErr k ∧
      (idealMass left ≤ -(leftErr k) ∨ leftErr k < idealMass left) ∧
      (idealMass (left+1) ≤ -(rightErr k) ∨ rightErr k < idealMass (left+1)) ∧
      (idealMass left-t ≤ -(leftErr k+e) ∨ leftErr k+e < idealMass left-t) ∧
      |sub (actual k).2 (actualMass left)-((actual k).2-actualMass left)| ≤ subErr k) :
    ∀ k ≤ count, (actual k).1 = (ideal k).1 ∧
      |(actual k).2-(ideal k).2| ≤ prefixBudget (fun j x => subErr j+x+leftErr j) initial k := by
  intro k
  induction k with
  | zero => exact fun _ => start
  | succ k ih =>
    intro inside
    obtain ⟨same, threshold⟩ := ih (Nat.le_trans (Nat.le_succ k) inside)
    have step := Nat.lt_of_succ_le inside
    obtain ⟨l,r,lg,rg,cg,residual⟩ := bounds k step
    have linked := terminal_step (ideal k).1 sub l r threshold lg rg cg residual
    rw [actualSteps k step, exactSteps k step]
    simpa only [nextNode,same,prefixBudget] using linked

-- Only a complete sequence of admitted terminal keys yields the public
-- integer rows. A typed failure is not represented by a fabricated key.
theorem admitted_counts {E : Type} (actual ideal : Nat → Except E Nat)
    (shots : List Nat) (rows : TrajectoryTerminal.Rows)
    (same : ∀ i ∈ shots, actual i = ideal i) :
    TrajectoryTerminal.collect actual rows shots = TrajectoryTerminal.collect ideal rows shots := by
  induction shots generalizing rows with
  | nil => rfl
  | cons i tail ih =>
    simp only [TrajectoryTerminal.collect, same i (by simp)]
    split
    · rfl
    · exact ih _ (fun j hj => same j (by simp [hj]))

#print axioms committed_normalized_components
#print axioms successive_successful_cells
#print axioms terminal_leaf
#print axioms terminal_node
#print axioms root_threshold
#print axioms positive_margin
#print axioms same_terminal_prefix
#print axioms admitted_counts

end TrajectoryStatePath
