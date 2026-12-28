import DensityTrajectoryLaw
import QuriTrajectoryBridge
import TerminalPayload
import NativeCpuTrajectory
import Lean.Util.CollectAxioms

open scoped BigOperators
open DensityTrajectoryLaw
open Lean Elab Command

-- Require the reached-path product, not merely a declaration name.
example (parent terminal : ℚ) (steps : List (ℚ × ℚ))
    (root : 0 < parent) (reached : ∀ step ∈ steps, 0 < step.1 ∧ 0 < step.2) :
    pathProbability parent terminal steps = terminal / (parent * (steps.map Prod.snd).prod) :=
  path_probability parent terminal steps root reached

-- Demand exact equality on every terminal key when all path totals are one.
example {H K : Type} (paths : Finset H) (keys : Finset K)
    (raw : H → K → ℚ) (totals : H → ℚ) (tp : ∀ p ∈ paths, totals p = 1)
    (unit : ∑ k ∈ keys, ∑ p ∈ paths, raw p k / totals p = 1) :
    ∀ k ∈ keys, marginal paths raw k / (∑ j ∈ keys, marginal paths raw j) =
      marginal paths (fun p j => raw p j / totals p) k :=
  exactly_preserving paths keys raw totals tp unit

-- Exact CPU application order is consumed at the existing QURI boundary.
example {A : Type} (original : List (QuriTrajectoryBridge.Application A)) (index : Nat) :
    QuriTrajectoryBridge.sourceApplication original index = original[index]? :=
  QuriTrajectoryBridge.exact_application original index

-- Exact lifts of the live local threshold and the corresponding normalized
-- half-open interval. No multiplication as performed on finite hardware is assumed exact.
example (weights : List ℚ) (draw low high : ℚ) (positive : 0 < weights.sum) :
    let threshold := NativeCpuTrajectory.branchThreshold List.sum (· * ·) draw weights
    low ≤ threshold ∧ threshold < high ↔ low / weights.sum ≤ draw ∧ draw < high / weights.sum := by
  simp only [NativeCpuTrajectory.branchThreshold]
  rw [div_le_iff₀ positive, lt_div_iff₀ positive]

private theorem diagonal_total (diagonal : List ℚ) (value : Nat → ℚ)
    (same : ∀ k < diagonal.length, diagonal[k]? = some (value k)) :
    diagonal.sum = ∑ k ∈ Finset.range diagonal.length, value k := by
  induction diagonal using List.reverseRecOn with
  | nil => simp
  | append_singleton tail a ih =>
    have here := same tail.length (by simp)
    rw [List.getElem?_append_right le_rfl, Nat.sub_self] at here
    have last : a = value tail.length := by simpa using here
    rw [List.length_append, List.length_singleton, Finset.sum_range_succ, List.sum_append]
    rw [ih fun k hk => (List.getElem?_append_left hk).symm.trans
      (same k (by simp; omega)), last]
    simp

/-- The earlier refinements supply the same exact stored operator and initial
    state. 'unit' is normalization of a complete mathematical trajectory tree,
    not an assumption on native frequencies or on the density trace. -/
theorem ideal_weights_and_trajectory {H : Type}
    (paths : Finset H) (raw : H → Nat → ℚ) (diagonal : List ℚ)
    (steps : H → List (ℚ × ℚ)) (errors : List ℚ)
    (reached : ∀ p ∈ paths, ∀ step ∈ steps p, 0 < step.1 ∧ 0 < step.2)
    (admitted : ∀ p ∈ paths, List.Forall₂
      (fun step err => 0 ≤ err ∧ err < 1 ∧ 1 - err ≤ step.2 ∧ step.2 ≤ 1 + err)
      (steps p) errors)
    (nonnegative : ∀ p ∈ paths, ∀ k ∈ Finset.range diagonal.length, 0 ≤ raw p k)
    (unit : ∑ k ∈ Finset.range diagonal.length, ∑ p ∈ paths, pathProbability 1 (raw p k) (steps p) = 1)
    (nonempty : paths.Nonempty)
    (sameKeys : ∀ k < diagonal.length, diagonal[k]? = some (marginal paths raw k))
    (shots : Nat) (positive : 0 < shots) :
    let Z := diagonal.sum
    ∃ rows, TerminalPayload.ideal (.ok (TerminalPayload.normalize diagonal Z)) shots = .ok rows ∧
      (∀ k ∈ Finset.range diagonal.length, ∀ w, (k, w) ∈ rows ↔
        w = (marginal paths raw k / Z) * (shots : ℚ) ∧ 0 < w) ∧
      lowerTotal errors ≤ Z ∧ Z ≤ upperTotal errors ∧
      (∑ k ∈ Finset.range diagonal.length, |marginal paths raw k / Z -
        marginal paths (fun p j => pathProbability 1 (raw p j) (steps p)) k|)
        ≤ (upperTotal errors - lowerTotal errors) / lowerTotal errors := by
  have atPath p (hp : p ∈ paths) k :
      pathProbability 1 (raw p k) (steps p) = raw p k / pathTotal (steps p) := by
    simpa only [one_mul] using path_probability 1 (raw p k) (steps p) zero_lt_one (reached p hp)
  have normal : ∑ k ∈ Finset.range diagonal.length, ∑ p ∈ paths, raw p k / pathTotal (steps p) = 1 :=
    (Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun p hp => (atPath p hp k).symm).trans unit
  obtain ⟨p, hp⟩ := nonempty
  have law := terminal_gap paths (Finset.range diagonal.length) raw (fun q => pathTotal (steps q))
    (total_bounds _ _ (admitted p hp)).1
    (fun q hq => (total_bounds _ _ (admitted q hq)).2) nonnegative normal
  dsimp only at law ⊢
  rw [← diagonal_total diagonal (marginal paths raw) sameKeys] at law
  obtain ⟨rows, encoded, _, membership⟩ := TerminalPayload.ideal_public diagonal
    diagonal.sum shots positive
  refine ⟨rows, encoded, ?_, law.1, law.2.1, ?_⟩
  · intro k hk w
    rw [membership, sameKeys k (Finset.mem_range.mp hk)]
    simp only [Option.some.injEq, exists_eq_left']
    tauto
  · have each k :
        marginal paths (fun p j => pathProbability 1 (raw p j) (steps p)) k =
        marginal paths (fun p j => raw p j / pathTotal (steps p)) k :=
      Finset.sum_congr rfl fun p hp => atPath p hp k
    simpa only [each] using law.2.2

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``path_probability, ``total_bounds, ``terminal_gap, ``exactly_preserving,
      ``ideal_weights_and_trajectory] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do throwError "unexpected density-trajectory axiom: {name} {extra}"

-- Consume the joint result, not just the constituent model laws. Each term on
-- the expected trajectory side divides by that history's own reached product.
example {H : Type} (paths : Finset H) (raw : H → Nat → ℚ) (diagonal : List ℚ)
    (steps : H → List (ℚ × ℚ)) (errors : List ℚ)
    (reached : ∀ p ∈ paths, ∀ step ∈ steps p, 0 < step.1 ∧ 0 < step.2)
    (admitted : ∀ p ∈ paths, List.Forall₂
      (fun step err => 0 ≤ err ∧ err < 1 ∧ 1 - err ≤ step.2 ∧ step.2 ≤ 1 + err)
      (steps p) errors)
    (nonnegative : ∀ p ∈ paths, ∀ k ∈ Finset.range diagonal.length, 0 ≤ raw p k)
    (unit : ∑ k ∈ Finset.range diagonal.length, ∑ p ∈ paths, pathProbability 1 (raw p k) (steps p) = 1)
    (nonempty : paths.Nonempty)
    (sameKeys : ∀ k < diagonal.length, diagonal[k]? = some (∑ p ∈ paths, raw p k))
    (shots : Nat) (positive : 0 < shots) :
    ∃ rows, TerminalPayload.ideal (.ok (TerminalPayload.normalize diagonal diagonal.sum)) shots =
      .ok rows ∧
      (∀ k ∈ Finset.range diagonal.length, ∀ w, (k, w) ∈ rows ↔
        w = ((∑ p ∈ paths, raw p k) / diagonal.sum) * (shots : ℚ) ∧ 0 < w) ∧
      lowerTotal errors ≤ diagonal.sum ∧ diagonal.sum ≤ upperTotal errors ∧
      (∑ k ∈ Finset.range diagonal.length, |(∑ p ∈ paths, raw p k) / diagonal.sum -
        (∑ p ∈ paths, raw p k / ((steps p).map Prod.snd).prod)|)
        ≤ (upperTotal errors - lowerTotal errors) / lowerTotal errors := by
  have localMass k : marginal paths (fun p j => pathProbability 1 (raw p j) (steps p)) k =
      ∑ p ∈ paths, raw p k / ((steps p).map Prod.snd).prod :=
    Finset.sum_congr rfl fun p hp => by
      simpa only [one_mul, pathTotal] using path_probability 1 (raw p k) (steps p) zero_lt_one (reached p hp)
  simp only [← localMass]
  exact ideal_weights_and_trajectory paths raw diagonal steps errors reached admitted
    nonnegative unit nonempty sameKeys shots positive

run_cmd logInfo "Density/trajectory: original public key, local product, exact TP, and L1 comparison checked"
