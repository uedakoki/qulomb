import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace SeededMass

variable {S H A B : Type}

section Fibres
variable [DecidableEq H]

/-- A call may abort; include that in the history/result type rather
    than dropping its seeds from the distribution. -/
def fibre (seeds : Finset S) (history : S → H) (h : H) : Finset S :=
  seeds.filter fun seed => history seed = h

theorem child_le_parent (seeds : Finset S) (history : S → H) (branch : S → A)
    [DecidableEq A] (h : H) (a : A) :
    (fibre seeds (fun s => (history s, branch s)) (h,a)).card ≤
      (fibre seeds history h).card := by
  apply Finset.card_le_card
  intro s hs
  obtain ⟨inSeeds, eq⟩ := Finset.mem_filter.mp hs
  exact Finset.mem_filter.mpr ⟨inSeeds, congrArg Prod.fst eq⟩

theorem disjoint_histories (seeds : Finset S) (history : S → H) {h k : H} (different : h ≠ k) :
    Disjoint (fibre seeds history h) (fibre seeds history k) := by
  apply Finset.disjoint_left.mpr
  intro s hs ht
  exact different ((Finset.mem_filter.mp hs).2.symm.trans (Finset.mem_filter.mp ht).2)

theorem child_partition [Fintype A] [DecidableEq A] (seeds : Finset S)
    (history : S → H) (branch : S → A) (h : H) :
    (∑ a, (fibre seeds (fun s => (history s, branch s)) (h,a)).card) =
      (fibre seeds history h).card := by
  simp only [fibre, Finset.card_filter, Prod.mk.injEq]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro s _
  by_cases same : history s = h
  · simp [same]
  · simp [same]

end Fibres

/-- A uniform full-seed probability splits by the actual prior fibre,
    not by independently redrawing another seed for the next gate. -/
theorem conditional_mass (all parent child : ℚ)
    (nonempty : parent ≠ 0) :
    (parent / all) * (child / parent) = child / all := by
  calc
    _ = (child * parent) / (all * parent) := by rw [div_mul_div_comm, mul_comm parent child]
    _ = _ := mul_div_mul_right _ _ nonempty

def tv [Fintype A] (p q : A → ℚ) : ℚ :=
  (∑ a, |p a - q a|) / 2

/-- Only the rows of Q used in the proof need sum to one. Values of its
    kernel at zero-mass histories can be chosen arbitrarily normalized. -/
theorem extend_joint [Fintype H] [Fintype A]
    (p q : H → ℚ) (actual ideal : H → A → ℚ)
    (p₀ : ∀ h, 0 ≤ p h) (ideal₀ : ∀ h a, 0 ≤ ideal h a)
    (normalized : ∀ h, ∑ a, ideal h a = 1) :
    tv (fun ha : H × A => p ha.1 * actual ha.1 ha.2)
        (fun ha : H × A => q ha.1 * ideal ha.1 ha.2) ≤
      tv p q + ∑ h, p h * tv (actual h) (ideal h) := by
  have atCell (h : H) (a : A) :
      |p h * actual h a - q h * ideal h a| ≤
        p h * |actual h a - ideal h a| + |p h - q h| * ideal h a := by
    rw [show p h * actual h a - q h * ideal h a =
      p h * (actual h a - ideal h a) + (p h - q h) * ideal h a by ring]
    simpa [abs_mul, abs_of_nonneg (p₀ h), abs_of_nonneg (ideal₀ h a)] using
      abs_add_le (p h * (actual h a - ideal h a)) ((p h - q h) * ideal h a)
  have sumBound :
      (∑ h, ∑ a, |p h * actual h a - q h * ideal h a|) ≤
      (∑ h, p h * ∑ a, |actual h a - ideal h a|) + ∑ h, |p h - q h| := by
    calc
      _ ≤ ∑ h, ∑ a, (p h * |actual h a - ideal h a| + |p h - q h| * ideal h a) :=
        Finset.sum_le_sum fun h _ => Finset.sum_le_sum fun a _ => atCell h a
      _ = _ := by
        simp_rw [Finset.sum_add_distrib, ← Finset.mul_sum, normalized, mul_one]
  unfold tv
  rw [Fintype.sum_prod_type]
  have eq (h : H) : p h * ((∑ a, |actual h a - ideal h a|) / 2) =
      (p h * ∑ a, |actual h a - ideal h a|) / 2 := by ring
  simp_rw [eq, div_eq_mul_inv, ← Finset.sum_mul]
  linarith

/-- Merging terminal histories into the same public key can only reduce
    their total variation, including the distinguished failure result. -/
theorem pushforward [Fintype A] [Fintype B] [DecidableEq B]
    (key : A → B) (p q : A → ℚ) :
    tv (fun k => ∑ a, if key a = k then p a else 0)
        (fun k => ∑ a, if key a = k then q a else 0) ≤ tv p q := by
  have atKey (k : B) :
      |(∑ a, if key a = k then p a else 0) - ∑ a, if key a = k then q a else 0| ≤
        ∑ a, if key a = k then |p a - q a| else 0 := by
    rw [← Finset.sum_sub_distrib]
    have rewrite : ∀ a, (if key a = k then p a else 0) - (if key a = k then q a else 0) =
        if key a = k then p a - q a else 0 := fun a => by split <;> simp_all
    simp_rw [rewrite]
    simpa only [abs_ite, abs_zero] using
      (Finset.abs_sum_le_sum_abs (fun a : A => if key a = k then p a - q a else 0) Finset.univ)
  have keyed :
      (∑ k, ∑ a, if key a = k then |p a - q a| else 0) = ∑ a, |p a - q a| := by
    rw [Finset.sum_comm]
    simp
  have combined := (Finset.sum_le_sum (fun k _ => atKey k)).trans_eq keyed
  unfold tv
  linarith

/-- Total variation bounds every event, including the deliberately
    absent-key event in a replay comparison. -/
theorem event_gap [Fintype A] [DecidableEq A] (event : Finset A) (p q : A → ℚ)
    (sameMass : (∑ a, p a) = ∑ a, q a) :
    |(∑ a ∈ event, p a) - ∑ a ∈ event, q a| ≤ tv p q := by
  let d : A → ℚ := fun a => p a - q a
  let outside : Finset A := Finset.univ \ event
  have valid : event ⊆ (Finset.univ : Finset A) := Finset.subset_univ _
  have totalZero : (∑ a, d a) = 0 := by simp [d, Finset.sum_sub_distrib, sameMass]
  have cancellation : (∑ a ∈ outside, d a) + (∑ a ∈ event, d a) = 0 := by
    rw [show (∑ a ∈ outside, d a) + (∑ a ∈ event, d a) = ∑ a, d a from
      Finset.sum_sdiff valid]
    exact totalZero
  have flip : (∑ a ∈ outside, d a) = -(∑ a ∈ event, d a) := by linarith
  have insideBound := Finset.abs_sum_le_sum_abs d event
  have outsideBound := Finset.abs_sum_le_sum_abs d outside
  rw [flip, abs_neg] at outsideBound
  have split : (∑ a ∈ outside, |d a|) + (∑ a ∈ event, |d a|) = ∑ a, |d a| :=
    Finset.sum_sdiff valid
  rw [← Finset.sum_sub_distrib]
  change |∑ a ∈ event, d a| ≤ (∑ a, |d a|) / 2
  linarith

theorem uniform_absence [Fintype A] [DecidableEq A] (keys : Finset A)
    (p q : Option A → ℚ) (mass : ℚ) (positive : 0 ≤ mass)
    (sameMass : (∑ a, p a) = ∑ a, q a)
    (absent : ∀ k ∈ keys, p (some k) = 0)
    (fair : ∀ k : A, q (some k) = mass) :
    (keys.card : ℚ) * mass ≤ tv p q := by
  have injective : Function.Injective (@some A) := fun _ _ h => Option.some.inj h
  have pullback (weight : Option A → ℚ) :
      (∑ a ∈ keys.image some, weight a) = ∑ k ∈ keys, weight (some k) :=
    Finset.sum_image injective.injOn
  have hp : (∑ k ∈ keys, p (some k)) = 0 := Finset.sum_eq_zero absent
  have hq : (∑ k ∈ keys, q (some k)) = (keys.card : ℚ) * mass := by simp [fair]
  have gap := event_gap (keys.image some) p q sameMass
  have nonnegative : 0 ≤ (keys.card : ℚ) * mass := mul_nonneg (by positivity) positive
  rwa [pullback, pullback, hp, hq, zero_sub, abs_neg, abs_of_nonneg nonnegative] at gap

/-- No assumption on probabilities is needed to bound distinct public
    keys: a deterministic map cannot have more images than inputs. -/
theorem missing_keys [Fintype S] [Fintype A] [DecidableEq A] (outcome : S → Option A) :
    ((Finset.univ : Finset A).filter fun k =>
      some k ∉ (Finset.univ.image outcome)).card + Fintype.card S ≥ Fintype.card A := by
  classical
  let hit : Finset A := Finset.univ.filter fun k => some k ∈ Finset.univ.image outcome
  have injective : Function.Injective (@some A) := fun _ _ h => Option.some.inj h
  have hitBound : hit.card ≤ Fintype.card S := by
    calc
      hit.card = (hit.image some).card :=
        (Finset.card_image_of_injective hit injective).symm
      _ ≤ (Finset.univ.image outcome).card := by
        apply Finset.card_le_card
        intro x hx
        obtain ⟨k, hk, rfl⟩ := Finset.mem_image.mp hx
        exact (Finset.mem_filter.mp hk).2
      _ ≤ Fintype.card S := Finset.card_image_le
  have miss := (Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset A))
    (p := fun k => some k ∈ Finset.univ.image outcome))
  change hit.card + _ = Fintype.card A at miss
  omega

#print axioms child_partition
#print axioms extend_joint
#print axioms pushforward
#print axioms missing_keys

end SeededMass
