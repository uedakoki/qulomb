import CpuDenseRoundoff
import NativeCpuKraus

namespace DensityChannelBound

abbrev Pair := ℚ × ℚ

def near (δ : ℚ) (x y : Pair) : Prop := |x.1-y.1| ≤ δ ∧ |x.2-y.2| ≤ δ

def conj (z : Pair) : Pair := (z.1,-z.2)

def products (im : Bool) (a x : Pair) : Pair :=
  if im then (a.1*x.2,a.2*x.1) else (a.1*x.1,-(a.2*x.2))

def terms {I : Type} (is : List I) (im : Bool) (k v : I → Pair) : List Pair :=
  is.map fun i => products im (k i) (v i)

def exact {I : Type} (is : List I) (im : Bool) (k v : I → Pair) : ℚ :=
  ((terms is im k v).map fun pq => pq.1+pq.2).sum

def gain {I : Type} (is : List I) (k : I → Pair) : ℚ :=
  (is.map fun i => |(k i).1|+|(k i).2|).sum

theorem gain_nonnegative {I : Type} (is : List I) (k : I → Pair) : 0 ≤ gain is k := by
  induction is with
  | nil => simp [gain]
  | cons i is ih =>
      simpa [gain] using add_nonneg (add_nonneg (abs_nonneg (k i).1) (abs_nonneg (k i).2)) ih

private theorem product_diff (a b : ℚ) (x y : Pair) (δ : ℚ) (h : near δ x y) :
    |(a*x.1+b*x.2)-(a*y.1+b*y.2)| ≤ (|a|+|b|)*δ := by
  rw [show a*x.1+b*x.2-(a*y.1+b*y.2) = a*(x.1-y.1)+b*(x.2-y.2) by ring]
  refine (abs_add_le _ _).trans ?_
  simp only [abs_mul]
  simpa [add_mul] using add_le_add (mul_le_mul_of_nonneg_left h.1 (abs_nonneg a))
    (mul_le_mul_of_nonneg_left h.2 (abs_nonneg b))

theorem dot_gain {I : Type} (is : List I) (im : Bool) (k x y : I → Pair) (δ : ℚ)
    (h : ∀ i ∈ is, near δ (x i) (y i)) :
    |exact is im k x - exact is im k y| ≤ gain is k * δ := by
  induction is with
  | nil => simp [exact, terms, gain]
  | cons i is ih =>
    have ih := ih (fun j hj => h j (by simp [hj]))
    have here := h i (by simp)
    simp only [exact, terms, gain, List.map_cons, List.sum_cons] at ih ⊢
    rw [show ((products im (k i) (x i)).1 + (products im (k i) (x i)).2 +
           (List.map (fun pq : Pair => pq.1 + pq.2) (List.map (fun i => products im (k i) (x i)) is)).sum) -
          ((products im (k i) (y i)).1 + (products im (k i) (y i)).2 +
           (List.map (fun pq : Pair => pq.1 + pq.2) (List.map (fun i => products im (k i) (y i)) is)).sum) =
        ((products im (k i) (x i)).1+(products im (k i) (x i)).2 -
         ((products im (k i) (y i)).1+(products im (k i) (y i)).2)) +
        ((List.map (fun pq : Pair => pq.1 + pq.2) (List.map (fun i => products im (k i) (x i)) is)).sum -
         (List.map (fun pq : Pair => pq.1 + pq.2) (List.map (fun i => products im (k i) (y i)) is)).sum) by ring,
      add_mul]
    apply (abs_add_le _ _).trans (add_le_add ?_ ih)
    cases im
    · simpa [products, abs_neg, neg_mul, sub_eq_add_neg] using
        product_diff (k i).1 (-(k i).2) (x i) (y i) δ here
    · simpa [products, add_comm] using product_diff (k i).2 (k i).1 (x i) (y i) δ here

-- Swapping the two scalar products inside an imaginary term preserves
-- the decoded order of the rounded additions. In the right multiply the
-- scratch is the first operand, whereas the row-vector gain uses K† first.
theorem swap_term_products (r : ℚ → Option ℚ) (terms : List Pair) (start : ℚ) :
    UnitaryAdmission.gramFold r start (terms.map Prod.swap) =
      UnitaryAdmission.gramFold r start terms := by
  induction terms generalizing start with
  | nil => rfl
  | cons pair tail ih =>
    obtain ⟨a,b⟩ := pair
    cases ha : r a <;> cases hb : r b <;> simp [UnitaryAdmission.gramFold, ha, hb, add_comm, ih]

-- The headroom includes each intermediate prefix, not just the final dot.
-- The same staged fold applies at either target precision. The sign-symmetric
-- binary32/binary64 bridge for subtraction is CpuDenseRoundoff.signed_product.
theorem certified_dot {I : Type} (f : GateRoundoff.Format) (is : List I) (im : Bool)
    (k x : I → Pair) (K : ℚ) (positive : 0 ≤ K)
    (productsFit : ∀ pq ∈ terms is im k x, |pq.1| ≤ K ∧ |pq.2| ≤ K)
    (fits : is.length * (2*K) + (is.length*4 : ℕ) * f.quantum ≤ f.radius) :
    ∃ out, UnitaryAdmission.gramFold f.round 0 (terms is im k x) = some out ∧
      |out-exact is im k x| ≤ (is.length*4 : ℕ) * f.quantum := by
  have start : GateRoundoff.Value f 0 0 0 0 := GateRoundoff.exactValue f (by simp)
  have limit : 0 + (terms is im k x).length * (2*K) +
      (0 + (terms is im k x).length*4 : ℕ) * f.quantum ≤ f.radius := by
    simpa [terms] using fits
  obtain ⟨out, ok, value⟩ := UnitaryAdmission.dot_error f _ start productsFit positive limit
  exact ⟨out, ok, by simpa [exact, terms] using value.error⟩


def exactPair {I : Type} (is : List I) (k v : I → Pair) : Pair :=
  (exact is false k v, exact is true k v)

def runPair {I : Type} (f : GateRoundoff.Format) (is : List I) (k v : I → Pair) :
    Option Pair := do
  let re ← UnitaryAdmission.gramFold f.round 0 (terms is false k v)
  let im ← UnitaryAdmission.gramFold f.round 0 (terms is true k v)
  some (re,im)

def dotBudget {I : Type} (f : GateRoundoff.Format) (is : List I) : ℚ :=
  (is.length*4 : ℕ) * f.quantum

def headroom {I : Type} (f : GateRoundoff.Format) (is : List I) (K : ℚ) : Prop :=
  is.length * (2*K) + dotBudget f is ≤ f.radius

def productsBound {I : Type} (is : List I) (k x : I → Pair) (K : ℚ) : Prop :=
  ∀ im pq, pq ∈ terms is im k x → |pq.1| ≤ K ∧ |pq.2| ≤ K

private theorem near_triangle (x y z : Pair) (a b : ℚ) (first : near a x y)
    (second : near b y z) : near (a+b) x z := by
  rcases x with ⟨xr,xi⟩; rcases y with ⟨yr,yi⟩; rcases z with ⟨zr,zi⟩
  constructor
  · rw [show xr-zr = (xr-yr)+(yr-zr) by ring]
    exact (abs_add_le _ _).trans (add_le_add first.1 second.1)
  · rw [show xi-zi = (xi-yi)+(yi-zi) by ring]
    exact (abs_add_le _ _).trans (add_le_add first.2 second.2)

theorem certified_pair {I : Type} (f : GateRoundoff.Format) (is : List I) (k x y : I → Pair)
    (K δ : ℚ) (pos : 0 ≤ K) (h : productsBound is k x K) (room : headroom f is K)
    (cell : ∀ i ∈ is, near δ (x i) (y i)) :
    ∃ out, runPair f is k x = some out ∧
      near (dotBudget f is + gain is k * δ) out (exactPair is k y) := by
  obtain ⟨re, hr, br⟩ := certified_dot f is false k x K pos (h false) room
  obtain ⟨im, hi, bi⟩ := certified_dot f is true k x K pos (h true) room
  refine ⟨(re,im), by simp [runPair, hr, hi], ?_⟩
  exact near_triangle _ (exactPair is k x) _ _ _ ⟨br,bi⟩
    ⟨dot_gain is false k x y δ cell, dot_gain is true k x y δ cell⟩

theorem exact_magnitude {I : Type} (is : List I) (im : Bool) (k x : I → Pair)
    (K : ℚ) (h : productsBound is k x K) :
    |exact is im k x| ≤ is.length*(2*K) := by
  induction is with
  | nil => simp [exact, terms]
  | cons i is ih =>
    have bound := h im (products im (k i) (x i)) (by simp [terms])
    have rest := ih (fun lane pq hp => h lane pq (by simp only [terms, List.map_cons, List.mem_cons]; exact Or.inr hp))
    change |(products im (k i) (x i)).1 + (products im (k i) (x i)).2 + exact is im k x|
      ≤ ((is.length+1 : ℕ) : ℚ) * (2*K)
    have first := (abs_add_le (products im (k i) (x i)).1 (products im (k i) (x i)).2).trans
      (add_le_add bound.1 bound.2)
    have all := (abs_add_le _ _).trans (add_le_add first rest)
    push_cast
    linarith

def dotMagnitude {I : Type} (f : GateRoundoff.Format) (is : List I) (K : ℚ) : ℚ :=
  is.length*(2*K) + dotBudget f is

theorem computed_magnitude {I : Type} (f : GateRoundoff.Format) (is : List I)
    (k x : I → Pair) (K : ℚ) (pos : 0 ≤ K) (productsFit : productsBound is k x K)
    (room : headroom f is K) (out : Pair) (run : runPair f is k x = some out) :
    |out.1| ≤ dotMagnitude f is K ∧ |out.2| ≤ dotMagnitude f is K := by
  obtain ⟨model, hmodel, bound⟩ := certified_pair f is k x x K 0 pos productsFit room
    (fun i _ => by simp [near])
  have same : model = out := Option.some.inj (hmodel.symm.trans run)
  subst model
  have finish (computed exactValue : ℚ) (gap : |computed-exactValue| ≤ dotBudget f is)
      (b : |exactValue| ≤ is.length*(2*K)) : |computed| ≤ dotMagnitude f is K := by
    rw [show computed = (computed-exactValue)+exactValue by ring]
    simpa [dotMagnitude, add_comm] using (abs_add_le _ _).trans (add_le_add gap b)
  exact ⟨finish _ _ (by simpa [exactPair] using bound.1) (exact_magnitude is false k x K productsFit),
    finish _ _ (by simpa [exactPair] using bound.2) (exact_magnitude is true k x K productsFit)⟩

theorem right_products {I : Type} (is : List I) (k work : I → Pair) (A B : ℚ)
    (coeff : ∀ i ∈ is, |(k i).1| ≤ A ∧ |(k i).2| ≤ A)
    (scratch : ∀ i ∈ is, |(work i).1| ≤ B ∧ |(work i).2| ≤ B)
    (apos : 0 ≤ A) :
    productsBound is k work (A*B) := by
  intro im pq hp
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hp
  have ck := coeff i hi
  have cw := scratch i hi
  cases im
  · simpa [products, abs_neg, abs_mul] using
      And.intro (mul_le_mul ck.1 cw.1 (abs_nonneg _) apos)
        (mul_le_mul ck.2 cw.2 (abs_nonneg _) apos)
  · simpa [products, abs_mul] using
      And.intro (mul_le_mul ck.1 cw.2 (abs_nonneg _) apos)
        (mul_le_mul ck.2 cw.1 (abs_nonneg _) apos)

-- A fixed non-target block/cell. The supplied scratch is linked to the run
-- of the left dot, not to a premise about how accurate that scratch is.
theorem certified_two_sided {I : Type} (f : GateRoundoff.Format) (is : List I)
    (left right : I → Pair) (matrix stored : I → I → Pair) (scratch : I → Pair)
    (K A δ : ℚ) (Kpos : 0 ≤ K) (Apos : 0 ≤ A)
    (leftFits : ∀ c ∈ is, productsBound is left (fun i => stored i c) K)
    (rightFits : ∀ i ∈ is, |(right i).1| ≤ A ∧ |(right i).2| ≤ A)
    (readLeft : ∀ c ∈ is, runPair f is left (fun i => stored i c) = some (scratch c))
    (cell : ∀ c ∈ is, ∀ i ∈ is, near δ (stored i c) (matrix i c))
    (leftRoom : headroom f is K)
    (rightRoom : headroom f is (A*(is.length*(2*K) + dotBudget f is))) :
    ∃ out, runPair f is right scratch = some out ∧
      near (dotBudget f is + gain is right * (dotBudget f is + gain is left * δ))
        out (exactPair is right (fun c => exactPair is left (fun i => matrix i c))) ∧
      |out.1| ≤ dotMagnitude f is (A * dotMagnitude f is K) ∧
      |out.2| ≤ dotMagnitude f is (A * dotMagnitude f is K) := by
  let B : ℚ := is.length*(2*K) + dotBudget f is
  have Bpos : 0 ≤ B := add_nonneg (by positivity)
    (mul_nonneg (by positivity) f.error_nonnegative)
  have magnitude (c : I) (hc : c ∈ is) : |(scratch c).1| ≤ B ∧ |(scratch c).2| ≤ B :=
    computed_magnitude f is left (fun i => stored i c) K Kpos (leftFits c hc) leftRoom _
      (readLeft c hc)
  have accuracy (c : I) (hc : c ∈ is) :
      near (dotBudget f is + gain is left * δ) (scratch c)
        (exactPair is left (fun i => matrix i c)) := by
    obtain ⟨z, ok, bound⟩ := certified_pair f is left (fun i => stored i c)
      (fun i => matrix i c) K δ Kpos (leftFits c hc) leftRoom (cell c hc)
    have hz := Option.some.inj (ok.symm.trans (readLeft c hc))
    simpa [hz] using bound
  have kp : 0 ≤ A*B := mul_nonneg Apos Bpos
  have hp := right_products is right scratch A B rightFits magnitude Apos
  obtain ⟨out, run, bound⟩ := certified_pair f is right scratch _ _ _ kp hp rightRoom accuracy
  exact ⟨out,run,bound,computed_magnitude f is right scratch _ kp hp rightRoom _ run⟩


private theorem sum_difference {A : Type} (xs : List A) (x y budget : A → ℚ)
    (each : ∀ i ∈ xs, |x i-y i| ≤ budget i) :
    |(xs.map x).sum-(xs.map y).sum| ≤ (xs.map budget).sum := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [show x i+(xs.map x).sum-(y i+(xs.map y).sum) =
      (x i-y i)+((xs.map x).sum-(xs.map y).sum) by ring]
    exact (abs_add_le _ _).trans (add_le_add (each i (by simp))
      (ih (fun j hj => each j (by simp [hj]))))

def branchExact {A : Type} (ops : List A) (value : A → Pair) : Pair :=
  ((ops.map fun k => (value k).1).sum, (ops.map fun k => (value k).2).sum)

def selected (im : Bool) (x : Pair) : ℚ := if im then x.2 else x.1

def packed {A : Type} (ops : List A) (im : Bool) (value : A → Pair) : List Pair :=
  ops.map fun k => (selected im (value k), selected im (value k))

-- Destination is zeroed before visiting a block. Each visit adds the
-- already-rounded branch to its current destination, not its left scratch.
def addBranches {A : Type} (f : GateRoundoff.Format) (ops : List A) (value : A → Pair) :
    Option Pair := do
  let re ← GateRoundoff.serialSum f.round 0 (packed ops false value)
  let im ← GateRoundoff.serialSum f.round 0 (packed ops true value)
  some (re,im)

theorem certified_branches {A : Type} (f : GateRoundoff.Format) (ops : List A)
    (stored ideal : A → Pair) (δ : A → ℚ) (M : ℚ) (Mpos : 0 ≤ M)
    (magnitude : ∀ i ∈ ops, |(stored i).1| ≤ M ∧ |(stored i).2| ≤ M)
    (cells : ∀ i ∈ ops, near (δ i) (stored i) (ideal i))
    (room : ops.length * M + ops.length * f.quantum ≤ f.radius) :
    ∃ out, addBranches f ops stored = some out ∧
      near (ops.length * f.quantum + (ops.map δ).sum) out (branchExact ops ideal) := by
  have lane (im : Bool) : ∃ out, GateRoundoff.serialSum f.round 0 (packed ops im stored) = some out ∧
      |out - (ops.map fun k => selected im (stored k)).sum| ≤ ops.length * f.quantum := by
    have initial : GateRoundoff.Value f 0 0 0 0 := GateRoundoff.exactValue f (by simp)
    have each : ∀ xy ∈ packed ops im stored, GateRoundoff.Value f xy.1 xy.2 M 0 := by
      intro xy hm
      obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hm
      apply GateRoundoff.exactValue
      cases im
      · exact (magnitude k hk).1
      · exact (magnitude k hk).2
    have fits : 0 + (packed ops im stored).length * M +
        (0 + (packed ops im stored).length*(0+1) : ℕ) * f.quantum ≤ f.radius := by
      simpa [packed] using room
    obtain ⟨out, ok, hv⟩ := GateRoundoff.serial_sum_bound f _ initial Mpos each fits
    exact ⟨out, ok, by simpa [packed, Function.comp_def] using hv.error⟩
  obtain ⟨re, hre, bre⟩ := lane false
  obtain ⟨im, him, bim⟩ := lane true
  refine ⟨(re,im), by simp [addBranches, hre, him], ?_⟩
  exact near_triangle _ (branchExact ops stored) _ _ _
    ⟨by simpa [selected, branchExact] using bre, by simpa [selected, branchExact] using bim⟩
    ⟨sum_difference ops _ _ δ (fun i hi => (cells i hi).1),
      sum_difference ops _ _ δ (fun i hi => (cells i hi).2)⟩

-- Collect the two-sided budgets of multiple represented operators. This is
-- the affine stage recurrence consumed by the forward/observable proof.
theorem branch_budgets {A : Type} (ops : List A) (u aL aR : A → ℚ) (δ : ℚ) :
    (ops.map fun k => u k + aR k * (u k + aL k * δ)).sum =
      (ops.map fun k => u k + aR k * u k).sum +
      (ops.map fun k => aR k * aL k).sum * δ := by
  induction ops with
  | nil => simp
  | cons k ks ih => simp only [List.map_cons, List.sum_cons, ih]; ring


-- Per branch row/column coefficients are extracted from the cast payload;
-- the right vector is conjugated before entering this theorem.
theorem certified_channel_cell {I G : Type} (f : GateRoundoff.Format)
    (is : List I) (ops : List G)
    (left right scratch : G → I → Pair) (matrix stored : I → I → Pair)
    (branches : G → Pair) (K A δ : ℚ)
    (Kpos : 0 ≤ K) (Apos : 0 ≤ A)
    (cells : ∀ c ∈ is, ∀ i ∈ is, near δ (stored i c) (matrix i c))
    (leftFit : ∀ k ∈ ops, ∀ c ∈ is, productsBound is (left k) (fun i => stored i c) K)
    (rightFit : ∀ k ∈ ops, ∀ i ∈ is, |(right k i).1| ≤ A ∧ |(right k i).2| ≤ A)
    (readLeft : ∀ k ∈ ops, ∀ c ∈ is,
      runPair f is (left k) (fun i => stored i c) = some (scratch k c))
    (readRight : ∀ k ∈ ops, runPair f is (right k) (scratch k) = some (branches k))
    (leftRoom : headroom f is K)
    (rightRoom : headroom f is (A*(is.length*(2*K) + dotBudget f is)))
    (commitRoom : ops.length * dotMagnitude f is (A * dotMagnitude f is K) +
      ops.length * f.quantum ≤ f.radius) :
    let ideal k := exactPair is (right k) (fun c => exactPair is (left k) (fun i => matrix i c))
    let u := dotBudget f is
    let localError := ops.length * f.quantum +
      (ops.map fun k => u + gain is (right k) * u).sum
    let amplify := (ops.map fun k => gain is (right k) * gain is (left k)).sum
    ∃ out, addBranches f ops branches = some out ∧
      near (localError + amplify * δ) out (branchExact ops ideal) := by
  let ideal k := exactPair is (right k) (fun c => exactPair is (left k) (fun i => matrix i c))
  let u := dotBudget f is
  let cost k := u + gain is (right k) * (u + gain is (left k) * δ)
  let M := dotMagnitude f is (A * dotMagnitude f is K)
  have N₀ : 0 ≤ dotBudget f is := mul_nonneg (by positivity) f.error_nonnegative
  have L₀ : 0 ≤ dotMagnitude f is K := add_nonneg (by positivity) N₀
  have Mpos : 0 ≤ M := add_nonneg (by positivity) N₀
  have each (k : G) (member : k ∈ ops) : near (cost k) (branches k) (ideal k) ∧
      |(branches k).1| ≤ M ∧ |(branches k).2| ≤ M := by
    obtain ⟨out, ok, accuracy, magnitude⟩ := certified_two_sided f is (left k) (right k) matrix stored
      (scratch k) K A δ Kpos Apos (leftFit k member) (rightFit k member)
      (readLeft k member) cells leftRoom rightRoom
    have eq := Option.some.inj (ok.symm.trans (readRight k member))
    simpa [eq, cost, ideal, u, M] using And.intro accuracy magnitude
  obtain ⟨out, ok, h⟩ := certified_branches f ops branches ideal cost M Mpos
    (fun k mem => (each k mem).2) (fun k mem => (each k mem).1) commitRoom
  have split := branch_budgets ops (fun _ => u) (gain is ∘ left) (gain is ∘ right) δ
  refine ⟨out, ok, ?_⟩
  unfold cost at h
  simp only [Function.comp_apply] at split
  rw [split, ← add_assoc] at h
  exact h

theorem actual_commit (old term : ℚ) :
    NativeCpuKraus.commitReal false old term = term ∧
    NativeCpuKraus.commitImag false old term = term ∧
    NativeCpuKraus.commitReal true old term = old+term ∧
    NativeCpuKraus.commitImag true old term = old+term :=
  ⟨rfl,rfl,rfl,rfl⟩

-- The general channel bound therefore uses a concrete grid-backed Format
-- for either CPU precision, not an unconstrained floating-point error oracle.
theorem ieee_prefix_dot {I : Type} (p : CpuDenseRoundoff.Precision) (binade : Int)
    (low : (CpuDenseRoundoff.exponentRange p).1 ≤ binade)
    (high : binade ≤ (CpuDenseRoundoff.exponentRange p).2)
    (r : ℚ → Option ℚ) (nearest : CpuDenseRoundoff.Nearest p r (CpuDenseRoundoff.radius p binade))
    (is : List I) (im : Bool) (k v : I → Pair) (K : ℚ) (pos : 0 ≤ K)
    (productsFit : productsBound is k v K)
    (fits : is.length * (2*K) + (is.length*4 : ℕ) * (CpuDenseRoundoff.quantum p binade/2) ≤
      CpuDenseRoundoff.radius p binade) :
    ∃ out, UnitaryAdmission.gramFold r 0 (terms is im k v) = some out ∧
      |out-exact is im k v| ≤ (is.length*4 : ℕ) * (CpuDenseRoundoff.quantum p binade/2) := by
  exact certified_dot (CpuDenseRoundoff.checkedFormat p binade low high r nearest)
    is im k v K pos (productsFit im) fits

#print axioms swap_term_products
#print axioms ieee_prefix_dot
#print axioms actual_commit
#print axioms certified_channel_cell
#print axioms certified_dot
#print axioms dot_gain
#print axioms certified_two_sided
#print axioms certified_branches
#print axioms branch_budgets

end DensityChannelBound
