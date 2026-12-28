import NativeUnitaryGram
import GpuDensityLayout
import GramTraceLink
import GateRoundoff
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace UnitaryAdmission

/-- Both production payload precisions evaluate the ordered real/imaginary
    contribution to conj(column i)·column j, before arithmetic rounding. -/
theorem source_gram_components (lr li rr ri : ℚ) :
    (unitaryGramRe32 lr li rr ri, unitaryGramIm32 lr li rr ri,
      unitaryGramRe64 lr li rr ri, unitaryGramIm64 lr li rr ri) =
    (lr*rr + li*ri, lr*ri - li*rr, lr*rr + li*ri, lr*ri - li*rr) := rfl

/-- The shared 4×4 kernel gathers before overwriting. Its actual
    four indices use declared target order, just as the generic operation. -/
theorem source_two_target_slots (base a b c : Nat) (ha : base.testBit a = false)
    (hb : base.testBit b = false) (different : a ≠ b) (inside : c < 4) :
    (unitaryTwoSlots32 base a b).getD c 0 = NativeDensityCell.replaceBits base c [a,b] ∧
    (unitaryTwoSlots64 base a b).getD c 0 = NativeDensityCell.replaceBits base c [a,b] := by
  let result := base ||| (if c.testBit 0 then 1 <<< a else 0) |||
    (if c.testBit 1 then 1 <<< b else 0)
  have table32 : (unitaryTwoSlots32 base a b).getD c 0 = result := by
    have choice : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
    rcases choice with h | h | h | h <;> subst c <;>
      simp [unitaryTwoSlots32, result, show (0 : Nat).testBit 1 = false by decide,
        show (1 : Nat).testBit 1 = false by decide, show (2 : Nat).testBit 1 = true by decide,
        show (3 : Nat).testBit 1 = true by decide]
  have same : unitaryTwoSlots64 base a b = unitaryTwoSlots32 base a b := rfl
  have ordered : [a,b].Nodup := by simp [different]
  have actual : result = NativeDensityCell.replaceBits base c [a,b] := by
    apply Nat.eq_of_testBit_eq
    intro i
    by_cases ia : i = a
    · subst i
      have selected := GpuDensityLayout.source_replace_selected base c [a,b] ordered
        (0 : Fin [a,b].length)
      change (NativeDensityCell.replaceBits base c [a,b]).testBit a = c.testBit 0 at selected
      rw [selected]
      cases h0 : c.testBit 0 <;> cases h1 : c.testBit 1 <;>
        simp only [result, h0, h1, Bool.false_eq_true, ite_false, ite_true] <;>
        simp [Nat.testBit_or, Nat.shiftLeft_eq, ha, Ne.symm different]
    · by_cases ib : i = b
      · subst i
        have selected := GpuDensityLayout.source_replace_selected base c [a,b] ordered
          (1 : Fin [a,b].length)
        change (NativeDensityCell.replaceBits base c [a,b]).testBit b = c.testBit 1 at selected
        rw [selected]
        cases h0 : c.testBit 0 <;> cases h1 : c.testBit 1 <;>
          simp only [result, h0, h1, Bool.false_eq_true, ite_false, ite_true] <;>
          simp [Nat.testBit_or, Nat.shiftLeft_eq, hb, different]
      · have untouched : i ∉ [a,b] := by simp [ia,ib]
        rw [GpuDensityLayout.source_replace_other base c i [a,b] untouched]
        cases h0 : c.testBit 0 <;> cases h1 : c.testBit 1 <;>
          simp only [result, h0, h1, Bool.false_eq_true, ite_false, ite_true] <;>
          simp [Nat.testBit_or, Nat.shiftLeft_eq, Ne.symm ia, Ne.symm ib]
  exact ⟨table32.trans actual, (congrArg (fun t => t.getD c 0) same).trans (table32.trans actual)⟩

/-- Each real/imaginary component uses two rounded products, a rounded
    term and a rounded update. Negative products are represented by negating
    an input, which is exact for finite signed binary arithmetic. -/
def gramFold (r : ℚ → Option ℚ) (start : ℚ) : List (ℚ × ℚ) → Option ℚ
  | [] => some start
  | (a,b)::tail => do
    let p ← r a
    let q ← r b
    let z ← r (p+q)
    let next ← r (start+z)
    gramFold r next tail

theorem dot_error (f : GateRoundoff.Format) (terms : List (ℚ × ℚ))
    {L exact actual M : ℚ} {N : ℕ}
    (initial : GateRoundoff.Value f exact actual M N)
    (products : ∀ pq ∈ terms, |pq.1| ≤ L ∧ |pq.2| ≤ L) (L₀ : 0 ≤ L)
    (fits : M + terms.length * (2*L) + (↑(N + terms.length * 4) : ℚ) * f.quantum
      ≤ f.radius) :
    ∃ y, gramFold f.round actual terms = some y ∧
      GateRoundoff.Value f (exact + (terms.map fun pq => pq.1 + pq.2).sum) y
        (M + terms.length * (2*L)) (N + terms.length * 4) := by
  induction terms generalizing exact actual M N with
  | nil => exact ⟨actual, rfl, by simpa using initial⟩
  | cons pair rest ih =>
    obtain ⟨a,b⟩ := pair
    have hM : 0 ≤ M := (abs_nonneg _).trans initial.magnitude
    have hq := f.error_nonnegative
    have len : (0 : ℚ) ≤ rest.length := by positivity
    have extra : 0 ≤ (rest.length : ℚ) * (2*L) := by positivity
    have n' : 0 ≤ (N : ℚ) := by positivity
    have d : 0 ≤ (↑rest.length : ℚ) * 4 * f.quantum := by positivity
    have ncost : 0 ≤ (N : ℚ) * f.quantum := by positivity
    simp only [List.length_cons, Nat.cast_add, Nat.cast_mul, Nat.cast_one] at fits
    norm_num at fits
    have aBound : |a * 1| ≤ L := by
      simpa using (products (a,b) (by simp)).1
    have bBound : |b * 1| ≤ L := by
      simpa using (products (a,b) (by simp)).2
    have room : 2*L + 2*f.quantum ≤ f.radius := by nlinarith
    obtain ⟨p,q,z,hp,hq',hz,zV⟩ := GateRoundoff.phase_bound f aBound bBound room
    simp only [mul_one] at hp hq' zV
    obtain ⟨next, hnext, nextV⟩ := GateRoundoff.roundedAdd initial zV (by push_cast; nlinarith)
    obtain ⟨answer, ok, value⟩ := ih nextV (fun p hp => products p (by simp [hp]))
      (by push_cast; nlinarith)
    refine ⟨answer, by simp [gramFold, hp, hq', hz, hnext, ok], ?_⟩
    convert value using 1 <;> simp [List.sum_cons] <;> ring

/-- Turn the actual comparison (computed at payload precision) into a
    bound on a true entry. A finite computed value is required; comparison
    of NaN is not modeled as comparison of a rational. -/
theorem entry_bound {trueEntry observed target tested limit dot sub : ℚ}
    (eligible : |tested| ≤ limit)
    (evaluation : |trueEntry - observed| ≤ dot)
    (comparison : |(observed - target) - tested| ≤ sub) :
    |trueEntry - target| ≤ limit + dot + sub := by
  rw [show trueEntry - target =
    (trueEntry - observed) + ((observed - target) - tested) + tested by ring]
  exact (abs_add_le _ _).trans ((add_le_add ((abs_add_le _ _).trans
    (add_le_add evaluation comparison)) eligible).trans_eq (by ring))

/-- Apply the norm-defect identity of the single operator (not a channel
    mixture). Reuse the independent entrywise quadratic-form bound. The
    result is local per spectator slice, so summing slices preserves the
    same d-dependent factor without charging the full state dimension. -/
theorem stored_norm {I S R : Type} [DecidableEq I] [Lean.Grind.CommSemiring R]
    (basis : Finset I) (spectators : Finset S) (star : R → R)
    (u : Kraus.Mat I R) (v : S → I → R) (re im : R → ℚ)
    (zero : re 0 = 0) (radd : ∀ a b, re (a+b) = re a + re b)
    (mr : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mi : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (sr : ∀ a, re (star a) = re a) (si : ∀ a, im (star a) = -im a)
    (sz : star 0 = 0) (sa : ∀ a b, star (a+b) = star a + star b)
    (sm : ∀ a b, star (a*b) = star a * star b)
    (ε : ℚ) (ε₀ : 0 ≤ ε)
    (entries : ∀ i ∈ basis, ∀ j ∈ basis,
      |re (NoiseGramTraceLink.gram basis.toList star [u] i j) -
        (if i=j then 1 else 0)| ≤ ε ∧
      |im (NoiseGramTraceLink.gram basis.toList star [u] i j)| ≤ ε) :
    |∑ s ∈ spectators, ((∑ i ∈ basis,
      ((re (Kraus.act basis.toList u (v s) i)) ^ 2 +
       (im (Kraus.act basis.toList u (v s) i)) ^ 2)) -
      (∑ i ∈ basis, (re (v s i) ^ 2 + im (v s i) ^ 2)))| ≤
      2*ε*basis.card * ∑ s ∈ spectators, ∑ i ∈ basis, (re (v s i) ^ 2 + im (v s i) ^ 2) := by
  have sumLink (a : I → ℚ) : Kraus.total basis.toList a = ∑ i ∈ basis, a i := by
    have fromList (xs : List I) : Kraus.total xs a = (xs.map a).sum := by
      induction xs with
      | nil => rfl
      | cons i rest ih => change a i + Kraus.total rest a = a i + (rest.map a).sum; rw [ih]
    rw [fromList, Finset.sum_map_toList]
  have mass (w : I → R) :
      re (Kraus.trace basis.toList (Kraus.outer star w)) =
        ∑ i ∈ basis, (re (w i) ^ 2 + im (w i) ^ 2) := by
    have read (xs : List I) :
        re (Kraus.total xs (fun i => w i * star (w i))) =
          Kraus.total xs (fun i => re (w i) ^ 2 + im (w i) ^ 2) := by
      induction xs with
      | nil => exact zero
      | cons i rest ih =>
        change re (w i * star (w i) + Kraus.total rest (fun j => w j * star (w j))) =
          re (w i)^2 + im (w i)^2 + Kraus.total rest (fun j => re (w j)^2 + im (w j)^2)
        rw [radd, ih, mr, sr, si]
        ring
    exact (read _).trans (sumLink _)
  calc
    _ ≤ ∑ s ∈ spectators, |(∑ i ∈ basis,
      (re (Kraus.act basis.toList u (v s) i)^2 +
       im (Kraus.act basis.toList u (v s) i)^2)) -
      (∑ i ∈ basis, (re (v s i)^2 + im (v s i)^2))| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ _ := by
      rw [Finset.mul_sum]
      apply Finset.sum_le_sum
      intro s _
      have identity := NoiseGramTraceLink.trace_defect_reads_gram basis.toList
        (Finset.nodup_toList _) star [u] (v s) re im zero radd mr mi sr si
      have singleton : Kraus.channel basis.toList star [u] (Kraus.outer star (v s)) =
          Kraus.outer star (Kraus.act basis.toList u (v s)) := by
        funext i j
        simpa [Kraus.channel, Kraus.total, Lean.Grind.AddCommMonoid.add_zero] using
          Kraus.branch_outer basis.toList star sz sa sm u (v s) i j
      rw [singleton, mass, mass, sumLink] at identity
      simp only [sumLink] at identity
      rw [identity]
      exact NoiseGramError.complex_entry_trace_budget basis _ _ (fun i => re (v s i))
        (fun i => im (v s i)) ε ε₀ entries

#check source_gram_components
#check source_two_target_slots
#check dot_error
#check entry_bound
#check stored_norm
#print axioms stored_norm

-- Positive diagonal terms are accumulated in the same row order as admission.
-- Successful finite primitive observations obey nonnegativity and monotonicity.
private theorem squared_entry_le (r : ℚ → Option ℚ)
    (nonneg : ∀ a b, 0 ≤ a → r a = some b → 0 ≤ b)
    (add : ∀ a b q, 0 ≤ a → 0 ≤ b → r (a+b) = some q → a ≤ q ∧ b ≤ q)
    (column : List (ℚ × ℚ)) (acc observed : ℚ) (acc₀ : 0 ≤ acc)
    (result : gramFold r acc (column.map fun xy => (xy.1*xy.1, xy.2*xy.2)) = some observed) :
    acc ≤ observed ∧ ∀ xy ∈ column, ∃ x y,
      r (xy.1*xy.1) = some x ∧ r (xy.2*xy.2) = some y ∧
      x ≤ observed ∧ y ≤ observed := by
  induction column generalizing acc with
  | nil =>
    have eq : acc = observed := Option.some.inj result
    subst observed
    simp
  | cons xy tail ih =>
    simp only [List.map_cons, gramFold] at result
    cases hr : r (xy.1*xy.1) with
    | none => simp [hr, Bind.bind, Option.bind] at result
    | some x =>
      cases hi : r (xy.2*xy.2) with
      | none => simp [hr, hi, Bind.bind, Option.bind] at result
      | some y =>
        cases ht : r (x+y) with
        | none => simp [hr, hi, ht, Bind.bind, Option.bind] at result
        | some term =>
          cases hn : r (acc+term) with
          | none => simp [hr, hi, ht, hn, Bind.bind, Option.bind] at result
          | some next =>
            have a := add x y term
              (nonneg _ _ (mul_self_nonneg _) hr) (nonneg _ _ (mul_self_nonneg _) hi) ht
            have g := add acc term next acc₀ ((nonneg _ _ (mul_self_nonneg _) hr).trans a.1) hn
            have more := ih next (acc₀.trans g.1)
              (by simpa [hr, hi, ht, hn, Bind.bind, Option.bind] using result)
            refine ⟨g.1.trans more.1, ?_⟩
            intro item h
            rcases List.mem_cons.mp h with rfl | fromTail
            · exact ⟨x, y, hr, hi, a.1.trans (g.2.trans more.1), a.2.trans (g.2.trans more.1)⟩
            · exact more.2 item fromTail

-- The exact binary values 2 and 4 are conservative headroom bounds, not
-- tolerances. A finite square of magnitude >=2 cannot round below 4.
theorem accepted_diagonal_headroom (r : ℚ → Option ℚ)
    (nonneg : ∀ a b, 0 ≤ a → r a = some b → 0 ≤ b)
    (add : ∀ a b q, 0 ≤ a → 0 ≤ b → r (a+b) = some q → a ≤ q ∧ b ≤ q)
    (square : ∀ a q, 2 ≤ |a| → r (a*a) = some q → 4 ≤ q)
    (column : List (ℚ × ℚ)) (observed residual imaginary realLimit imagLimit subError : ℚ)
    (reached : gramFold r 0 (column.map fun xy => (xy.1*xy.1, xy.2*xy.2)) = some observed)
    (admitted : ¬ unitaryGramReject |residual| realLimit |imaginary| imagLimit)
    (subtract : |(observed-1)-residual| ≤ subError)
    (room : 1 + realLimit + subError < 4) :
    ∀ xy ∈ column, |xy.1| < 2 ∧ |xy.2| < 2 := by
  have accepted : |residual| ≤ realLimit :=
    le_of_not_gt (fun bad => admitted (Or.inl bad))
  have obs : observed < 4 := by
    have orig := (le_abs_self ((observed-1)-residual)).trans subtract
    have res := (le_abs_self residual).trans accepted
    linarith
  intro xy h
  obtain ⟨x,y,hx,hy,bx,byy⟩ := (squared_entry_le r nonneg add column 0 observed
    (by norm_num) reached).2 xy h
  exact ⟨lt_of_not_ge (fun big => (not_le_of_gt (lt_of_le_of_lt bx obs)) (square _ _ big hx)),
    lt_of_not_ge (fun big => (not_le_of_gt (lt_of_le_of_lt byy obs)) (square _ _ big hy))⟩

inductive CoefficientFailure (E : Type) where
  | original (e : E)
  | unsupportedPrecision

def selectedGeneric {E : Type} (checked : Except E Unit) (backend : UnitaryBackend) (f64 : Bool)
    (cast : ℚ → ℚ) (xy : ℚ × ℚ) : Except (CoefficientFailure E) (ℚ × ℚ) :=
  match checked with
  | .error e => .error (.original e)
  | .ok () =>
    match unitaryGenericRepresentation backend f64 with
    | some .narrow => .ok (cast xy.1, cast xy.2)
    | some _ => .ok xy
    | none => .error .unsupportedPrecision

private theorem signed_term_bound (original actual input : ℚ × ℚ) (δ : ℚ)
    (re : |actual.1-original.1| ≤ δ) (im : |actual.2-original.2| ≤ δ) :
    |(actual.1*input.1-actual.2*input.2)-(original.1*input.1-original.2*input.2)|
      ≤ δ*(|input.1|+|input.2|) ∧
    |(actual.1*input.2+actual.2*input.1)-(original.1*input.2+original.2*input.1)|
      ≤ δ*(|input.1|+|input.2|) := by
  have term (a b x : ℚ) (h : |a-b| ≤ δ) : |(a-b)*x| ≤ δ*|x| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right h (abs_nonneg _)
  constructor
  · rw [show (actual.1*input.1-actual.2*input.2)-(original.1*input.1-original.2*input.2) =
      (actual.1-original.1)*input.1-(actual.2-original.2)*input.2 by ring, mul_add]
    exact (abs_sub _ _).trans (add_le_add (term _ _ _ re) (term _ _ _ im))
  · rw [show (actual.1*input.2+actual.2*input.1)-(original.1*input.2+original.2*input.1) =
      (actual.1-original.1)*input.2+(actual.2-original.2)*input.1 by ring, add_comm |input.1|, mul_add]
    exact (abs_add_le _ _).trans (add_le_add (term _ _ _ re) (term _ _ _ im))

theorem admitted_generic_term (r : ℚ → Option ℚ)
    (nonneg : ∀ a b, 0 ≤ a → r a = some b → 0 ≤ b)
    (add : ∀ a b q, 0 ≤ a → 0 ≤ b → r (a+b) = some q → a ≤ q ∧ b ≤ q)
    (square : ∀ a q, 2 ≤ |a| → r (a*a) = some q → 4 ≤ q)
    (column : List (ℚ × ℚ)) (observed residual imaginary realLimit imagLimit subError : ℚ)
    (reached : gramFold r 0 (column.map fun xy => (xy.1*xy.1, xy.2*xy.2)) = some observed)
    (admitted : ¬ unitaryGramReject |residual| realLimit |imaginary| imagLimit)
    (subtract : |(observed-1)-residual| ≤ subError)
    (room : 1 + realLimit + subError < 4)
    (cast : ℚ → ℚ) (δ : ℚ) (δ₀ : 0 ≤ δ) (narrow : ∀ x, |x| < 2 → |cast x-x| ≤ δ)
    (backend : UnitaryBackend) (f64 : Bool) (xy input actual : ℚ × ℚ)
    (mem : xy ∈ column)
    (selected : selectedGeneric (.ok () : Except Unit Unit) backend f64 cast xy = .ok actual) :
    (|(actual.1*input.1-actual.2*input.2)-(xy.1*input.1-xy.2*input.2)|
      ≤ δ*(|input.1|+|input.2|)) ∧
    (|(actual.1*input.2+actual.2*input.1)-(xy.1*input.2+xy.2*input.1)|
      ≤ δ*(|input.1|+|input.2|)) := by
  have xyFits := accepted_diagonal_headroom r nonneg add square column observed residual
    imaginary realLimit imagLimit subError reached admitted subtract room xy mem
  have bounds : |actual.1-xy.1| ≤ δ ∧ |actual.2-xy.2| ≤ δ := by
    unfold selectedGeneric at selected
    cases h : unitaryGenericRepresentation backend f64 with
    | none => simp [h] at selected
    | some mode =>
      cases mode with
      | same => simp [h] at selected; subst actual; simpa using δ₀
      | widen => simp [h] at selected; subst actual; simpa using δ₀
      | narrow =>
        simp [h] at selected
        subst actual
        exact ⟨narrow _ xyFits.1, narrow _ xyFits.2⟩
  exact signed_term_bound xy actual input δ bounds.1 bounds.2


-- Only the finite observations needed from the successful deployed checks.
-- Success of the real floating validator must supply this trace; a hash alone
-- does not establish its numerical premises or the rounding of the dot product.
structure DiagonalTrace (r : ℚ → Option ℚ) (column : List (ℚ × ℚ)) where
  observed : ℚ
  residual : ℚ
  imaginary : ℚ
  realLimit : ℚ
  imaginaryLimit : ℚ
  residualError : ℚ
  reached : gramFold r 0 (column.map fun xy => (xy.1*xy.1, xy.2*xy.2)) = some observed
  accepted : ¬ unitaryGramReject |residual| realLimit |imaginary| imaginaryLimit
  subtract : |(observed-1)-residual| ≤ residualError
  room : 1 + realLimit + residualError < 4

private theorem sum_cast_error {C : Type} (columns : Finset C) (a b budget : C → ℚ)
    (h : ∀ j ∈ columns, |a j-b j| ≤ budget j) :
    |(∑ j ∈ columns, a j) - ∑ j ∈ columns, b j| ≤ ∑ j ∈ columns, budget j := by
  rw [← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum h)

-- Exact signed row perturbation caused by representation selection only;
-- the CPU/GPU multiplication and summation error is a separate budget.
theorem admitted_generic_row {I : Type} (r : ℚ → Option ℚ)
    (nonneg : ∀ a b, 0 ≤ a → r a = some b → 0 ≤ b)
    (add : ∀ a b q, 0 ≤ a → 0 ≤ b → r (a+b) = some q → a ≤ q ∧ b ≤ q)
    (square : ∀ a q, 2 ≤ |a| → r (a*a) = some q → 4 ≤ q)
    (rows : List I) (columns : Finset I) (row : I) (rowMem : row ∈ rows)
    (source : I → I → ℚ × ℚ) (input actualRow : I → ℚ × ℚ)
    (cells : ∀ j ∈ columns, DiagonalTrace r (rows.map fun i => source i j))
    (cast : ℚ → ℚ) (δ : ℚ) (δ₀ : 0 ≤ δ) (narrow : ∀ x, |x| < 2 → |cast x-x| ≤ δ)
    (backend : UnitaryBackend) (f64 : Bool)
    (selected : ∀ j ∈ columns,
      selectedGeneric (.ok () : Except Unit Unit) backend f64 cast (source row j) = .ok (actualRow j)) :
    |columns.sum (fun j => (actualRow j).1*(input j).1 - (actualRow j).2*(input j).2) -
      columns.sum (fun j => (source row j).1*(input j).1 - (source row j).2*(input j).2)|
      ≤ δ * columns.sum (fun j => |(input j).1| + |(input j).2|) ∧
    |columns.sum (fun j => (actualRow j).1*(input j).2 + (actualRow j).2*(input j).1) -
      columns.sum (fun j => (source row j).1*(input j).2 + (source row j).2*(input j).1)|
      ≤ δ * columns.sum (fun j => |(input j).1| + |(input j).2|) := by
  have term (j : I) (member : j ∈ columns) :=
    let d := cells j member
    admitted_generic_term r nonneg add square _ d.observed d.residual d.imaginary d.realLimit
      d.imaginaryLimit d.residualError d.reached d.accepted d.subtract d.room cast δ δ₀ narrow
      backend f64 (source row j) (input j) (actualRow j) (List.mem_map_of_mem rowMem)
      (selected j member)
  rw [Finset.mul_sum]
  exact ⟨sum_cast_error columns _ _ _ (fun j h => (term j h).1),
    sum_cast_error columns _ _ _ (fun j h => (term j h).2)⟩


-- The compared finite magnitudes are from the same Gram cell. The target
-- subtraction and the dot rounding keep separate absolute budgets.
structure FiniteGramEntry (realDefect imaginary ε : ℚ) where
  computedDefect : ℚ
  testedDefect : ℚ
  testedImaginary : ℚ
  realLimit : ℚ
  imagLimit : ℚ
  realDotError : ℚ
  imagDotError : ℚ
  residualError : ℚ
  checked : ¬ unitaryGramReject |testedDefect| realLimit |testedImaginary| imagLimit
  dotReal : |realDefect-computedDefect| ≤ realDotError
  dotImag : |imaginary-testedImaginary| ≤ imagDotError
  subtract : |computedDefect-testedDefect| ≤ residualError
  realBudget : realLimit + realDotError + residualError ≤ ε
  imagBudget : imagLimit + imagDotError ≤ ε

private theorem finite_entry_bound {real imaginary ε : ℚ} (g : FiniteGramEntry real imaginary ε) :
    |real| ≤ ε ∧ |imaginary| ≤ ε := by
  have re : |g.testedDefect| ≤ g.realLimit :=
    le_of_not_gt (fun h => g.checked (Or.inl h))
  have im : |g.testedImaginary| ≤ g.imagLimit :=
    le_of_not_gt (fun h => g.checked (Or.inr h))
  have reBound : |real| ≤ g.realLimit + g.realDotError + g.residualError := by
    simpa using (entry_bound (target := 0) re g.dotReal (by simpa using g.subtract))
  have imBound : |imaginary| ≤ g.imagLimit + g.imagDotError := calc
    |imaginary| = |g.testedImaginary + (imaginary-g.testedImaginary)| := by congr 1; ring
    _ ≤ |g.testedImaginary| + |imaginary-g.testedImaginary| := abs_add_le _ _
    _ ≤ _ := add_le_add im g.dotImag
  exact ⟨reBound.trans g.realBudget, imBound.trans g.imagBudget⟩

theorem admitted_stored_norm {I S R : Type} [DecidableEq I] [Lean.Grind.CommSemiring R]
    (basis : Finset I) (spectators : Finset S) (star : R → R)
    (u : Kraus.Mat I R) (v : S → I → R) (re im : R → ℚ)
    (zero : re 0 = 0) (radd : ∀ a b, re (a+b) = re a + re b)
    (mr : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mi : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (sr : ∀ a, re (star a) = re a) (si : ∀ a, im (star a) = -im a)
    (sz : star 0 = 0) (sa : ∀ a b, star (a+b) = star a + star b)
    (sm : ∀ a b, star (a*b) = star a * star b)
    (ε : ℚ) (ε₀ : 0 ≤ ε)
    (cells : ∀ i ∈ basis, ∀ j ∈ basis,
      FiniteGramEntry
        (re (NoiseGramTraceLink.gram basis.toList star [u] i j) - (if i=j then 1 else 0))
        (im (NoiseGramTraceLink.gram basis.toList star [u] i j)) ε) :
    |∑ s ∈ spectators, ((∑ i ∈ basis,
      ((re (Kraus.act basis.toList u (v s) i)) ^ 2 + (im (Kraus.act basis.toList u (v s) i)) ^ 2)) -
      (∑ i ∈ basis, (re (v s i) ^ 2 + im (v s i) ^ 2)))| ≤
      2*ε*basis.card * ∑ s ∈ spectators, ∑ i ∈ basis, (re (v s i) ^ 2 + im (v s i) ^ 2) :=
  stored_norm basis spectators star u v re im zero radd mr mi sr si sz sa sm ε ε₀
    (fun i hi j hj => finite_entry_bound (cells i hi j hj))


end UnitaryAdmission
