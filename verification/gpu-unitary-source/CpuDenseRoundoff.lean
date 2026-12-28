import UnitaryAdmission
import UnitaryProof
import NativeCpuDense
import CpuRaw

namespace CpuDenseRoundoff

inductive Precision where | f32 | f64

def fractionBits : Precision → Nat
  | .f32 => 23
  | .f64 => 52

def exponentRange : Precision → Int × Int
  | .f32 => (-126, 127)
  | .f64 => (-1022, 1023)

def quantum (p : Precision) (binade : Int) : ℚ :=
  (2 : ℚ) ^ (binade - (fractionBits p : Int))

def radius (p : Precision) (binade : Int) : ℚ :=
  (2 ^ fractionBits p : Nat) * quantum p binade

theorem radius_power (p : Precision) (binade : Int) :
    radius p binade = (2 : ℚ) ^ binade := by
  unfold radius quantum
  push_cast
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2 : ℚ) ≠ 0)]
  congr 1
  omega

-- Finite normal/subnormal dyadics. Signed zeros represent one value here.
def finite (p : Precision) (x : ℚ) : Prop :=
  ∃ (binade : Int) (m : Nat), (exponentRange p).1 ≤ binade ∧
    binade ≤ (exponentRange p).2 ∧ m < 2 ^ (fractionBits p + 1) ∧
    |x| = m * quantum p binade

-- One rounding of finite, separated IEEE operations. Tie parity is irrelevant
-- to the bound; this premise also rules out FTZ within the certified radius.
def Nearest (p : Precision) (r : ℚ → Option ℚ) (B : ℚ) : Prop :=
  ∀ x, |x| ≤ B → ∃ y, r x = some y ∧ finite p y ∧
    ∀ z, finite p z → |y - x| ≤ |z - x|

private theorem grid (n : Nat) (x : ℚ) (nonnegative : 0 ≤ x) (upper : x ≤ n) :
    ∃ j : Nat, j ≤ n ∧ |(j : ℚ) - x| ≤ 1/2 := by
  induction n with
  | zero =>
    exact ⟨0, Nat.le_refl _, abs_le.mpr (by push_cast at upper ⊢; constructor <;> linarith)⟩
  | succ n ih =>
    by_cases old : x ≤ n
    · obtain ⟨j,hj,bound⟩ := ih old
      exact ⟨j, Nat.le.step hj, bound⟩
    · push_cast at upper
      by_cases near : x ≤ (n : ℚ) + 1/2
      · exact ⟨n, Nat.le_succ _, abs_le.mpr (by constructor <;> linarith)⟩
      · exact ⟨n+1, Nat.le_refl _, abs_le.mpr (by push_cast; constructor <;> linarith)⟩

theorem finite_nearest_envelope (p : Precision) (binade : Int)
    (low : (exponentRange p).1 ≤ binade) (high : binade ≤ (exponentRange p).2)
    (r : ℚ → Option ℚ) (primitive : Nearest p r (radius p binade))
    (x : ℚ) (inside : |x| ≤ radius p binade) :
    ∃ y, r x = some y ∧ |y - x| ≤ quantum p binade / 2 := by
  let step := quantum p binade
  have pos : 0 < step := zpow_pos (by norm_num) _
  have room : |x| / step ≤ (2 ^ fractionBits p : Nat) :=
    (div_le_iff₀ pos).mpr inside
  obtain ⟨j, hj, near⟩ :=
    grid (2 ^ fractionBits p) (|x| / step) (div_nonneg (abs_nonneg _) pos.le) room
  have jm : j < 2 ^ (fractionBits p + 1) := by
    rw [pow_succ]
    have nz : (0 : Nat) < 2 ^ fractionBits p := by positivity
    omega
  let z : ℚ := if 0 ≤ x then (j : ℚ) * step else -((j : ℚ) * step)
  have gridNonneg : 0 ≤ (j : ℚ) * step := mul_nonneg (by positivity) pos.le
  have repr : finite p z := by
    refine ⟨binade, j, low, high, jm, ?_⟩
    by_cases h : 0 ≤ x <;> simp [z, step, h, abs_of_nonneg gridNonneg]
  have dist : |((j : ℚ) * step - |x|)| ≤ step/2 := by
    calc
      |((j : ℚ) * step - |x|)| = |((j : ℚ) - |x| / step) * step| := by
        rw [sub_mul, div_mul_cancel₀ _ pos.ne']
      _ = |((j : ℚ) - |x| / step)| * step := by rw [abs_mul, abs_of_nonneg pos.le]
      _ ≤ (1/2) * step := mul_le_mul_of_nonneg_right near pos.le
      _ = step/2 := by ring
  have close : |z-x| ≤ step/2 := by
    by_cases h : 0 ≤ x
    · simpa [z, h, abs_of_nonneg h] using dist
    · have hn : x ≤ 0 := le_of_not_ge h
      have eq : z - x = -((j : ℚ) * step - |x|) := by
        simp only [z, h, ite_false, abs_of_nonpos hn]
        ring
      rwa [eq, abs_neg]
  obtain ⟨y, hy, _, minimal⟩ := primitive x inside
  exact ⟨y, hy, (minimal z repr).trans close⟩

def checkedFormat (p : Precision) (binade : Int)
    (low : (exponentRange p).1 ≤ binade) (high : binade ≤ (exponentRange p).2)
    (r : ℚ → Option ℚ) (primitive : Nearest p r (radius p binade)) :
    GateRoundoff.Format where
  round := r
  radius := radius p binade
  quantum := quantum p binade / 2
  error_nonnegative := div_nonneg (zpow_pos (by norm_num) _).le (by norm_num)
  round_checked := finite_nearest_envelope p binade low high r primitive


def terms (p : Precision) (imaginary : Bool) (mre mim re im : Nat → ℚ) (row : Nat) :
    List (ℚ × ℚ) :=
  (List.range 4).map (match p, imaginary with
    | .f32, false => NativeCpuDense.f32_out_re mre mim re im row
    | .f32, true => NativeCpuDense.f32_out_im mre mim re im row
    | .f64, false => NativeCpuDense.f64_out_re mre mim re im row
    | .f64, true => NativeCpuDense.f64_out_im mre mim re im row)

-- Independent row-major complex specification on the four saved columns.
def exactTerms (imaginary : Bool) (mre mim re im : Nat → ℚ) (row : Nat) :
    List (ℚ × ℚ) :=
  (List.range 4).map fun c =>
    let i := 4 * row + c
    if imaginary then (mre i * im c, mim i * re c)
    else (mre i * re c, -(mim i * im c))

theorem source_terms (p : Precision) (imaginary : Bool)
    (mre mim re im : Nat → ℚ) (row : Nat) :
    terms p imaginary mre mim re im row = exactTerms imaginary mre mim re im row := by
  cases p <;> cases imaginary <;>
    simp [terms, exactTerms, NativeCpuDense.f32_out_re, NativeCpuDense.f32_out_im,
      NativeCpuDense.f64_out_re, NativeCpuDense.f64_out_im, Nat.mul_comm]

theorem certified_row (p : Precision) (binade : Int)
    (low : (exponentRange p).1 ≤ binade) (high : binade ≤ (exponentRange p).2)
    (r : ℚ → Option ℚ) (primitive : Nearest p r (radius p binade))
    (imaginary : Bool) (mre mim re im : Nat → ℚ) (row : Nat) (K : ℚ)
    (K₀ : 0 ≤ K)
    (products : ∀ pq ∈ exactTerms imaginary mre mim re im row, |pq.1| ≤ K ∧ |pq.2| ≤ K)
    (headroom : 8*K + 16*(quantum p binade / 2) ≤ radius p binade) :
    ∃ y, UnitaryAdmission.gramFold r 0 (terms p imaginary mre mim re im row) = some y ∧
      |(y - ((exactTerms imaginary mre mim re im row).map fun pq => pq.1 + pq.2).sum)| ≤
        16*(quantum p binade / 2) := by
  let f := checkedFormat p binade low high r primitive
  let rows := exactTerms imaginary mre mim re im row
  have len : rows.length = 4 := by simp [rows, exactTerms]
  have start : GateRoundoff.Value f 0 0 0 0 := GateRoundoff.exactValue f (by simp)
  have fits : 0 + rows.length * (2*K) + (↑(0 + rows.length * 4) : ℚ) * f.quantum
      ≤ f.radius := by rw [len]; dsimp [f, checkedFormat]; norm_num; linarith
  obtain ⟨y,ok,val⟩ := UnitaryAdmission.dot_error f rows start products K₀ fits
  rw [source_terms]
  refine ⟨y, ok, ?_⟩
  simpa [len, f, checkedFormat] using val.error

open GpuDensityLayout in
/-- Clearing the two targets gives the unique spectator block, so a previous
    block store cannot change any of the four source columns of this block. -/
theorem independent_blocks (targets : List Nat) (left right c d : Nat)
    (lzero : ∀ q ∈ targets, left.testBit q = false)
    (rzero : ∀ q ∈ targets, right.testBit q = false)
    (separate : left ≠ right) :
    NativeDensityCell.replaceBits left c targets ≠ NativeDensityCell.replaceBits right d targets := by
  intro collision
  apply separate
  apply Nat.eq_of_testBit_eq
  intro q
  by_cases isTarget : q ∈ targets
  · rw [lzero q isTarget, rzero q isTarget]
  · rw [← source_replace_other left c q targets isTarget,
        ← source_replace_other right d q targets isTarget, collision]

open GpuDensityLayout in
theorem covers_all_rows (targets : List Nat) (distinct : targets.Nodup) (x : Nat) :
    let base := NativeDensityCell.replaceBits x 0 targets
    let slot := NativeDensityCell.extractBits x targets
    (∀ q ∈ targets, base.testBit q = false) ∧ slot < 2 ^ targets.length ∧
      NativeDensityCell.replaceBits base slot targets = x := by
  dsimp
  refine ⟨?_, source_pack_in_range _ _, ?_⟩
  · intro q h
    obtain ⟨j, hj, same⟩ := List.getElem_of_mem h
    rw [← same]
    simpa using source_replace_selected x 0 targets distinct ⟨j,hj⟩
  · apply Nat.eq_of_testBit_eq
    intro q
    by_cases isTarget : q ∈ targets
    · obtain ⟨j, hj, same⟩ := List.getElem_of_mem isTarget
      rw [← same, source_replace_selected _ _ _ distinct ⟨j,hj⟩]
      exact source_pack_selected x targets ⟨j,hj⟩
    · simp only [source_replace_other _ _ _ _ isTarget]

/-- Widening a finite binary32 coefficient does not need an error budget.
    The cast primitive must preserve a representable exact value. -/
theorem widening_representable (x : ℚ) (input : finite .f32 x) : finite .f64 x := by
  obtain ⟨k, m, low, high, width, magnitude⟩ := input
  simp [fractionBits, exponentRange] at low high width
  refine ⟨k, m * 2^29, ?_, ?_, ?_, ?_⟩
  · simp [exponentRange]; omega
  · simp [exponentRange]; omega
  · simp [fractionBits]; omega
  · rw [magnitude]
    unfold quantum fractionBits
    push_cast
    have exponents : k - (23 : Int) = (k - 52) + 29 := by omega
    rw [exponents, zpow_add₀ (by norm_num : (2 : ℚ) ≠ 0)]
    norm_num
    ring

def sourceSlots (p : Precision) (base a b : Nat) : List Nat :=
  match p with
  | .f32 => unitaryTwoSlots32 base a b
  | .f64 => unitaryTwoSlots64 base a b

open GpuDensityLayout in
theorem slot_in_register (p : Precision) (n base a b col : Nat)
    (ha : base.testBit a = false) (hb : base.testBit b = false) (different : a ≠ b)
    (aFits : a < n) (bFits : b < n) (baseFits : base < 2^n) (colFits : col < 4) :
    (sourceSlots p base a b).getD col 0 < 2^n := by
  have slots := UnitaryAdmission.source_two_target_slots base a b col ha hb different colFits
  have maps : (sourceSlots p base a b).getD col 0 = NativeDensityCell.replaceBits base col [a,b] := by
    cases p
    · exact slots.1
    · exact slots.2
  rw [maps]
  exact source_replace_in_register _ _ _ _ (by simpa using And.intro aFits bFits) baseFits

open GpuDensityLayout in
/-- Every global destination is the observable row of one active block. The
    independent specification reads columns by replacing the destination's
    target bits, not by assuming that local row order is global index order. -/
theorem certified_raw_component (p : Precision) (binade : Int)
    (low : (exponentRange p).1 ≤ binade) (high : binade ≤ (exponentRange p).2)
    (r : ℚ → Option ℚ) (primitive : Nearest p r (radius p binade))
    (imaginary : Bool) (mre mim : Nat → ℚ) (inputR inputI : Nat → ℚ)
    (a b x : Nat) (distinct : a ≠ b) (K : ℚ) (K₀ : 0 ≤ K)
    (room : 8*K + 16*(quantum p binade / 2) ≤ radius p binade)
    (products :
      let row := NativeDensityCell.extractBits x [a,b]
      let re := fun c => inputR (NativeDensityCell.replaceBits x c [a,b])
      let im := fun c => inputI (NativeDensityCell.replaceBits x c [a,b])
      ∀ pq ∈ exactTerms imaginary mre mim re im row, |pq.1| ≤ K ∧ |pq.2| ≤ K) :
    let base := NativeDensityCell.replaceBits x 0 [a,b]
    let row := NativeDensityCell.extractBits x [a,b]
    let slot := fun c => (sourceSlots p base a b).getD c 0
    let source := terms p imaginary mre mim (fun c => inputR (slot c)) (fun c => inputI (slot c)) row
    let reference := exactTerms imaginary mre mim
      (fun c => inputR (NativeDensityCell.replaceBits x c [a,b]))
      (fun c => inputI (NativeDensityCell.replaceBits x c [a,b])) row
    slot row = x ∧
    ∃ y, UnitaryAdmission.gramFold r 0 source = some y ∧
      |(y - (reference.map fun pq => pq.1 + pq.2).sum)| ≤ 16*(quantum p binade / 2) := by
  let targets := [a,b]
  have unique : targets.Nodup := by simp [targets, distinct]
  let base := NativeDensityCell.replaceBits x 0 targets
  let row := NativeDensityCell.extractBits x targets
  obtain ⟨zero, rowFits, covered⟩ := covers_all_rows targets unique x
  change row < 4 at rowFits
  have accesses (c : Nat) (valid : c < 4) :
      (sourceSlots p base a b).getD c 0 = NativeDensityCell.replaceBits base c targets := by
    have slots := UnitaryAdmission.source_two_target_slots base a b c
      (zero a (by simp [targets])) (zero b (by simp [targets])) distinct valid
    cases p
    · exact slots.1
    · exact slots.2
  dsimp only
  refine ⟨(accesses row rowFits).trans covered, ?_⟩
  have same (c : Nat) (valid : c < 4) :
      (sourceSlots p base a b).getD c 0 = NativeDensityCell.replaceBits x c targets := by
    rw [accesses c valid]
    apply Nat.eq_of_testBit_eq
    intro q
    by_cases member : q ∈ targets
    · obtain ⟨j, hj, eq⟩ := List.getElem_of_mem member
      rw [← eq, source_replace_selected _ _ _ unique ⟨j,hj⟩,
        source_replace_selected _ _ _ unique ⟨j,hj⟩]
    · simp only [base, source_replace_other _ _ _ _ member]
  have source_eq : terms p imaginary mre mim
      (fun c => inputR ((sourceSlots p base a b).getD c 0))
      (fun c => inputI ((sourceSlots p base a b).getD c 0)) row =
      terms p imaginary mre mim
        (fun c => inputR (NativeDensityCell.replaceBits x c targets))
        (fun c => inputI (NativeDensityCell.replaceBits x c targets)) row := by
    rw [source_terms, source_terms]
    unfold exactTerms
    apply List.map_congr_left
    intro c mem
    dsimp only
    rw [same c (List.mem_range.mp mem)]
  rw [source_eq]
  exact certified_row p binade low high r primitive imaginary mre mim _ _ row K K₀ products room

-- IEEE RNE is sign symmetric (signed zero is identified in this model).
-- Reusing the existing dot theorem with signed exact products needs this
-- bridge for the real column's actual subtraction of a rounded product.
theorem signed_product (r : ℚ → Option ℚ)
    (odd : ∀ a, r (-a) = (r a).map Neg.neg) (a b : ℚ) :
    (do let p ← r a; let q ← r b; r (p-q)) =
      (do let p ← r a; let q ← r (-b); r (p+q)) := by
  rw [odd]
  cases r a <;> cases r b <;> simp [sub_eq_add_neg]

-- This is the real CPU controller projection composed with a readback,
-- not a second kernel run outside the selected gate callback.
theorem failed_plan_cannot_publish {E S O : Type}
    (first : List CpuRaw.Stage) (bad : CpuRaw.Stage) (rest : List CpuRaw.Stage)
    (route : CpuRaw.Backend) (check : CpuRaw.Stage → Except E Unit)
    (start : CpuRaw.InitialInput → S) (precision : S → CpuRaw.Precision)
    (kernel : CpuRaw.Precision → CpuRaw.Payload → S → Except E S)
    (readback : S → Except E O) (invalid err : E)
    (split : CpuRaw.sourcePrefix = first ++ bad :: rest)
    (good : ∀ step ∈ first, check step = .ok ()) (fail : check bad = .error err) :
    (CpuRaw.sourceRun route check start precision kernel invalid).bind readback = .error err := by
  rw [CpuRaw.first_typed_error route check start precision kernel invalid err first rest bad split
    good fail]
  rfl

#print axioms radius_power
#print axioms finite_nearest_envelope
#print axioms source_terms
#print axioms certified_row
#print axioms independent_blocks
#print axioms covers_all_rows
#print axioms widening_representable
#print axioms slot_in_register
#print axioms certified_raw_component
#print axioms signed_product
#print axioms failed_plan_cannot_publish

end CpuDenseRoundoff
