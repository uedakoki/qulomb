namespace CpuReturnReentry

-- IEEE field representation, independent of the observed Python/Rust route.
-- The sign is data even for zero. Only finite binary32 words are admitted.
structure Fields where
  negative : Bool
  exponent : Nat
  fraction : Nat
  deriving DecidableEq

def widen32 (w : Fields) : Fields :=
  if w.exponent = 0 then
    if w.fraction = 0 then w
    else
      let leading := w.fraction.log2
      ⟨w.negative, 874 + leading,
        (w.fraction - 2^leading) * 2^(52 - leading)⟩
  else
    ⟨w.negative, 896 + w.exponent, w.fraction * 2^29⟩

-- Inverse on the image only. No statement about rounding arbitrary binary64
-- values to binary32, NaNs or conversions with a different requested dtype.
def narrowImage32 (w : Fields) : Fields :=
  if w.exponent = 0 then w
  else if w.exponent ≤ 896 then
    let leading := w.exponent - 874
    ⟨w.negative, 0, 2^leading + w.fraction / 2^(52 - leading)⟩
  else
    ⟨w.negative, w.exponent - 896, w.fraction / 2^29⟩

theorem finite_binary32_roundtrip (w : Fields) (fraction : w.fraction < 2^23) :
    narrowImage32 (widen32 w) = w := by
  rcases w with ⟨sign, exp, frac⟩
  change frac < 2^23 at fraction
  by_cases e : exp = 0
  · subst exp
    by_cases f : frac = 0
    · simp [widen32, narrowImage32, f]
    · have h := (Nat.log2_lt f).mpr fraction
      have hlow := Nat.log2_self_le f
      have hsub : 874 + frac.log2 ≤ 896 := by omega
      have hpos : 0 < 2^(52 - frac.log2) := Nat.pow_pos (by decide)
      simp [widen32, narrowImage32, f, hsub, Nat.mul_div_left _ hpos, Nat.add_sub_of_le hlow]
  · have hnormal : ¬ 896 + exp ≤ 896 := by omega
    simp [widen32, narrowImage32, e, hnormal, Nat.mul_div_left _ (by decide : 0 < 2^29)]

-- Exact unsigned magnitudes in a shared unit of 2^-1074. Comparing these
-- independently prevents a reversible but numerically wrong field mapping.
def magnitude32 (w : Fields) : Nat :=
  if w.exponent = 0 then w.fraction * 2^925
  else (2^23 + w.fraction) * 2^(924 + w.exponent)

def magnitude64 (w : Fields) : Nat :=
  if w.exponent = 0 then w.fraction
  else (2^52 + w.fraction) * 2^(w.exponent - 1)

theorem widening_preserves_representation (word : Fields) (fracFits : word.fraction < 2^23) :
    (widen32 word).negative = word.negative ∧ magnitude64 (widen32 word) = magnitude32 word := by
  rcases word with ⟨sign, exp, frac⟩
  change frac < 2^23 at fracFits
  by_cases e : exp = 0
  · subst exp
    by_cases f : frac = 0
    · subst frac
      simp only [widen32, magnitude64, magnitude32, ite_true, Nat.zero_mul, and_self]
    · have leading := (Nat.log2_lt f).mpr fracFits
      have low := Nat.log2_self_le f
      have mantissa : (2^52 : Nat) = 2^frac.log2 * 2^(52 - frac.log2) := by
        rw [← Nat.pow_add, Nat.add_sub_of_le (by omega : frac.log2 ≤ 52)]
      have shifted : 52 - frac.log2 + (874 + frac.log2 - 1) = 925 := by omega
      have expNonzero : 874 + frac.log2 ≠ 0 := by omega
      simp only [widen32, magnitude64, magnitude32, ite_true, f, expNonzero, ite_false,
        true_and]
      rw [mantissa, ← Nat.add_mul, Nat.add_sub_of_le low, Nat.mul_assoc, ← Nat.pow_add, shifted]
  · have mantissa : (2^52 : Nat) = 2^23 * 2^29 := by decide
    have shifted : 29 + (896 + exp - 1) = 924 + exp := by omega
    simp only [widen32, magnitude64, magnitude32, e, ite_false, true_and]
    have expNonzero : 896 + exp ≠ 0 := by omega
    simp only [expNonzero, ite_false]
    rw [mantissa, ← Nat.add_mul, Nat.mul_assoc, ← Nat.pow_add, shifted]


inductive Precision where
  | f32 | f64

def widen : Precision → Fields → Fields
  | .f32 => widen32
  | .f64 => id

def narrowImage : Precision → Fields → Fields
  | .f32 => narrowImage32
  | .f64 => id

def supported (p : Precision) (word : Fields) : Prop :=
  match p with
  | .f32 => word.exponent < 255 ∧ word.fraction < 2^23
  | .f64 => word.exponent < 2047 ∧ word.fraction < 2^52

theorem widening_stays_finite (p : Precision) (word : Fields) (finite : supported p word) :
    supported .f64 (widen p word) := by
  cases p with
  | f64 => exact finite
  | f32 =>
    rcases word with ⟨sign, exp, frac⟩
    change exp < 255 ∧ frac < 2^23 at finite
    have pow29 : 0 < 2^29 := by decide
    by_cases e : exp = 0
    · subst exp
      by_cases f : frac = 0
      · simp [widen, widen32, supported, f]
      · have lt := (Nat.log2_lt f).mpr finite.2
        have hbig : frac < 2^(frac.log2 + 1) := Nat.lt_log2_self
        rw [Nat.pow_add, Nat.pow_one] at hbig
        have fracSmall : frac - 2^frac.log2 < 2^frac.log2 := by omega
        have pow52 : 0 < 2^(52 - frac.log2) := Nat.pow_pos (by decide)
        have bound := Nat.mul_lt_mul_of_pos_right fracSmall pow52
        rw [← Nat.pow_add, Nat.add_sub_of_le (by omega : frac.log2 ≤ 52)] at bound
        simp [widen, widen32, supported, f, bound]
        omega
    · have bound := Nat.mul_lt_mul_of_pos_right finite.2 pow29
      rw [← Nat.pow_add] at bound
      simp [widen, widen32, supported, e]
      exact ⟨by omega, bound⟩

theorem cast_roundtrip (p : Precision) (word : Fields) (finite : supported p word) :
    narrowImage p (widen p word) = word := by
  cases p with
  | f32 => exact finite_binary32_roundtrip word finite.2
  | f64 => rfl


abbrev Amp := Fields × Fields

def entering (p : Precision) (stored : List Amp) : List Amp :=
  stored.map fun (re, im) => (narrowImage p (widen p re), narrowImage p (widen p im))

def admissibleWords (p : Precision) (stored : List Amp) : Prop :=
  ∀ row ∈ stored, supported p row.1 ∧ supported p row.2

theorem input_keeps_fields (p : Precision) (stored : List Amp)
    (finite : admissibleWords p stored) : entering p stored = stored := by
  simp only [entering]
  induction stored with
  | nil => rfl
  | cons row rest ih =>
    obtain ⟨real, imag⟩ := finite row (by simp)
    simp [cast_roundtrip p _ real, cast_roundtrip p _ imag,
      ih (fun row member => finite row (by simp [member]))]


-- Both admitted native precision variants split into new real/imaginary
-- planes, copy the planes, and traverse no operations for the empty request.
-- No arbitrary carry function or asserted carry identity is used.
def replay (p : Precision) (stored : List Amp)
    (validate : List Amp → Except E Unit) (allocate : Except E Unit)
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F) :
    Except F (List Amp) :=
  RawPublication.sourcePublish
    ((validate (entering p stored)).map fun _ => entering p stored)
    (fun values => allocate.map fun _ => sourceEmptyCopiedPlanes values)
    reserve width translate

private theorem empty_planes_restore (rows : List (A × A)) :
    HostStateNumbers.sourceAmp (sourceEmptyCopiedPlanes rows).1
      (sourceEmptyCopiedPlanes rows).2 = rows := by
  induction rows <;> simp_all [sourceEmptyCopiedPlanes, HostStateNumbers.sourceAmp]

theorem replay_accepted (p : Precision) (stored : List Amp)
    (finite : admissibleWords p stored) (validate : List Amp → Except E Unit)
    (admitted : validate stored = .ok ()) (allocate : Except E Unit) (allocated : allocate = .ok ())
    (reserve : Nat → Except E Unit) (width : Nat) (reserved : reserve (stored.length * width) = .ok ())
    (translate : E → F) :
    replay p stored validate allocate reserve width translate = .ok stored := by
  have count : (sourceEmptyCopiedPlanes stored).1.length = stored.length := by
    simp [sourceEmptyCopiedPlanes]
  simp [replay, input_keeps_fields p stored finite, RawPublication.sourcePublish,
    admitted, allocated, Except.map, count, reserved, empty_planes_restore]

theorem replay_first_error_preserves_previous_views (p : Precision) (stored : List Amp)
    (finite : admissibleWords p stored) (validate : List Amp → Except E Unit)
    (refused : validate stored = .error error) (allocate : Except E Unit)
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (s : PublicationLeases.Ledger (List Amp)) (fresh : Nat) :
    let outcome := replay p stored validate allocate reserve width translate
    outcome = .error (translate error) ∧ s.update (.publish fresh outcome) = s := by
  simp [replay, input_keeps_fields p stored finite, RawPublication.sourcePublish,
    refused, Except.map, PublicationLeases.Ledger.update]

theorem replay_and_older_view (p : Precision) (stored : List Amp)
    (finite : admissibleWords p stored) (validate : List Amp → Except E Unit)
    (admitted : validate stored = .ok ()) (allocate : Except E Unit) (allocated : allocate = .ok ())
    (reserve : Nat → Except E Unit) (width : Nat) (reserved : reserve (stored.length * width) = .ok ())
    (translate : E → F) (s : PublicationLeases.Ledger (List Amp))
    (token fresh index : Nat) (old : PublicationLeases.Lease)
    (live : PublicationLeases.Live s token old) (free : s.leases fresh = none) :
    let outcome := replay p stored validate allocate reserve width translate
    let next := s.update (.publish fresh outcome)
    next.published[s.published.length]? = some stored ∧
    PublicationLeases.read (fun raw i => raw[i]?) next token index =
      PublicationLeases.read (fun raw i => raw[i]?) s token index := by
  simp only [replay_accepted p stored finite validate admitted allocate allocated reserve width
    reserved translate]
  have preserved := PublicationLeases.old_view (E := F) s token old live
    [.publish fresh (.ok stored)] (by simp [PublicationLeases.keeps])
    (fun raw i => raw[i]?) index
  exact ⟨(PublicationLeases.new_publication (E := F) s free stored).1, preserved⟩

-- Ordinary consumer: both the fresh publication and the older view must be
-- observations of their own results, not just successful return names.
example (p : Precision) (stored : List Amp)
    (finite : admissibleWords p stored) (validate : List Amp → Except E Unit)
    (admitted : validate stored = .ok ()) (allocate : Except E Unit) (allocated : allocate = .ok ())
    (reserve : Nat → Except E Unit) (width : Nat) (reserved : reserve (stored.length * width) = .ok ())
    (translate : E → F) (s : PublicationLeases.Ledger (List Amp))
    (token fresh index : Nat) (old : PublicationLeases.Lease)
    (live : PublicationLeases.Live s token old) (free : s.leases fresh = none)
    (prior : List Amp) (priorAt : s.published[old.generation]? = some prior) :
    let next := s.update (.publish fresh (replay p stored validate allocate reserve width translate))
    next.published[s.published.length]? = some stored ∧
    PublicationLeases.read (fun raw i => raw[i]?) next token index =
      (prior[old.select index]?).map (fun v => ⟨old.generation, .readOnly, v⟩) := by
  obtain ⟨freshPayload, priorRead⟩ := replay_and_older_view p stored finite validate admitted
    allocate allocated reserve width reserved translate s token fresh index old live free
  exact ⟨freshPayload, priorRead.trans
    (PublicationLeases.read_bound s token old prior live.1 priorAt _ index)⟩


-- Input refusal must expose the original translated error and cannot
-- publish a new generation or change any previous logical observation.
example (p : Precision) (stored : List Amp)
    (finite : admissibleWords p stored) (validate : List Amp → Except E Unit)
    (refused : validate stored = .error error) (allocate : Except E Unit)
    (reserve : Nat → Except E Unit) (width : Nat) (translate : E → F)
    (s : PublicationLeases.Ledger (List Amp)) (fresh token index : Nat) :
    let outcome := replay p stored validate allocate reserve width translate
    let next := s.update (.publish fresh outcome)
    outcome = .error (translate error) ∧ next = s ∧
      PublicationLeases.read (fun raw i => raw[i]?) next token index =
        PublicationLeases.read (fun raw i => raw[i]?) s token index := by
  obtain ⟨sameError, sameLedger⟩ := replay_first_error_preserves_previous_views
    p stored finite validate refused allocate reserve width translate s fresh
  exact ⟨sameError, sameLedger,
    congrArg (fun ledger => PublicationLeases.read (fun raw i => raw[i]?) ledger token index)
      sameLedger⟩


#print axioms widening_preserves_representation
#print axioms cast_roundtrip
#print axioms replay_accepted
#print axioms replay_first_error_preserves_previous_views
#print axioms replay_and_older_view
end CpuReturnReentry
