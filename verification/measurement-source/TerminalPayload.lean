import Std
import TerminalRoutes
import TerminalPayloadSource

namespace TerminalPayload

-- Mathematical lifts: float/array arithmetic is not interpreted by Lean.
def born (real imag : Rat) : Rat := real * real + imag * imag

theorem source_born_terms (real imag : Rat) :
    terminalCpu32Born real imag = born real imag ∧
    terminalHost64Born real imag = born real imag ∧
    terminalDevice32Born real imag = born real imag := by
  exact ⟨rfl, rfl, rfl⟩

-- enumerate before the filter, as in the guarded public adapters.
def sparseRows [LT α] [DecidableLT α] [OfNat α 0] (start : Nat) :
    List α → List (Nat × α)
  | [] => []
  | value :: rest =>
    let tail := sparseRows (start + 1) rest
    if 0 < value then (start, value) :: tail else tail

theorem sparse_exact [LT α] [DecidableLT α] [OfNat α 0]
    (dense : List α) (start key : Nat) (value : α) :
    (key, value) ∈ sparseRows start dense ↔
      ∃ index, dense[index]? = some value ∧ key = start + index ∧ 0 < value := by
  induction dense generalizing start with
  | nil => simp [sparseRows]
  | cons a tail ih =>
    constructor
    · intro row
      simp only [sparseRows] at row
      split at row
      · simp only [List.mem_cons, Prod.mk.injEq] at row
        rcases row with row | row
        · exact ⟨0, by simpa using row.2.symm, by simpa using row.1, row.2.symm ▸ ‹0 < a›⟩
        · obtain ⟨i, atI, ix, pos⟩ := (ih (start + 1)).mp row
          exact ⟨i + 1, atI, by omega, pos⟩
      · obtain ⟨i, atI, ix, pos⟩ := (ih (start + 1)).mp row
        exact ⟨i + 1, atI, by omega, pos⟩
    · rintro ⟨i, atI, ix, pos⟩
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at atI
        subst value
        simp [sparseRows, ix, pos]
      | succ i =>
        have row := (ih (start + 1)).mpr ⟨i, atI, by omega, pos⟩
        simp [sparseRows]
        split <;> simp [row]

theorem sparse_sorted [LT α] [DecidableLT α] [OfNat α 0] (dense : List α) (start : Nat) :
    (sparseRows start dense).Pairwise (fun a b => a.1 < b.1) := by
  induction dense generalizing start with
  | nil => simp [sparseRows]
  | cons _ tail ih =>
    simp only [sparseRows]
    split
    · refine List.pairwise_cons.mpr ⟨?_, ih (start + 1)⟩
      rintro ⟨key, value⟩ entry
      obtain ⟨i, _, ix, _⟩ := (sparse_exact tail (start + 1) key value).mp entry
      change start < key
      omega
    · exact ih (start + 1)

theorem standard_mass (counts : List Nat) (start shots : Nat) (draw : counts.sum = shots) :
    ((sparseRows start counts).map Prod.snd).sum = shots := by
  suffices ∀ (xs : List Nat) (s : Nat), ((sparseRows s xs).map Prod.snd).sum = xs.sum by
    rw [this, draw]
  intro xs s
  induction xs generalizing s with
  | nil => rfl
  | cons n tail ih =>
    simp only [sparseRows]
    split
    · simp [ih]
    · have : n = 0 := by omega
      simp [ih, this]

def normalize (payload : List Rat) (total : Rat) : List Rat :=
  payload.map (· / total)

private theorem map_mul_sum (values : List Rat) (scale : Rat) :
    (values.map (· * scale)).sum = values.sum * scale := by
  induction values with
  | nil => simp
  | cons value rest ih => simp [ih, Rat.add_mul]

theorem normalize_unit (payload : List Rat) (total : Rat) (mass : payload.sum = total)
    (positive : 0 < total) : (normalize payload total).sum = 1 := by
  change (payload.map (· * total⁻¹)).sum = 1
  rw [map_mul_sum, mass]
  exact Rat.mul_inv_cancel _ (Rat.ne_of_lt positive).symm

def standard (validated : Except Unit (List Rat)) (draw : List Rat → List Nat) :
    Except Unit (List (Nat × Nat)) :=
  validated.map (fun probabilities => sparseRows 0 (draw probabilities))

def ideal (validated : Except Unit (List Rat)) (shots : Nat) :
    Except Unit (List (Nat × Rat)) :=
  validated.map (fun probabilities =>
    (sparseRows 0 probabilities).map (fun row => (row.1, row.2 * (shots : Rat))))

theorem malformed_has_no_rows (draw : List Rat → List Nat) (shots : Nat) :
    standard (.error ()) draw = .error () ∧ ideal (.error ()) shots = .error () := by
  exact ⟨rfl, rfl⟩

theorem standard_public (probabilities : List Rat) (draw : List Rat → List Nat) (shots : Nat)
    (shape : (draw probabilities).length = probabilities.length)
    (drawMass : (draw probabilities).sum = shots) :
    ∃ rows, standard (.ok probabilities) draw = .ok rows ∧
      rows.Pairwise (fun a b => a.1 < b.1) ∧
      (rows.map Prod.snd).sum = shots ∧
      ∀ key value, (key, value) ∈ rows ↔
        key < probabilities.length ∧ (draw probabilities)[key]? = some value ∧ 0 < value := by
  refine ⟨_, rfl, sparse_sorted _ _, standard_mass _ _ _ drawMass, ?_⟩
  intro key value
  rw [sparse_exact]
  constructor
  · rintro ⟨i, atI, ix, pos⟩
    simp at ix
    subst i
    have inside : key < (draw probabilities).length := by
      by_cases inside : key < (draw probabilities).length
      · exact inside
      · simp [List.getElem?_eq_none (Nat.le_of_not_gt inside)] at atI
    exact ⟨shape ▸ inside, atI, pos⟩
  · rintro ⟨_, atI, pos⟩
    exact ⟨key, atI, by simp, pos⟩

-- The implementation filters before multiplication. This is the same as
-- filtering the weighted vector only for positive shots in the exact model.
theorem ideal_public (payload : List Rat) (total : Rat) (shots : Nat) (positive : 0 < shots) :
    ∃ rows, ideal (.ok (normalize payload total)) shots = .ok rows ∧
      rows.Pairwise (fun a b => a.1 < b.1) ∧
      ∀ key weight, (key, weight) ∈ rows ↔
        ∃ mass, payload[key]? = some mass ∧
          (mass / total) * (shots : Rat) = weight ∧ 0 < weight := by
  refine ⟨_, rfl, List.pairwise_map.mpr (sparse_sorted _ _), ?_⟩
  intro key weight
  rw [List.mem_map]
  have shotPositive : 0 < (shots : Rat) := Rat.natCast_pos.mpr positive
  constructor
  · rintro ⟨⟨basis, probability⟩, entry, equal⟩
    simp only [Prod.mk.injEq] at equal
    obtain ⟨i, atI, ix, pos⟩ := (sparse_exact (normalize payload total) 0 basis probability).mp entry
    simp at ix
    subst basis
    have keyEq : i = key := equal.1
    subst i
    simp only [normalize, List.getElem?_map] at atI
    cases found : payload[key]? with
    | none => simp [found] at atI
    | some mass =>
      have eq : mass / total = probability := by simpa [found] using atI
      exact ⟨mass, rfl, eq ▸ equal.2, equal.2 ▸ Rat.mul_pos pos shotPositive⟩
  · rintro ⟨mass, atI, eq, pos⟩
    refine ⟨(key, mass / total), (sparse_exact _ _ _ _).mpr ⟨key, ?_, by simp, ?_⟩, ?_⟩
    · simp [normalize, atI]
    · exact (Rat.mul_pos_iff_of_pos_right shotPositive).mp (eq ▸ pos)
    · simp [eq]

private theorem rational_sparse_mass (ps : List Rat) (start : Nat)
    (nonnegative : ∀ p ∈ ps, 0 ≤ p) : ((sparseRows start ps).map Prod.snd).sum = ps.sum := by
  induction ps generalizing start with
  | nil => rfl
  | cons p rest ih =>
    have tail : ∀ q ∈ rest, 0 ≤ q := fun q h => nonnegative q (by simp [h])
    have head : 0 ≤ p := nonnegative p (by simp)
    simp only [sparseRows]
    split
    · simp [ih _ tail]
    · have zero := Rat.le_antisymm (Rat.not_lt.mp ‹¬ 0 < p›) head
      simp [ih _ tail, zero, Rat.zero_add]

theorem ideal_expected_mass (payload : List Rat) (total : Rat) (shots : Nat)
    (mass : payload.sum = total) (positive : 0 < total)
    (nonnegative : ∀ p ∈ normalize payload total, 0 ≤ p) :
    ∃ rows, ideal (.ok (normalize payload total)) shots = .ok rows ∧
      (rows.map Prod.snd).sum = (shots : Rat) := by
  refine ⟨_, rfl, ?_⟩
  let input := sparseRows 0 (normalize payload total)
  have mulMap : ((input.map (fun row => (row.1, row.2 * (shots : Rat)))).map Prod.snd) =
      (input.map Prod.snd).map (· * (shots : Rat)) := by
    simp only [List.map_map]
    rfl
  change ((input.map (fun row => (row.1, row.2 * (shots : Rat)))).map Prod.snd).sum = _
  rw [mulMap, map_mul_sum, rational_sparse_mass _ _ nonnegative, normalize_unit _ _ mass positive]
  simp

-- Given the basis-ordered decoded slice and successful reservation, the
-- emitted copy must preserve every position before either public result.
theorem metal_readback_keeps_public_basis (payload : List Rat) (total : Rat) (shots : Nat)
    (draw : List Rat → List Nat) :
    (∀ key : Nat, (terminalMetalReadback payload)[key]? = payload[key]?) ∧
      standard (.ok (normalize (terminalMetalReadback payload) total)) draw =
        standard (.ok (normalize payload total)) draw ∧
      ideal (.ok (normalize (terminalMetalReadback payload) total)) shots =
        ideal (.ok (normalize payload total)) shots := by
  exact ⟨fun _ => rfl, rfl, rfl⟩

namespace NativeIdeal
open TerminalRoutes

-- Converted circuit, or converted state with its optional copied QSV.
abbrev Input (C V : Type) := Sum C (C × Option V)

def sourceRequest : Input C V → C × Option V
  | .inl c => (c, terminalIdealInput false none)
  | .inr (c, v) => (c, terminalIdealInput true v)

def request : Input C V → C × Option V
  | .inl c => (c, none)
  | .inr pair => pair

-- Operations are parameters. Rat gives the exact lift, not a rounding theorem.
variable {n : Nat}
section
variable [Mul α] [Add α]

def weight (z : α × α) (scale : α) := (z.1 * z.1 + z.2 * z.2) * scale

theorem same_basis (state : Fin n → α × α) (scale : α) (i : Fin n) :
    terminalIdealStore (terminalIdealPlanes ∘ state) scale i = (i, weight (state i) scale) := by
  rfl

-- Scatter by the emitted destination. Once each slot has a unique writer,
-- scheduling and the initial contents of the output buffer are irrelevant.
def slot (store : Fin n → Fin n × α) (key : Fin n) (old : α) (work : List (Fin n)) :=
  work.foldr (fun i acc => if (store i).1 = key then (store i).2 else acc) old

theorem written (state : Fin n → α × α) (scale old : α) (key : Fin n)
    (work : List (Fin n)) (covered : key ∈ work) :
    slot (terminalIdealStore (terminalIdealPlanes ∘ state) scale) key old work =
      weight (state key) scale := by
  induction work with
  | nil => simp at covered
  | cons i rest ih =>
    by_cases h : i = key
    · subst i
      simp [slot, same_basis]
    · have mem : key ∈ rest := by simpa [Ne.symm h] using covered
      simpa [slot, same_basis, h] using ih mem

variable [OfNat α 0]

def dense (state : Fin n → α × α) (scale : α) :=
  terminalMetalReadback (List.ofFn fun key =>
    slot (terminalIdealStore (terminalIdealPlanes ∘ state) scale) key 0 (List.finRange n))

theorem ordered (state : Fin n → α × α) (scale : α) :
    dense state scale = List.ofFn (fun i => weight (state i) scale) := by
  unfold dense
  change List.ofFn _ = _
  exact congrArg List.ofFn (funext fun i => written state scale 0 i _ (by simp))

end

variable [OfNat α 0] [LT α] [DecidableLT α]

-- Successful PyArray1<f32> uses the narrow tolerance. Metadata observations
-- also let malformed payloads stop before inspecting elements or total.
structure Host (α β : Type) where
  array : Bool
  vector : Bool
  widthOK : Bool
  floating : Bool
  finite : α → Bool
  sum64 : List α → β
  finite64 : β → Bool
  isClose : β → Nat → Rat → Rat → Bool

inductive Failure where
  | native (stage : IdealStage)
  | array | rank | width | length | dtype | nonfinite | negative | mass
  deriving DecidableEq

def checks (width shots : Nat) (host : Host α β) (xs : List α) : List (Failure × Bool) :=
  let total := host.sum64 xs
  terminalIdealChecks (.array, !host.array) (.rank, !host.vector) (.width, !host.widthOK)
    (.length, xs.length != 2^width) (.dtype, !host.floating)
    (.nonfinite, !xs.all host.finite) (.negative, xs.any (fun x => decide (x < 0)))
    (.mass, !host.finite64 total ||
      !host.isClose total shots terminalIdealTolerance terminalIdealTolerance)

theorem host_order (width shots : Nat) (host : Host α β) (xs : List α) :
    (checks width shots host xs).map Prod.fst =
      [.array, .rank, .width, .length, .dtype, .nonfinite, .negative, .mass] := rfl

theorem accepted (width shots : Nat) (host : Host α β) (xs : List α) :
    (checks width shots host xs).find? Prod.snd = none ↔
      host.array ∧ host.vector ∧ host.widthOK ∧ xs.length = 2^width ∧ host.floating ∧
      (∀ x ∈ xs, host.finite x) ∧ (∀ x ∈ xs, ¬ x < 0) ∧
      host.finite64 (host.sum64 xs) ∧
      host.isClose (host.sum64 xs) shots (1/100000) (1/100000) := by
  simp [List.find?_eq_none, checks, terminalIdealChecks, terminalIdealTolerance,
    List.all_eq_true, List.any_eq_false]

def result (failed : IdealStage → Bool) (width shots : Nat) (host : Host α β)
    (xs : List α) : Except Failure (List (Nat × α)) :=
  match terminalIdealStages.find? failed with
  | some stage => .error (.native stage)
  | none =>
    match (checks width shots host xs).find? Prod.snd with
    | some (reason, _) => .error reason
    | none => .ok (sparseRows 0 xs)

theorem native_order : terminalIdealStages =
    [.prepare, .checked_ideal_counts_len, .checked_allocation_bytes, .PlanReadback,
     .execute_to_device_with_fusion_and_extra, .create_empty_buffer, .launch_ideal_counts,
     .sync_client, .read_buffer, .checked_readback, .try_copy_readback] := rfl

variable (failed : IdealStage → Bool) (width shots : Nat) (host : Host α β)

theorem native_reject (xs : List α) (before after : List IdealStage) (bad : IdealStage)
    (order : terminalIdealStages = before ++ bad :: after)
    (passed : ∀ s ∈ before, failed s = false) (stop : failed bad = true) :
    result failed width shots host xs = .error (.native bad) := by
  have ok : before.find? failed = none := List.find?_eq_none.mpr (by simpa using passed)
  simp [result, order, List.find?_append, ok, stop]

theorem host_reject (xs : List α) (before after : List (Failure × Bool)) (bad : Failure)
    (native : terminalIdealStages.find? failed = none)
    (order : checks width shots host xs = before ++ (bad, true) :: after)
    (passed : ∀ p ∈ before, p.2 = false) :
    result failed width shots host xs = .error bad := by
  have ok : before.find? Prod.snd = none := List.find?_eq_none.mpr (by simpa using passed)
  simp [result, native, order, List.find?_append, ok]

variable [Mul α] [Add α]

-- A reached state is indexed by the actual converted request. No dense
-- weights or ordered probability vector are supplied by the caller.
def run (input : Input C V) (reach : C × Option V → Fin n → α × α)
    (cast32 : Nat → α) :=
  result failed width shots host (dense (reach (sourceRequest input)) (cast32 shots))

theorem public_alignment (input : Input C V) (reach : C × Option V → Fin n → α × α)
    (cast32 : Nat → α) (positive : 0 < shots) (fits : shots ≤ 2^24) :
    let expected := fun i => weight (reach (request input) i) (cast32 shots)
    sourceIdeal "metal" shots = [.convert, .nativeIdeal] ∧
    run failed width shots host input reach cast32 =
      result failed width shots host (List.ofFn expected) ∧
    ∀ rows, run failed width shots host input reach cast32 = .ok rows ↔
      terminalIdealStages.find? failed = none ∧
      (checks width shots host (List.ofFn expected)).find? Prod.snd = none ∧
      rows = sparseRows 0 (List.ofFn expected) := by
  have req : sourceRequest input = request input := by
    cases input <;> rfl
  dsimp only
  rw [metal_ideal_width_routing shots positive (by omega), ite_eq_left fits, run, req, ordered]
  refine ⟨rfl, rfl, ?_⟩
  intro rows
  unfold result
  split
  · simp_all
  · split <;> simp_all
    exact eq_comm

theorem public_keys (input : Input C V) (reach : C × Option V → Fin n → α × α)
    (cast32 : Nat → α) (positive : 0 < shots) (fits : shots ≤ 2^24)
    (rows : List (Nat × α)) (success : run failed width shots host input reach cast32 = .ok rows) :
    rows.Pairwise (fun a b => a.1 < b.1) ∧
    ∀ key value, (key, value) ∈ rows ↔
      ∃ h : key < n, weight (reach (request input) ⟨key, h⟩) (cast32 shots) = value ∧
        0 < value := by
  have alignment := public_alignment failed width shots host input reach cast32 positive fits
  obtain ⟨_, _, rfl⟩ := (alignment.2.2 rows).mp success
  refine ⟨sparse_sorted _ _, ?_⟩
  intro key value
  rw [sparse_exact]
  constructor
  · rintro ⟨i, atI, ix, pos⟩
    simp at ix
    subst i
    simp only [List.getElem?_ofFn] at atI
    split at atI
    · exact ⟨‹_›, Option.some.inj atI, pos⟩
    · contradiction
  · rintro ⟨h, eq, pos⟩
    exact ⟨key, by simp [h, eq], by simp, pos⟩

#print axioms same_basis
#print axioms host_order
#print axioms accepted
#print axioms native_order
#print axioms native_reject
#print axioms host_reject
#print axioms public_alignment
#print axioms public_keys
end NativeIdeal

#print axioms source_born_terms
#print axioms normalize_unit
#print axioms malformed_has_no_rows
#print axioms standard_public
#print axioms ideal_public
#print axioms ideal_expected_mass
#print axioms metal_readback_keeps_public_basis

end TerminalPayload
