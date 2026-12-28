namespace MixedUnitary
open Lean.Grind

-- Independent I/X/Y/Z entries. none denotes zero; some n denotes i^n.
-- Positions are little-endian local axes, not sorted physical wires.
inductive Pauli where | i | x | y | z
  deriving DecidableEq

def entry : Pauli → Bool → Bool → Option Nat
  | .i, r, c => if r = c then some 0 else none
  | .x, r, c => if r ≠ c then some 0 else none
  | .y, false, true => some 3
  | .y, true, false => some 1
  | .y, _, _ => none
  | .z, false, false => some 0
  | .z, true, true => some 2
  | .z, _, _ => none

def tensor : List (Pauli × Bool × Bool) → Option Nat
  | [] => some 0
  | (p,r,c) :: rest => do
    let phase ← entry p r c
    let tail ← tensor rest
    return phase + tail

def Pauli.id : Pauli → Nat
  | .i => 0
  | .x => 1
  | .y => 2
  | .z => 3

-- Decoding the checked masks at each original column is sitewise:
-- XOR controls the one possible row; popcounts sum these indicators.
def reached : List (Pauli × Bool × Bool) → Bool
  | [] => true
  | (p,r,c) :: rest => (r == (c ^^ sourceFlip p.id)) && reached rest

def yCount : List (Pauli × Bool × Bool) → Nat
  | [] => 0
  | (p,_,_) :: rest => (if sourceY p.id then 1 else 0) + yCount rest

def negativeCount : List (Pauli × Bool × Bool) → Nat
  | [] => 0
  | (p,_,c) :: rest => (if c && (sourceY p.id || sourceZ p.id) then 1 else 0) + negativeCount rest

theorem mask_tensor (sites : List (Pauli × Bool × Bool)) :
    (if reached sites then some (yCount sites + 2 * negativeCount sites) else none) =
      tensor sites := by
  induction sites with
  | nil => rfl
  | cons site rest ih =>
    obtain ⟨p,r,c⟩ := site
    simp only [tensor]
    rw [← ih]
    cases p <;> cases r <;> cases c <;> cases h : reached rest <;>
      simp [entry, reached, yCount, negativeCount,
        sourceFlip, sourceY, sourceZ, Pauli.id, h] <;> omega

-- Numeric ndarray coordinates of the checked assignment
-- matrix[column XOR flip_mask, column]; the first index is not the input.
theorem source_coordinates {k c mask : Nat} (column : c < 2 ^ k) (flips : mask < 2 ^ k) :
    c ^^^ mask < 2 ^ k ∧
    ∀ axis, (c ^^^ mask).testBit axis = (c.testBit axis ^^ mask.testBit axis) := by
  exact ⟨Nat.xor_lt_two_pow column flips, Nat.testBit_xor c mask⟩

-- The fold uses full popcount while the Python branch uses only its parity.
theorem phase_mod_four (y n : Nat) :
    (y + 2 * (n % 2)) % 4 = (y + 2 * n) % 4 := by omega

-- Embed using the declared target function for both row and column. Spectator
-- differences have zero entry; reversing nonidentical targets is observable.
def physicalSites {k n : Nat} (targets : Fin k → Fin n) (p : Fin k → Pauli)
    (row column : Fin n → Bool) : List (Pauli × Bool × Bool) :=
  (List.finRange k).map fun j => (p j, row (targets j), column (targets j))

theorem physical_tensor {k n : Nat} (targets : Fin k → Fin n) (p : Fin k → Pauli)
    (row column : Fin n → Bool) (spectators : Bool) :
    (if spectators && reached (physicalSites targets p row column) then
       some (yCount (physicalSites targets p row column) +
        2 * negativeCount (physicalSites targets p row column)) else none) =
      (if spectators then tensor (physicalSites targets p row column) else none) := by
  cases spectators <;> simp [mask_tensor]

-- Residue may occupy the sole position after *all* original slots, including
-- zero-weight and existing identity slots. Each successful zip has equal arity.
theorem original_slot (a : List (Term S)) (j : Nat) (hj : j < a.length) :
    (complete a)[j]? = a[j]? := by
  unfold complete
  split
  · exact List.getElem?_append_left hj
  · rfl

theorem final_slot (a : List (Term S)) :
    (complete a)[a.length]? = if mass a < 1 then some (1 - mass a, id) else none := by
  unfold complete
  split <;> simp [*]

theorem completion_idempotent (a : List (Term S)) (legal : mass a ≤ 1) :
    complete (complete a) = complete a := by
  change (if mass (complete a) < 1 then _ else complete a) = complete a
  simp [exact_completion a legal]

-- Formal sufficient exact interpretation of sqrt(p): the common real scale
-- acts on the selected row AND its conjugate, not as separate sampling weights.
theorem scaled_entry {R : Type} [CommSemiring R] (star : R → R)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (p s row column : R) (scale : s * star s = p) :
    (s * row) * star (s * column) = p * (row * star column) := by
  rw [mul, ← scale]
  grind

-- Full arbitrary indexed pairing is a typed consumer of the emitted source,
-- not a theorem-name-only check or a single example.
def paired (p : Option Rat) (m : Option A) : Option (Rat × A) :=
  match p, m with
  | some w, some a => some (w,a)
  | _, _ => none

theorem source_slots {A : Type} (ps : List Rat) (ms : List A) (j : Nat) :
    (sourcePauli ps ms)[j]? = paired ps[j]? ms[j]? ∧
    (sourceMatrix ps ms)[j]? = paired ps[j]? ms[j]? := by
  simp only [sourcePauli, sourceMatrix]
  induction j generalizing ps ms with
  | zero => cases ps <;> cases ms <;> exact ⟨rfl,rfl⟩
  | succ j ih =>
    cases ps <;> cases ms <;> first | exact ih _ _ | simp [paired]

-- Each original slot reaches the same complex products in the consuming
-- contractions. Terms may be arbitrary matrices: no unitary premise.
theorem source_weighted_slot {I R : Type} [CommSemiring R]
    (star : R → R) (mul : ∀ a b, star (a*b) = star a * star b)
    (coeff sqrt : Rat → R) (ps : List Rat) (ms : List (I → I → R))
    (scale : ∀ w ∈ ps, sqrt w * star (sqrt w) = coeff w)
    (j : Nat) (r c r' c' : I) :
    let weighted := fun (b : Rat × (I → I → R)) =>
      coeff b.1 * (b.2 r c * star (b.2 r' c'))
    let fromKraus := fun (b : Rat × (I → I → R)) =>
      (sqrt b.1 * b.2 r c) * star (sqrt b.1 * b.2 r' c')
    (sourcePauli ps ms)[j]?.map fromKraus = (paired ps[j]? ms[j]?).map weighted ∧
    (sourceMatrix ps ms)[j]?.map fromKraus = (paired ps[j]? ms[j]?).map weighted := by
  intro weighted fromKraus
  obtain ⟨pauli, matrix⟩ := source_slots ps ms j
  rw [pauli, matrix]
  have h : (paired ps[j]? ms[j]?).map fromKraus = (paired ps[j]? ms[j]?).map weighted := by
    cases hp : ps[j]? with
    | none => rfl
    | some w =>
      cases ms[j]? with
      | none => rfl
      | some m =>
        change some (fromKraus (w,m)) = some (weighted (w,m))
        congr 1
        exact scaled_entry star mul _ _ _ _ (scale w (List.mem_of_getElem? hp))
  exact ⟨h,h⟩

theorem source_residual (a : List (Term S)) (legal : mass a ≤ 1) :
    sourcePauliComplete a = complete a ∧
    sourceMatrixComplete a = complete a ∧
    sourceMatrixComplete (sourcePauliComplete a) = complete a ∧
    mass (sourcePauliComplete a) = 1 := by
  change complete a = complete a ∧ complete a = complete a ∧
    complete (complete a) = complete a ∧ mass (complete a) = 1
  exact ⟨rfl, rfl, completion_idempotent a legal, exact_completion a legal⟩

theorem depolarizing_slots (k : Nat) (e : Rat) :
    (sourceWords k).length = 4 ^ k ∧
    (sourceWords k).head? = some (List.replicate k 0) ∧
    (sourceDepolWeights k e).length = (sourceWords k).length := by
  have count : (sourceWords k).length = 4 ^ k := by
    induction k with
    | zero => rfl
    | succ k ih => simp [sourceWords, ih, Nat.pow_succ]; omega
  have first : ∀ n, (sourceWords n).head? = some (List.replicate n 0) := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => simp [sourceWords, List.head?_append, ih, List.replicate_succ]
  refine ⟨count, first k, ?_⟩
  simp [sourceDepolWeights, count]
  have h : 0 < 4 ^ k := Nat.pow_pos (by decide)
  omega

private theorem repeated_mass (n : Nat) (w : Rat) :
    mass ((List.replicate n w).map (fun p => (p, @id Unit))) = (n : Rat) * w := by
  induction n with
  | zero => simp [mass]
  | succ n ih =>
    change w + mass ((List.replicate n w).map (fun p => (p, @id Unit))) = _
    rw [ih]
    grind

theorem depolarizing_mass (k : Nat) (hk : 0 < k) (e : Rat) :
    mass ((sourceDepolWeights k e).map (fun p => (p, @id Unit))) = 1 := by
  have h : 1 < 4 ^ k := by
    cases k with
    | zero => omega
    | succ k =>
      have hp : 0 < 4 ^ k := Nat.pow_pos (by decide)
      simp only [Nat.pow_succ]
      omega
  let n := 4 ^ k - 1
  have nz : (n : Rat) ≠ 0 := by
    have hn : n ≠ 0 := by dsimp [n]; omega
    exact_mod_cast hn
  change (1 - e) + mass ((List.replicate n (e / (n : Rat))).map
    (fun p => (p, @id Unit))) = 1
  rw [repeated_mass, Rat.div_def]
  calc
    _ = (1 - e) + e * ((n : Rat) * (n : Rat)⁻¹) := by grind
    _ = 1 := by rw [Rat.mul_inv_cancel _ nz]; grind

-- The allowed residual cannot reappear downstream on the normalized
-- arbitrary-width depolarizing sequence.
theorem depolarizing_no_residual (k : Nat) (hk : 0 < k) (e : Rat) :
    sourcePauliComplete ((sourceDepolWeights k e).map (fun p => (p, @id Unit))) =
      (sourceDepolWeights k e).map (fun p => (p, @id Unit)) := by
  simp [sourcePauliComplete, depolarizing_mass k hk e]


-- The fixed source table is I/X/Y/Z. Its order within each family is the
-- adapter's branch order, not a promise of equal seeded traces across engines.
inductive BasicNoise where | bit | phase | independentXZ | isotropic
  deriving DecidableEq

def BasicNoise.code : BasicNoise → Nat
  | .bit => 0
  | .phase => 1
  | .independentXZ => 2
  | .isotropic => 3

def basicReference : BasicNoise → Rat → List (Rat × Nat)
  | .bit, p => [(1 - p, 0), (p, 1)]
  | .phase, p => [(1 - p, 0), (p, 3)]
  | .independentXZ, p =>
    -- Joint Bernoulli outcomes: neither, X only, Z only, both.
    let q := 1 - p
    [(q * q, 0), (p * q, 1), (q * p, 3), (p * p, 2)]
  | .isotropic, p => [(1 - p, 0), (p / 3, 1), (p / 3, 2), (p / 3, 3)]

theorem source_basic_terms (k : BasicNoise) (p : Rat) :
    sourceBasic k.code p = basicReference k p := by
  cases k <;> simp [sourceBasic, basicReference, BasicNoise.code, Rat.pow_succ] <;> grind

-- For the finite decoded subset, do not run materialization on an invalid
-- arity or probability. Earlier resolver/decode failures remain separate.
theorem source_basic_admission (arity : Nat) (p : Rat) :
    sourceBasicAdmission arity p = none ↔ arity = 1 ∧ 0 ≤ p ∧ p ≤ 1 := by
  by_cases h : arity = 1 <;> simp [sourceBasicAdmission, h]

example (arity : Nat) (p : Rat) :
    sourceBasicAdmission arity p = none ↔ arity = 1 ∧ 0 ≤ p ∧ p ≤ 1 :=
  source_basic_admission arity p

-- Exact meaning of each selected Kraus slot, for arbitrary coordinates and
-- both conjugate tensor entries. Scale is a numerical primitive premise.
theorem source_basic_contraction {I R : Type} [CommSemiring R]
    (star : R → R) (mul : ∀ u v, star (u * v) = star u * star v)
    (coeff sqrt : Rat → R) (pauli : Nat → I → I → R)
    (k : BasicNoise) (p : Rat)
    (scale : ∀ w id, (w,id) ∈ basicReference k p → sqrt w * star (sqrt w) = coeff w)
    (r c r' c' : I) :
    (sourceBasic k.code p).map (fun (w,id) =>
      (sqrt w * pauli id r c) * star (sqrt w * pauli id r' c')) =
    (basicReference k p).map (fun (w,id) =>
      coeff w * (pauli id r c * star (pauli id r' c'))) := by
  rw [source_basic_terms]
  apply List.map_congr_left
  rintro ⟨w,id⟩ mem
  exact scaled_entry star mul _ _ _ _ (scale w id mem)

-- A reached adapter occurrence: the actual resolver and borrowed preflight
-- feed this ordered list. Preserve each original boundary/target in the
-- typed comparison instead of comparing unordered mixtures or total counts.
structure BasicOccurrence where
  boundary : Nat
  target : Nat
  family : BasicNoise
  probability : Rat

abbrev PreparedBasic := Nat × Nat × List (Rat × Nat)

def sourceBasicRows (rows : List BasicOccurrence) : List PreparedBasic :=
  rows.map fun a => (a.boundary, a.target, sourceBasic a.family.code a.probability)

theorem source_basic_delivery {E A : Type} (reached : Except E (List BasicOccurrence))
    (publish : List PreparedBasic → Except E A) :
    ((reached.map sourceBasicRows).bind publish) =
      (reached.bind fun rows => publish (rows.map fun a =>
        (a.boundary, a.target, basicReference a.family a.probability))) := by
  cases reached <;> simp [Except.map, Except.bind, sourceBasicRows, source_basic_terms]

-- The ordinary gate needs the same ordered rows all the way into either
-- consuming endpoint, or the identical prior error, never a fresh result.
example {E A : Type} (reached : Except E (List BasicOccurrence))
    (publish : List PreparedBasic → Except E A) :
    ((reached.map sourceBasicRows).bind publish) =
      (match reached with
      | .error e => .error e
      | .ok rows => publish (rows.map fun a =>
        (a.boundary, a.target, basicReference a.family a.probability))) := by
  cases reached with
  | error e => exact source_basic_delivery (.error e) publish
  | ok rows => exact source_basic_delivery (.ok rows) publish

-- Feed the actual prepared rows' two-sided Kraus contractions to the next
-- consumer. Neither an equal number of slots nor an equal total suffices.
-- External execution, layout and numerical primitives remain premises.
example {E A I R : Type} [CommSemiring R]
    (reached : Except E (List BasicOccurrence))
    (publish : List (Nat × Nat × List R) → Except E A)
    (star : R → R) (mul : ∀ u v, star (u * v) = star u * star v)
    (coeff sqrt : Rat → R) (pauli : Nat → Nat → Nat → I → I → R)
    (scale : ∀ rows, reached = .ok rows → ∀ a ∈ rows,
      ∀ w id, (w,id) ∈ basicReference a.family a.probability → sqrt w * star (sqrt w) = coeff w)
    (r c r' c' : I) :
    ((reached.map sourceBasicRows).bind fun rows => publish (rows.map
      fun (boundary, target, terms) =>
        (boundary, target, terms.map fun (w,id) =>
          (sqrt w * pauli boundary target id r c) * star (sqrt w * pauli boundary target id r' c')))) =
      (match reached with
      | .error e => .error e
      | .ok rows => publish (rows.map fun a =>
        (a.boundary, a.target, (basicReference a.family a.probability).map fun (w,id) =>
          coeff w * (pauli a.boundary a.target id r c * star (pauli a.boundary a.target id r' c'))))) := by
  cases reached with
  | error _ => rfl
  | ok rows =>
    simp only [Except.map, Except.bind, sourceBasicRows, List.map_map]
    apply congrArg publish
    apply List.map_congr_left
    intro a ha
    exact congrArg (fun entries => (a.boundary, a.target, entries))
      (source_basic_contraction star mul coeff sqrt (pauli a.boundary a.target)
        a.family a.probability (scale rows rfl a ha) r c r' c')


-- A consumer may observe a density component, Re Tr(Pρ), or an ideal
-- terminal key. The state action includes the actual eligible gate stages
-- at these boundaries. The existing composition law supplies the order
-- (first apply this row, then the rest), not a sum assembled by the adapter.
def basicPaths {S : Type} (act : Nat → Nat → Nat → S → S) :
    List PreparedBasic → List (Term S)
  | [] => [(1, id)]
  | (boundary, target, terms) :: rest =>
    path (terms.map fun (w, p) => (w, act boundary target p)) (basicPaths act rest)

def basicExpected {S : Type} (act : Nat → Nat → Nat → S → S) (observe : S → Rat) :
    List BasicOccurrence → S → Rat
  | [] => observe
  | a :: rest =>
    expect ((basicReference a.family a.probability).map
      fun (w, p) => (w, act a.boundary a.target p)) (basicExpected act observe rest)

theorem source_basic_observation {S : Type} (act : Nat → Nat → Nat → S → S)
    (observe : S → Rat) (rows : List BasicOccurrence) (s : S) :
    expect (basicPaths act (sourceBasicRows rows)) observe s =
      basicExpected act observe rows s := by
  induction rows generalizing s with
  | nil => simp [basicPaths, sourceBasicRows, basicExpected, expect, Rat.one_mul, Rat.add_zero]
  | cons a rest ih =>
    simp only [sourceBasicRows, List.map_cons, basicPaths, basicExpected]
    rw [composed_expectation, source_basic_terms]
    have tail := funext ih
    simp only [sourceBasicRows] at tail
    rw [tail]

-- The source-linked public equation must consume the general observation law
-- on the same original admitted rows, or return the original prep refusal.
example {E S : Type} (reached : Except E (List BasicOccurrence))
    (act : Nat → Nat → Nat → S → S) (observe : S → Rat) (s : S) :
    (reached.map fun rows => expect (basicPaths act (sourceBasicRows rows)) observe s) =
      (match reached with
      | .error e => .error e
      | .ok rows => .ok (basicExpected act observe rows s)) := by
  cases reached with
  | error _ => rfl
  | ok rows => exact congrArg Except.ok (source_basic_observation act observe rows s)

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``source_basic_terms, ``source_basic_admission,
      ``source_basic_contraction, ``source_basic_delivery, ``source_basic_observation] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    if !extra.isEmpty then
      Lean.throwError m!"{name}: unexpected axioms {extra.toList}"

end MixedUnitary
