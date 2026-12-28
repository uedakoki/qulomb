/- Both observables belong to an already-published host snapshot. No norm
   validation or QURI re-entry normalization is performed here. -/
namespace PublicHostNumbers
open HostStateNumbers

abbrev Amplitudes := List (Rat × Rat)

def born (zs : Amplitudes) : List Rat := zs.map ScalarAngle.normSquared

-- Assume exact representation of stored components (including f32 widening)
-- and a supplied rounding operation for each finite f64 primitive.
def roundedNorm (rn : Rat → Rat) (zs : Amplitudes) : Rat :=
  let terms := zs.map fun (re, im) => rn (rn (re * re) + rn (im * im))
  let mag := fun n : Rat => if n < 0 then -n else n
  rn (mass (terms.foldl (fun s x => step rn s (decide (mag s.1 >= mag x), x)) (0, 0)))

theorem rounded_norm (rn : Rat → Rat) (zs : Amplitudes) :
    sourcePublicNorm rn zs = roundedNorm rn zs := by
  simp only [roundedNorm, List.foldl_map]
  rfl

private theorem identity_probability (z : Rat × Rat) :
    sourceProbability id z = ScalarAngle.normSquared z := rfl

private theorem probability_order (f64 : Bool) (rn : Rat → Rat) (zs : Amplitudes) :
    sourcePublicProbability f64 rn zs = zs.map (sourceProbability rn) := by
  cases f64 <;> rfl

private theorem exact_fold (zs : Amplitudes) (state : Rat × Rat) :
    mass (zs.foldl (fun s z =>
      sourceNormStep id s
        (decide ((if s.1 < 0 then -s.1 else s.1) >=
          (if sourceProbability id z < 0 then -(sourceProbability id z) else sourceProbability id z)))
        (sourceProbability id z)) state) = mass state + (born zs).sum := by
  induction zs generalizing state with
  | nil => simp [born, Rat.add_zero]
  | cons z tail ih =>
    simp only [List.foldl_cons, ih, born, List.map_cons, List.sum_cons]
    rw [← identity_probability]
    unfold sourceNormStep mass
    simp only [id_eq]
    split <;> grind

theorem exact_observations (f64 : Bool) (zs : Amplitudes) :
    sourcePublicProbability f64 id zs = born zs ∧ sourcePublicNorm id zs = (born zs).sum := by
  constructor
  · simp [probability_order, identity_probability, born]
  · unfold sourcePublicNorm
    change mass _ = _
    rw [exact_fold]
    simp [mass, Rat.zero_add]

structure ArrayReceipt where
  allocation : Nat
  f64 : Bool
  values : List Rat

-- Model only successful foreign conversions: transfer of the exact Vec
-- contents and of a fresh backing allocation, not equality of PyObject IDs
-- or anything about failure types. IDs name disjoint storage regions.
abbrev Convert (E : Type) := List Nat → Bool → List Rat → Except E ArrayReceipt

def delivers (convert : Convert E) : Prop :=
  ∀ reserved f64 values receipt, convert reserved f64 values = .ok receipt →
    receipt.allocation ∉ reserved ∧ receipt.f64 = f64 ∧ receipt.values = values

def probabilities (storage : Nat → Amplitudes) (owner : Nat) (f64 : Bool) (rn : Rat → Rat)
    (convert : Convert E) (reserved : List Nat) : Except E ArrayReceipt :=
  convert (owner :: reserved) f64 (sourcePublicProbability f64 rn (storage owner))

def norm (storage : Nat → Amplitudes) (owner : Nat) (round64 : Rat → Rat) : Rat :=
  sourcePublicNorm round64 (storage owner)

-- The whole result, including any reached conversion error, is forwarded.
-- Neither the native scalar nor the public float cast has a typed error arm.
theorem conversion_result (storage : Nat → Amplitudes) (owner : Nat) (snapshot : Amplitudes)
    (same : storage owner = snapshot) (f64 : Bool) (rn : Rat → Rat)
    (convert : Convert E) (live : List Nat) :
    probabilities storage owner f64 rn convert live =
      convert (owner :: live) f64 (snapshot.map (sourceProbability rn)) := by
  rw [probabilities, same, probability_order]

-- One write to a returned backing allocation. Its locality is the explicitly
-- assumed storage/NumPy boundary, not a claim proved about the foreign ABI.
def edit (before : Nat → A) (allocation : Nat) (value : A) : Nat → A :=
  fun address => if address = allocation then value else before address

theorem published_observations (prior : PublicationLeases.Ledger Amplitudes)
    (old : Nat → Option Nat) (token owner n : Nat) (snapshot : Amplitudes)
    (storage : Nat → Amplitudes) (next : PublicationLeases.Ledger Amplitudes)
    (owners : Nat → Option Nat)
    (publication : NativeReturn.owned prior old token storage owner snapshot next owners)
    (shape : snapshot.length = 2^n) (f64 : Bool) (rn round64 : Rat → Rat)
    (convert : Convert E) (foreignContract : delivers convert) (live : List Nat)
    (first second : ArrayReceipt)
    (a : probabilities storage owner f64 rn convert live = .ok first)
    (b : probabilities storage owner f64 rn convert (first.allocation :: live) = .ok second) :
    owners owner = some prior.published.length ∧
    first.f64 = f64 ∧ second.f64 = f64 ∧ first.values.length = 2^n ∧
    (∀ i : Nat, first.values[i]? = snapshot[i]?.map (sourceProbability rn)) ∧
    second.values = first.values ∧ norm storage owner round64 = roundedNorm round64 snapshot ∧
    (∀ replacement, edit storage first.allocation replacement owner = snapshot ∧
      norm (edit storage first.allocation replacement) owner round64 = norm storage owner round64 ∧
      ∀ reservations, probabilities (edit storage first.allocation replacement) owner f64 rn
        convert reservations = probabilities storage owner f64 rn convert reservations) ∧
    (∀ replacement, edit storage second.allocation replacement owner = snapshot) ∧
    (∀ (read : Nat → List Rat) newValues,
      edit read second.allocation newValues first.allocation = read first.allocation) ∧
    (∀ (read : Nat → List Rat) newValues,
      edit read first.allocation newValues second.allocation = read second.allocation) ∧
    -- All earlier live backing regions, irrespective of contents or precision.
    (∀ older ∈ live, first.allocation ≠ older ∧ second.allocation ≠ older ∧
      ∀ (read : Nat → List Rat) oldWrite newWrite,
        edit (edit read first.allocation oldWrite) second.allocation newWrite older = read older) := by
  obtain ⟨same, generation, _⟩ := publication
  obtain ⟨firstFresh, firstDtype, firstValues⟩ := foreignContract _ _ _ _ a
  obtain ⟨secondFresh, secondDtype, secondValues⟩ := foreignContract _ _ _ _ b
  simp only [List.mem_cons, not_or] at firstFresh secondFresh
  have freeOwner : owner ≠ first.allocation := Ne.symm firstFresh.1
  have siblings : second.allocation ≠ first.allocation := secondFresh.2.1
  rw [same, probability_order] at firstValues secondValues
  refine ⟨generation, firstDtype, secondDtype, ?_, ?_, secondValues.trans firstValues.symm,
    by rw [norm, same, rounded_norm], ?_, ?_, ?_, ?_, ?_⟩
  · simp [firstValues, shape]
  · intro i
    simp [firstValues]
  · intro replacement
    simp [edit, freeOwner, same, norm, probabilities]
  · intro replacement
    simp [edit, Ne.symm secondFresh.1, same]
  · intro read value
    simp [edit, Ne.symm siblings]
  · intro read value
    simp [edit, siblings]
  · intro older held
    have neFirst : first.allocation ≠ older := fun eq => firstFresh.2 (eq ▸ held)
    have neSecond : second.allocation ≠ older := fun eq => secondFresh.2.2 (eq ▸ held)
    refine ⟨neFirst, neSecond, fun read a b => ?_⟩
    simp [edit, Ne.symm neFirst, Ne.symm neSecond]

-- Consume the handoff in the same gate: observed Python array values and
-- scalar law are conclusions about the successfully published receiver.
theorem public_exact_success (prior : PublicationLeases.Ledger Amplitudes)
    (old : Nat → Option Nat) (token owner n : Nat) (snapshot : Amplitudes)
    (storage : Nat → Amplitudes) (next : PublicationLeases.Ledger Amplitudes)
    (owners : Nat → Option Nat)
    (publication : NativeReturn.owned prior old token storage owner snapshot next owners)
    (shape : snapshot.length = 2^n) (f64 : Bool)
    (convert : Convert E) (foreignContract : delivers convert) (live : List Nat)
    (first second : ArrayReceipt)
    (a : probabilities storage owner f64 id convert live = .ok first)
    (b : probabilities storage owner f64 id convert (first.allocation :: live) = .ok second) :
    first.values = born snapshot ∧ second.values = born snapshot ∧
    norm storage owner id = (born snapshot).sum ∧
    (∀ replacement, norm (edit storage first.allocation replacement) owner id =
      (born snapshot).sum) ∧
    (∀ read value, edit read first.allocation value second.allocation = (read : Nat → List Rat) second.allocation) ∧
    (∀ older ∈ live, ∀ (read : Nat → List Rat) a b,
      edit (edit read first.allocation a) second.allocation b older = read older) := by
  obtain ⟨_, _, _, _, _, sameValues, scalar, stable, _, _, sibling, earlier⟩ :=
    published_observations prior old token owner n snapshot storage next owners publication shape
      f64 id id convert foreignContract live first second a b
  have exact := exact_observations f64 snapshot
  rw [← rounded_norm] at scalar
  have arr := (foreignContract _ _ _ _ a).2.2
  rw [publication.1, exact.1] at arr
  exact ⟨arr, sameValues.trans arr, scalar.trans exact.2,
    fun replacement => (stable replacement).2.1.trans (scalar.trans exact.2), sibling,
    fun older held => (earlier older held).2.2⟩

-- Deliberately requires the independently computed basis values from the
-- ordinary extracted functions, not just shape, energy or #print axioms.
private def asymmetric : Amplitudes :=
  [(1/8,1/8),(2/8,2/8),(3/8,3/8),(6/8,0)]

example (f64 : Bool) :
    sourcePublicProbability f64 id asymmetric = [2/64, 8/64, 18/64, 36/64] ∧
    sourcePublicNorm id asymmetric = 1 := by
  obtain ⟨p, m⟩ := exact_observations f64 asymmetric
  rw [p, m]
  decide +kernel

-- Three quarter-ulp terms individually disappear when added to 1.
-- Only these two inexact sums need rounding on this binary64 trace.
private def quarterUlpRound (x : Rat) : Rat :=
  if x = 1 + 1/2^54 then 1 else if x = 1 + 3/2^54 then 1 + 1/2^52 else x

example : sourcePublicNorm quarterUlpRound
    [(1,0), (0,1/2^27), (1/2^27,0), (0,1/2^27)] = 1 + 1/2^52 := by
  decide +kernel

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``conversion_result, ``published_observations, ``public_exact_success] do
    let names ← Lean.collectAxioms name
    unless names.all allowed.contains do
      Lean.throwError m!"unexpected axiom in public host observations: {name}, {names.toList}"
    Lean.logInfo m!"public host observations: axiom allowlist checked {name}, {names.toList}"
end PublicHostNumbers
