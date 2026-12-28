namespace EstimatorHelpers

def compatible (m n : Nat) : Prop :=
  0 < m ∧ 0 < n ∧ (m = 1 ∨ n = 1 ∨ m = n)

def expectedAt {α : Type u} {β : Type v} (os : List α) (ss : List β) (i : Nat) : Option (α × β) :=
  if i < max os.length ss.length then
    match os[if os.length = 1 then 0 else i]?, ss[if ss.length = 1 then 0 else i]? with
    | some o, some s => some (o, s)
    | _, _ => none
  else none

private theorem firstRepeated_length (xs : List α) (h : 0 < xs.length) (n : Nat) :
    (firstRepeated xs n).length = n := by
  cases xs <;> simp_all [firstRepeated]

private theorem firstRepeated_index (xs : List α) (n i : Nat) :
    (firstRepeated xs n)[i]? = if i < n then xs[0]? else none := by
  cases xs <;> simp [firstRepeated, List.getElem?_replicate]

theorem rejection_order (os : List α) (ss : List β) :
    (sourcePairs os ss = .error .noOperator ↔ os.length = 0) ∧
    (sourcePairs os ss = .error .noState ↔ 0 < os.length ∧ ss.length = 0) ∧
    (sourcePairs os ss = .error .incompatible ↔
      1 < os.length ∧ 1 < ss.length ∧ os.length ≠ ss.length) := by
  by_cases m : os.length = 0 <;> by_cases n : ss.length = 0 <;>
    by_cases k : 1 < os.length ∧ 1 < ss.length ∧ os.length ≠ ss.length <;>
    simp [sourcePairs, m, n, k] <;> omega

theorem paired_positions (os : List α) (ss : List β)
    (valid : compatible os.length ss.length) :
    ∃ jobs, sourcePairs os ss = .ok jobs ∧ jobs.length = max os.length ss.length ∧
      ∀ i, jobs[i]? = expectedAt os ss i := by
  have ⟨hm, hn, h⟩ := valid
  have hnf : ¬ (1 < os.length ∧ 1 < ss.length ∧ os.length ≠ ss.length) := by omega
  simp only [sourcePairs, Nat.ne_of_gt hm, Nat.ne_of_gt hn, hnf, ite_false, Except.ok.injEq]
  let left := if os.length = 1 then firstRepeated os ss.length else os
  let right := if ss.length = 1 then firstRepeated ss os.length else ss
  have ll : left.length = max os.length ss.length := by
    unfold left
    split
    · rw [firstRepeated_length os hm]; omega
    · omega
  have lr : right.length = max os.length ss.length := by
    unfold right
    split
    · rw [firstRepeated_length ss hn]; omega
    · omega
  refine ⟨left.zipWith Prod.mk right, rfl, ?_, ?_⟩
  · simp [List.length_zipWith, ll, lr]
  · intro i
    by_cases hi : i < max os.length ss.length
    · have li : left[i]? = os[if os.length = 1 then 0 else i]? := by
        unfold left
        split
        · rw [firstRepeated_index]
          simp [show i < ss.length by omega, *]
        · simp [*]
      have ri : right[i]? = ss[if ss.length = 1 then 0 else i]? := by
        unfold right
        split
        · rw [firstRepeated_index]
          simp [show i < os.length by omega, *]
        · simp [*]
      rw [List.getElem?_zipWith, li, ri]
      simp only [expectedAt, hi, ite_true]
      rfl
    · simp [expectedAt, hi, List.length_zipWith, ll, lr]

theorem mapM_first_error (f : A → Except E B) (priorJobs future : List A) (bad : A)
    (done : priorJobs.mapM f = .ok prior) (failed : f bad = .error e) :
    (priorJobs ++ bad :: future).mapM f = .error e := by
  rw [List.mapM_append, done, List.mapM_cons, failed]
  rfl

theorem eager_success (bind : P → S) (estimate : S → R) (ps : List P)
    (admitted : ps ≠ []) (noState : E) :
    afterBinding noState (fun p => .ok (bind p)) (fun s => .ok (estimate s)) ps =
      .ok (ps.map (estimate ∘ bind)) := by
  change (do
    let states ← ps.mapM (m := Except E) (fun p => pure (bind p))
    if states.isEmpty then .error noState else states.mapM (fun s => pure (estimate s))) = _
  rw [List.mapM_pure]
  change (if (ps.map bind).isEmpty then .error noState
    else List.mapM (m := Except E) (fun s => pure (estimate s)) (ps.map bind)) = _
  simp only [List.isEmpty_map, List.isEmpty_eq_false_iff.mpr admitted, Bool.false_eq_true,
    ite_false, List.mapM_map]
  exact List.mapM_pure

theorem eager_empty (noState : E) (bind : P → Except E S) (estimate : S → Except E R) :
    afterBinding noState bind estimate [] = .error noState := by rfl

theorem eager_error (noState : E) (bind : P → Except E S) (estimate : S → Except E R)
    (ps : List P) (failed : ps.mapM bind = .error e) :
    afterBinding noState bind estimate ps = .error e := by
  simp only [afterBinding, failed]
  rfl

-- A single Pauli-generator rotation gives a constant plus a first
-- harmonic in its own raw gate angle; c,s mean cosine and sine at that
-- angle. The same identities apply to either complex component separately.
def harmonic (a b bias c s : Rat) : Rat := a*c + b*s + bias

theorem gate_shift (a b bias c s : Rat) :
    (harmonic a b bias (-s) c - harmonic a b bias s (-c)) / 2 =
      -a*s + b*c := by
  unfold harmonic
  grind

theorem second_gate_shift (a b bias c s : Rat) :
    (harmonic a b bias (-c) (-s) - 2 * harmonic a b bias c s +
      harmonic a b bias (-c) (-s)) / 4 = -a*c - b*s := by
  unfold harmonic
  grind

def quarter (gate : Nat) (k : Int) (angles : Nat → Int) : Nat → Int :=
  fun i => angles i + if i = gate then k else 0

theorem quarter_commute (i j : Nat) (a b : Int) (angles : Nat → Int) :
    quarter i a (quarter j b angles) = quarter j b (quarter i a angles) := by
  funext p
  simp only [quarter]
  omega

def shift (value : (Nat → Int) → Rat) (gate : Nat) (angles : Nat → Int) : Rat :=
  (value (quarter gate 1 angles) - value (quarter gate (-1) angles)) / 2

theorem mixed_gate_shift (value : (Nat → Int) → Rat) (i j : Nat) (angles : Nat → Int) :
    shift (shift value i) j angles = shift (shift value j) i angles := by
  simp only [shift]
  rw [quarter_commute i j 1 1 angles, quarter_commute i j (-1) 1 angles,
    quarter_commute i j 1 (-1) angles, quarter_commute i j (-1) (-1) angles]
  grind

end EstimatorHelpers
