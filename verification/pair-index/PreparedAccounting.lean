namespace PreparedAccounting

inductive Precision where
  | f32 | f64

def Precision.bytes : Precision → Nat
  | .f32 => 4
  | .f64 => 8

@[simp] theorem bytes_f32 : Precision.f32.bytes = 4 := rfl
@[simp] theorem bytes_f64 : Precision.f64.bytes = 8 := rfl

structure Counters where
  estimate : Nat
  actual : Nat

structure Attempt where
  values : Nat
  backendOK : Bool

/-- An unsuccessful preflight or backend callback leaves both counters alone.
    The trace reports how many result values were actually charged. -/
def step (limit : Nat) (c : Counters) (op : Attempt) (precision : Precision := .f32) : Counters × Nat :=
  let charge := precision.bytes * op.values
  if op.backendOK = true ∧ charge ≤ limit ∧
      c.estimate + charge ≤ limit ∧ c.actual + charge ≤ limit then
    (⟨c.estimate + charge, c.actual + charge⟩, op.values)
  else (c, 0)

theorem success_charge (precision : Precision) (limit : Nat) (c : Counters) (count : Nat)
    (fits : c.estimate + precision.bytes * count ≤ limit ∧
      c.actual + precision.bytes * count ≤ limit) :
    step limit c ⟨count, true⟩ precision =
      (⟨c.estimate + precision.bytes * count, c.actual + precision.bytes * count⟩, count) := by
  have size : precision.bytes * count ≤ limit := by omega
  simp [step, size, fits]

theorem overflow_does_not_charge (precision : Precision) (limit : Nat) (c : Counters) (op : Attempt)
    (overflow : limit < precision.bytes * op.values ∨
      limit < c.estimate + precision.bytes * op.values ∨
      limit < c.actual + precision.bytes * op.values) :
    step limit c op precision = (c, 0) := by
  unfold step
  dsimp only
  split
  · omega
  · rfl

theorem f32_five_values : step 40 ⟨0, 0⟩ ⟨5, true⟩ .f32 = (⟨20, 20⟩, 5) := rfl
theorem f64_five_values : step 40 ⟨0, 0⟩ ⟨5, true⟩ .f64 = (⟨40, 40⟩, 5) := rfl

theorem step_charges_only_results (precision : Precision) (limit : Nat) (c : Counters) (op : Attempt) :
    (step limit c op precision).1.estimate = c.estimate + precision.bytes * (step limit c op precision).2 ∧
    (step limit c op precision).1.actual = c.actual + precision.bytes * (step limit c op precision).2 := by
  by_cases h : op.backendOK = true ∧ precision.bytes * op.values ≤ limit ∧
      c.estimate + precision.bytes * op.values ≤ limit ∧ c.actual + precision.bytes * op.values ≤ limit <;> simp [step, h]

theorem failed_backend_does_not_charge (precision : Precision) (limit : Nat) (c : Counters) (count : Nat) :
    step limit c ⟨count, false⟩ precision = (c, 0) := by
  simp [step]

def replay (precision : Precision) (limit : Nat) (c : Counters) : List Attempt → Counters × Nat
  | [] => (c, 0)
  | op :: rest =>
    let (next, first) := step limit c op precision
    let (last, later) := replay precision limit next rest
    (last, first + later)

theorem prefix_charges_only_results (precision : Precision) (limit : Nat) (c : Counters) (steps : List Attempt) :
    (replay precision limit c steps).1.estimate = c.estimate + precision.bytes * (replay precision limit c steps).2 ∧
    (replay precision limit c steps).1.actual = c.actual + precision.bytes * (replay precision limit c steps).2 := by
  induction steps generalizing c with
  | nil => simp [replay]
  | cons op rest ih =>
    obtain ⟨he, ha⟩ := step_charges_only_results precision limit c op
    obtain ⟨he', ha'⟩ := ih (step limit c op precision).1
    change
      (replay precision limit (step limit c op precision).1 rest).1.estimate =
        c.estimate + precision.bytes * ((step limit c op precision).2 + (replay precision limit (step limit c op precision).1 rest).2) ∧
      (replay precision limit (step limit c op precision).1 rest).1.actual =
        c.actual + precision.bytes * ((step limit c op precision).2 + (replay precision limit (step limit c op precision).1 rest).2)
    simp only [Nat.mul_add, Nat.add_assoc, he, ha, he', ha', and_self]


/-- This is the common Rust owner: detach both ownership slots before
    reporting release, not a model of a driver's buffer destructor. -/
structure Owner where
  host : Bool
  backend : Bool
  counters : Counters

def Owner.live (s : Owner) : Bool := s.host && s.backend

def noReadback (s : Owner) (synchronized : Bool) : Owner × Bool :=
  (s, s.live && synchronized)

def dispose (s : Owner) (release : Bool) : Owner × Bool :=
  ({ s with host := false, backend := false }, !s.backend || release)

def reduce (limit : Nat) (s : Owner) (inputOK : Bool) (op : Attempt)
    (precision : Precision := .f32) : Owner × Nat :=
  if s.live && inputOK then
    let (c, charged) := step limit s.counters op precision
    ({ s with counters := c }, charged)
  else (s, 0)

theorem rejected_reduction_does_not_charge (precision : Precision) (limit : Nat) (s : Owner) (op : Attempt) :
    reduce limit s false op precision = (s, 0) := by simp [reduce]

theorem unsuccessful_native_reduction_does_not_charge (precision : Precision)
    (limit : Nat) (s : Owner) (inputOK : Bool) (count : Nat) :
    reduce limit s inputOK ⟨count, false⟩ precision = (s, 0) := by
  cases s
  simp [reduce, failed_backend_does_not_charge]

theorem sync_does_not_charge (s : Owner) (synchronized : Bool) :
    (noReadback s synchronized).1 = s := rfl

theorem dispose_closes_even_on_failure (s : Owner) (release retried : Bool) :
    let closed := (dispose s release).1
    closed.live = false ∧ closed.counters = s.counters ∧ dispose closed retried = (closed, true) :=
  by simp [dispose, Owner.live]

#print axioms PreparedAccounting.prefix_charges_only_results

end PreparedAccounting
