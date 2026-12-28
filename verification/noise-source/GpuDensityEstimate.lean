import ActualGpuEstimate

namespace GpuDensityEstimate
open DensityFactory GpuDensityObservable ActualGpuEstimate

abbrev Matrix := Nat → Nat → C

-- Independent basis actions for the admitted nonidentity Pauli words.
structure Basis (T : Type) where
  n : Nat
  target : T → Nat → Nat
  phase : T → Nat → C
  valid : ∀ t i, i < 2^n → target t i < 2^n

def trace (b : Basis T) (ρ : Matrix) (t : Option T) : Rat :=
  rawTrace (2^b.n) ρ (t.elim id b.target) (t.elim (fun _ => (1,0)) b.phase)

def expected (b : Basis T) (ρ : Matrix) (ts : Terms T) : C :=
  (ts.map fun p => scale p.2 (trace b ρ p.1)).sum

private theorem sum_eq (b : Basis T) (ρ : Matrix) (ts : Terms T) (a : C) :
    ts.foldl (fun acc (t,w) => addC acc (scale w
      (t.elim (trace b ρ none) (fun x => trace b ρ (some x))))) a =
      a + expected b ρ ts := by
  induction ts generalizing a with
  | nil => simp [expected]
  | cons p ps ih =>
    obtain ⟨t,w⟩ := p
    rw [List.foldl_cons, ih]
    cases t <;> simp [expected, Option.elim, ← add_assoc] <;> rfl

-- Each lane supplies its own reached failures (including allocation, masks,
-- launches, checked size/decode and the public translation of native errors).
structure Effects (T H N : Type) where
  allocate : Matrix → Nat → Except N H
  launch : Matrix → H → Option T × Nat → Except N Unit
  fence : H → Except N Unit
  -- Logical contents accompanying the handle, not extra runtime arguments.
  read : Matrix → H → List (Option T × Nat) → Nat → Except N (List (Rat × Bool))
  leaf : Matrix → Option T → Nat → Rat
  finite : Matrix → Option T → Bool

def stages (e : Effects T H N) (ρ : Matrix) (count : Nat)
    (plan : List (Option T × Nat)) : Except N (List (Rat × Bool)) := do
  let h ← e.allocate ρ (count+1)
  let _ ← plan.mapM (e.launch ρ h)
  e.fence h
  e.read ρ h plan (count+1)

-- Independent leftmost refusal among observed operations. Later failures
-- cannot replace it, even if the foreign model supplies several.
def observed (e : Effects T H N) (ρ : Matrix) (count : Nat)
    (plan : List (Option T × Nat)) : Except N (List (Rat × Bool)) :=
  match e.allocate ρ (count+1) with
  | .error n => .error n
  | .ok h =>
    let last := match e.fence h with
      | .error n => Except.error n
      | .ok _ => e.read ρ h plan (count+1)
    plan.foldr (fun p later => match e.launch ρ h p with
      | .error n => .error n
      | .ok _ => later) last

private theorem first (e : Effects T H N) (ρ : Matrix) (count : Nat)
    (plan : List (Option T × Nat)) : observed e ρ count plan = stages e ρ count plan := by
  unfold observed stages
  cases a : e.allocate ρ (count+1) with
  | error n => rfl
  | ok h =>
    simp only [Bind.bind, Except.bind]
    generalize e.read ρ h plan (count+1) = result
    induction plan with
    | nil => cases e.fence h <;> rfl
    | cons p ps ih =>
      rw [List.foldr_cons, List.mapM_cons]
      cases e.launch ρ h p with
      | error n => rfl
      | ok u =>
        simp only [Bind.bind, Except.bind] at ih ⊢
        rw [ih]
        cases ps.mapM (e.launch ρ h) <;> rfl

-- Foreign success preserves the scalar writes in the fenced allocation.
-- The finite bit is observed independently of the ideal arithmetic shadow.
def cell (b : Basis T) (e : Effects T H N) (ρ : Matrix) (t : Option T) : Rat × Bool :=
  (exactReduce b.n (e.leaf ρ t), e.finite ρ t)

inductive Fault (N : Type) where
  | native (failure : N)
  | traceNonfinite | pauliNonfinite
  | malformed

def unpack (lane : Lane) (count : Nat) (xs : List (Rat × Bool)) : Except (Fault N) Frame := do
  let some (tr, rest) := ActualGpuEstimate.split lane count xs | .error .malformed
  if guards lane && !tr.2 then .error .traceNonfinite
  if guards lane && rest.any (fun v => !v.2) then .error .pauliNonfinite
  return ⟨none, rest.map Prod.fst, tr.1⟩

def finish (lane : Lane) (e : Effects T H N) (ρ : Matrix)
    (terms : List T) : Except (Fault N) Frame := do
  let plan := writes terms
  let xs ← (stages e ρ terms.length plan).mapError Fault.native
  unpack lane terms.length xs

theorem dense (ts : List T) :
    writes ts = (none :: ts.map some).zipIdx := by
  rw [writes, List.zipIdx_cons', List.zipIdx_map, List.map_map]
  rfl

-- Only a successful transfer is constrained. Each launch owns its addressed
-- slot. Neither the host split nor the order of the returned values is assumed.
def Transfer (b : Basis T) (e : Effects T H N) : Prop :=
  ∀ ρ (terms : List T) xs, stages e ρ terms.length (writes terms) = .ok xs →
    xs.length = terms.length + 1 ∧
    ∀ t j, (t,j) ∈ writes terms → xs[j]? = some (cell b e ρ t)

private theorem read_slots (b : Basis T) (e : Effects T H N) (transfer : Transfer b e)
    (ρ : Matrix) (terms : List T) (xs : List (Rat × Bool))
    (ok : stages e ρ terms.length (none :: terms.map some).zipIdx = .ok xs) :
    xs = (none :: terms.map some).map (cell b e ρ) := by
  simp only [Transfer, dense] at transfer
  obtain ⟨size, stored⟩ := transfer ρ terms xs ok
  apply List.ext_getElem?
  intro j
  rw [List.getElem?_map]
  cases h : (none :: terms.map some)[j]? with
  | some t => exact stored t j (List.mk_mem_zipIdx_iff_getElem?.mpr h)
  | none =>
    have bound := List.getElem?_eq_none_iff.mp h
    simp only [List.length_cons, List.length_map] at bound
    exact List.getElem?_eq_none (by rw [size]; exact bound)

def weight (bad : E) (ts : Terms T) (tr : Rat) (xs : List Rat) : Except E C :=
  (combine tr (0,0) ts xs).elim (.error bad) Except.ok

-- The prepared request is the one supplied by DensityFactory.same_call.
-- Only the two configured f32 executors are in scope.
def publicRun (lane : Lane) (e : Effects T H N)
    (r : Request Ckt X P T) (state : S) (rows : List (Placement K)) (limit : Option Nat)
    (metal cuda : NativeRequest Ckt S K T → Except N Matrix)
    (translate : Fault N → E) : Except E Public := do
  let req := native r state rows limit
  let result ← (nativeFrame r.device req (fun _ => .error .malformed)
    (fun q => (metal q).mapError Fault.native) (fun q => (cuda q).mapError Fault.native)
    (fun q ρ => finish lane e ρ q.terms)).mapError translate
  let bad := translate .malformed
  deliver r 0 result bad (fun _ _ _ => .error bad) (weight bad) (fun _ _ => .error bad)

-- First reached failure in launch order, then fence, then checked read.
-- No Metal finite refusal. Exact publication assumes representable arithmetic.
def contract (lane : Lane) (b : Basis T) (e : Effects T H N) (ts : Terms T)
    (translate : Fault N → E) (committed : Except N Matrix) : Except E Public :=
  match committed with
  | .error n => .error (translate (.native n))
  | .ok ρ =>
    let terms := askTerms ts
    match observed e ρ terms.length (none :: terms.map some).zipIdx with
    | .error n => .error (translate (.native n))
    | .ok _ =>
      let value := Except.ok (Public.estimate (expected b ρ ts) 0)
      match lane with
      | .metal => value
      | .cuda =>
        if !e.finite ρ none then .error (translate .traceNonfinite)
        else if terms.any (fun t => !e.finite ρ (some t)) then .error (translate .pauliNonfinite)
        else value

theorem public_estimate (lane : Lane) (b : Basis T) (e : Effects T H N)
    (r : Request Ckt X P T) (state : S) (rows : List (Placement K)) (limit : Option Nat)
    (metal cuda : NativeRequest Ckt S K T → Except N Matrix) (translate : Fault N → E)
    (deviceEq : r.device = device lane) (mode : r.mode = .estimate) (precision : r.precision = .f32)
    (transfer : Transfer b e)
    (contributes : ∀ ρ t i, i < 2^b.n →
      e.leaf ρ t i = realProduct (t.elim (fun _ => (1,0)) b.phase i)
        (ρ i (t.elim id b.target i))) :
    publicRun lane e r state rows limit metal cuda translate =
      contract lane b e r.terms translate
        ((match lane with | .metal => metal | .cuda => cuda)
          ⟨r.circuit, .f32, state, rows, false, askTerms r.terms, limit⟩) := by
  have reduce (ρ : Matrix) (t : Option T) :
      exactReduce b.n (e.leaf ρ t) = trace b ρ t := by
    apply linked_trace _ _ _ _ _ _ (contributes ρ t)
    cases t with
    | none => exact fun _ h => h
    | some x => exact b.valid x
  have consume (ρ : Matrix) :
      weight (translate .malformed) r.terms (trace b ρ none)
        ((askTerms r.terms).map (fun t => trace b ρ (some t))) =
          .ok (expected b ρ r.terms) := by
    unfold weight
    rw [exact_weighted_readback, sum_eq]
    change (some (0 + expected b ρ r.terms)).elim (.error (translate .malformed)) Except.ok = _
    rw [zero_add]
    rfl
  let q : NativeRequest Ckt S K T :=
    ⟨r.circuit, .f32, state, rows, false, askTerms r.terms, limit⟩
  have request : native r state rows limit = q := by
    simp [native, q, precision, mode, wantsDiagonal, ActualDensityFactory.estimateDiagonal]
  unfold publicRun
  rw [request, deviceEq]
  generalize chosenRun : (match lane with | .metal => metal | .cuda => cuda) q = outcome
  have dispatch : choose (device lane) (fun _ => .error (.malformed : Fault N))
      (fun x => (metal x).mapError Fault.native) (fun x => (cuda x).mapError Fault.native) q =
      outcome.mapError Fault.native := by
    rw [← chosenRun]
    cases lane <;> rfl
  unfold nativeFrame
  dsimp only
  rw [dispatch]
  cases outcome with
  | error n => rfl
  | ok ρ =>
    cases h : stages e ρ (askTerms r.terms).length (none :: (askTerms r.terms).map some).zipIdx with
    | error n => simp [-List.zipIdx_cons, contract, first, finish, dense, q, h, Except.mapError, Except.bind, Bind.bind]
    | ok xs =>
      have read := read_slots b e transfer ρ (askTerms r.terms) xs h
      cases lane <;>
        simp [-List.zipIdx_cons, contract, first, finish, dense, q, h, read, unpack, cell, reduce,
          ActualGpuEstimate.split, guards, deliver, mode, List.any_map, Function.comp_def,
          Except.mapError, Except.bind, Bind.bind, pure, Except.pure, consume]
      by_cases badTrace : e.finite ρ none = false <;>
        by_cases badTerm : ∃ t ∈ askTerms r.terms, e.finite ρ (some t) = false <;>
        simp [badTrace, badTerm, consume]

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let extra := (← Lean.collectAxioms ``public_estimate).filter (!allowed.contains ·)
  if !extra.isEmpty then Lean.throwError m!"public_estimate: unexpected axioms {extra.toList}"

#print axioms public_estimate
end GpuDensityEstimate
