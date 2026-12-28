namespace CentralGradient
open EstimatorBatch EstimatorHelpers PreparedOwnership
open WeightedReduction (C)

variable {E : Type} {w : World} {n : Nat}

abbrev Point := Nat → Rat

def requests (x : Point) (δ : Rat) (axes : List Nat) : List Point :=
  axes.flatMap fun i =>
    [fun j => if j = i then x i + δ / 2 else x j,
     fun j => if j = i then x i - δ / 2 else x j]

private theorem endpoints (x : Point) (δ : Rat) (axes : List Nat) (i k : Nat)
    (atAxis : axes[i]? = some k) :
    (requests x δ axes)[2*i]? = some (fun j => x j + if j = k then δ/2 else 0) ∧
    (requests x δ axes)[2*i+1]? = some (fun j => x j - if j = k then δ/2 else 0) := by
  induction axes generalizing i with
  | nil => simp at atAxis
  | cons a as ih =>
    cases i with
    | zero =>
      simp at atAxis
      subst a
      simp only [requests, List.flatMap_cons, List.cons_append, List.nil_append,
        Nat.mul_zero, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq]
      constructor <;> funext j <;> by_cases h : j = k <;> simp [h] <;> grind
    | succ i =>
      rw [Nat.mul_succ]
      exact ih i atAxis

private theorem bound (bind : Point → Except E Nat) (ps : List Point) (ss : List Nat)
    (done : ps.mapM bind = .ok ss) :
    ss.length = ps.length ∧ ∀ (i : Nat) p, ps[i]? = some p → ∃ k, bind p = .ok k ∧ ss[i]? = some k := by
  induction ps generalizing ss with
  | nil => change Except.ok [] = Except.ok ss at done; cases done; simp
  | cons a as ih =>
    rw [List.mapM_cons] at done
    cases ha : bind a <;> cases ht : as.mapM bind <;> simp only [ha, ht, Bind.bind, Except.bind, Pure.pure, Except.pure, Except.ok.injEq, reduceCtorEq] at done
    subst ss
    obtain ⟨size, pos⟩ := ih _ ht
    refine ⟨by simp [size], ?_⟩
    intro i p hp
    cases i with
    | zero => simp at hp; subst p; exact ⟨_, ha, rfl⟩
    | succ i => exact pos i p hp

private theorem scores {fx : Schedule w E} {i s js out}
    (steps : Ordered fx i s js out) :
    ∀ vs, out.value = .ok vs → vs = js.map (expected w) := by
  induction steps with
  | nil => simp
  | stop => simp
  | @cons _ _ _ _ _ _ tail _ _ ih =>
    cases h : tail.value <;> simp [Except.map]
    exact ih _ h

def values (n : Nat) (δ : Rat) (vs : List C) (size : vs.length = 2*n) : List C :=
  List.ofFn fun i : Fin n =>
    let p := vs[2*i.val]'(by omega)
    let m := vs[2*(minusAxis i).val+1]'(by have := (minusAxis i).isLt; omega)
    ((p.1 - m.1) / δ, (p.2 - m.2) / δ)

/-- The length guard models an indexing failure, proved unreachable below. -/
def publish (n : Nat) (δ : Rat) (indexError : E) (rows : Except E (List C)) :
    Except E (List C) := do
  let vs ← rows
  if h : vs.length = 2*n then return values n δ vs h
  else throw indexError

/-- The concurrent-parametric closure binds the entire request list first. -/
def evaluate (fx : Schedule w E) (op : Operator) (s : Slot) (bind : Point → Except E Nat)
    (x : Point) (δ : Rat) (n : Nat) (indexError : E) (reject : Rejection → E) : Output E :=
  match (requests x δ (List.range n)).mapM bind with
  | .error e => ⟨s, [], .error e⟩
  | .ok ss =>
    match sourcePairs [op] ss with
    | .error e => ⟨s, [], .error (reject e)⟩
    | .ok js =>
      let out := run fx 0 s js
      { out with value := publish n δ indexError out.value }

theorem public_gradient (fx : Schedule w E) (op : Operator) (s : Slot) (valid : Valid w s)
    (bind : Point → Except E Nat) (x : Point) (δ : Rat) (_positive : 0 < δ)
    (nonempty : 0 < n) (indexError : E) (reject : Rejection → E) :
    let result := evaluate fx op s bind x δ n indexError reject
    let ps := requests x δ (List.range n)
    match ps.mapM bind with
    | .error e => result = ⟨s, [], .error e⟩
    | .ok ss => ∃ js, sourcePairs [op] ss = .ok js ∧
      let out := run fx 0 s js
      Ordered fx 0 s js out ∧ Valid w result.slot ∧ result.slot = out.slot ∧
      result.visits = out.visits ∧
      match out.value with
      | .error e => result.value = .error e
      | .ok _ => ∃ grad, result.value = .ok grad ∧ grad.length = n ∧
        ∀ i : Fin n, ∃ a b,
          bind (fun j => x j + if j = i.val then δ/2 else 0) = .ok a ∧
          bind (fun j => x j - if j = i.val then δ/2 else 0) = .ok b ∧
          let p := expected w (op, a)
          let m := expected w (op, b)
          grad[i.val]? = some ((p.1-m.1)/δ, (p.2-m.2)/δ) := by
  intro result ps
  unfold result evaluate
  dsimp only [ps]
  cases hb : (requests x δ (List.range n)).mapM bind with
  | error e => rfl
  | ok ss =>
    obtain ⟨len, pos⟩ := bound _ _ _ hb
    have count : ss.length = 2*n := by
      rw [len]
      suffices ∀ as, (requests x δ as).length = 2*as.length by simp [this]
      intro as
      induction as with
      | nil => rfl
      | cons a as ih => simp [requests] at *; omega
    obtain ⟨js, pairs, size, lookup, steps, last⟩ :=
      public_batch fx [op] ss (by simp [compatible, count, nonempty]) s valid
    simp only [pairs]
    refine ⟨js, rfl, steps, last, rfl, rfl, ?_⟩
    cases hv : (run fx 0 s js).value with
    | error e => rfl
    | ok vs =>
      have eq := scores steps vs hv
      have shape : vs.length = 2*n := by rw [eq, List.length_map, size, count]; simp; omega
      refine ⟨values n δ vs shape, by simp [publish, Bind.bind, Except.bind, shape]; rfl, by simp [values], ?_⟩
      intro i
      obtain ⟨hp, hm⟩ := endpoints x δ (List.range n) i.val i.val (List.getElem?_range i.isLt)
      obtain ⟨a, ha, pa⟩ := pos _ _ hp
      obtain ⟨b, hb', pb⟩ := pos _ _ hm
      refine ⟨a, b, ha, hb', ?_⟩
      have rowAt (k t : Nat) (h : ss[k]? = some t) (hk : k < vs.length) :
          vs[k] = expected w (op, t) := by
        apply Option.some.inj
        rw [← List.getElem?_eq_getElem hk, eq, List.getElem?_map, lookup]
        have many : ss.length ≠ 1 := by omega
        have inside : k < max 1 ss.length := by omega
        simp [expectedAt, inside, many, h]
      have original : minusAxis i = i := rfl
      simp only [values, List.getElem?_ofFn, i.isLt, ↓reduceDIte, original,
        rowAt _ _ pa (by omega), rowAt _ _ pb (by omega)]

#print axioms public_gradient
end CentralGradient
