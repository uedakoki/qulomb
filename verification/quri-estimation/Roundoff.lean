namespace Overlap
open FoldedPauli

structure Bound where
  ideal : Rat
  value : Rat
  radius : Rat
  valid : (value - ideal).abs ≤ radius

-- Extend the finite rounding map by identity outside its domain. The model
-- applies to executions in which every reached operation stays in range.
structure Rounding where
  eval : Rat → Rat
  budget : Rat → Rat
  localError : ∀ x, (eval x - x).abs ≤ budget x

def ieeeBudget (single : Bool) (x : Rat) : Rat :=
  if single then x.abs / 2^24 + 1 / 2^150 else x.abs / 2^53 + 1 / 2^1075

def ieee (single : Bool) (f : Rat → Rat)
    (localBound : ∀ x, (f x - x).abs ≤ ieeeBudget single x) : Rounding :=
  ⟨f, ieeeBudget single, localBound⟩

private theorem triangle (x y : Rat) : (x+y).abs ≤ x.abs + y.abs := by
  simp only [Rat.abs]
  grind

private theorem product (x y e : Rat) (h : y.abs ≤ e) : (x*y).abs ≤ x.abs * e := by
  have eq : (x*y).abs = x.abs * y.abs := by
    have h1 := Rat.mul_nonneg (a := x) (b := y)
    have h2 := Rat.mul_nonneg (a := -x) (b := y)
    have h3 := Rat.mul_nonneg (a := x) (b := -y)
    have h4 := Rat.mul_nonneg (a := -x) (b := -y)
    simp only [Rat.abs]
    grind
  rw [eq]
  exact Rat.mul_le_mul_of_nonneg_left h Rat.abs_nonneg

def exactInput (x : Rat) : Bound := ⟨x,x,0,by unfold Rat.abs; grind⟩

def rounded (r : Rounding) (x : Bound) : Bound :=
  ⟨x.ideal, r.eval x.value, r.budget x.value + x.radius, by
    rw [show r.eval x.value - x.ideal = (r.eval x.value - x.value) + (x.value - x.ideal) by grind]
    have := triangle (r.eval x.value - x.value) (x.value - x.ideal)
    have := r.localError x.value
    have := x.valid
    grind⟩

def sumBound (a b : Bound) : Bound :=
  ⟨a.ideal + b.ideal, a.value + b.value, a.radius + b.radius, by
    rw [show a.value + b.value - (a.ideal + b.ideal) = (a.value - a.ideal) + (b.value - b.ideal) by grind]
    have := triangle (a.value - a.ideal) (b.value - b.ideal)
    have := a.valid
    have := b.valid
    grind⟩

def mulBound (a b : Bound) : Bound :=
  ⟨a.ideal*b.ideal, a.value*b.value, a.value.abs*b.radius + b.ideal.abs*a.radius, by
    rw [show a.value*b.value - a.ideal*b.ideal =
      a.value*(b.value-b.ideal) + b.ideal*(a.value-a.ideal) by grind]
    have := triangle (a.value*(b.value-b.ideal)) (b.ideal*(a.value-a.ideal))
    have := product a.value _ _ b.valid
    have := product b.ideal _ _ a.valid
    grind⟩

private def negate (a : Bound) : Bound :=
  ⟨-a.ideal, -a.value, a.radius, by have := a.valid; simp only [Rat.abs] at *; grind⟩

private def combine (r : Rounding) (_ _ : Nat) (a b : Bound) :=
  rounded r (sumBound a b)

inductive Fusion where
  | separate | left | right
  deriving DecidableEq

-- The fused product stays exact until the addition rounds its result.
def factor (r : Rounding) (fused : Bool) (x y : Rat) : Bound :=
  let p := exactInput (x*y)
  if fused then p else rounded r p

theorem factor_ideal (r : Rounding) (fused : Bool) (x y : Rat) :
    (factor r fused x y).ideal = x*y := by cases fused <;> rfl

def leaf (r : Rounding) (f : Fusion) (imag : Bool) (p : Entry) : Bound :=
  let left := factor r (f == .left)
  let right := factor r (f == .right)
  let ((br, bi), kr, ki) := p
  if imag then rounded r (sumBound (left br ki) (negate (right bi kr)))
  else rounded r (sumBound (left br kr) (right bi ki))

-- On these binary32 inputs the only inexact product is 1/4 − 2⁻⁴⁸.
-- The nearest representable neighbour below 1/4 is 1/4 − 2⁻²⁶.
private def sampleRound : Rounding :=
  let eval := fun x : Rat => if x = 1/4 - 1/2^48 then 1/4 else x
  ⟨eval, fun x => (eval x - x).abs, fun _ => Rat.le_refl⟩

theorem fusion_witness :
    let x : Entry := ((1/2 + 1/2^24, 1/2), (1/2 - 1/2^24, -1/2))
    let y : Entry := ((1/2, 1/2 + 1/2^24), (-1/2, 1/2 - 1/2^24))
    (leaf sampleRound .separate false x).value = 0 ∧
    (leaf sampleRound .left false x).value = -1/2^48 ∧
    (leaf sampleRound .separate false y).value = 0 ∧
    (leaf sampleRound .right false y).value = -1/2^48 := by
  decide +kernel

#print axioms fusion_witness

theorem lane_ideal (r : Rounding) (f g : Fusion) (a b : Entry) :
    ((combine r 0 0 (leaf r f false a) (leaf r g false b)).ideal,
     (combine r 0 0 (leaf r f true a) (leaf r g true b)).ideal) = gpuLane a b := by
  simp only [components, combine, leaf, rounded, sumBound, factor_ideal,
    negate, realPart, imagPart, Bool.false_eq_true, ↓reduceIte]
  grind

abbrev Schedule := Bool → Nat → Fusion

private theorem tree_ideal (r : Rounding) (n : Nat) (v : Nat → Bound) :
    (tree (combine r) n v).ideal = tree plus n (fun i => (v i).ideal) := by
  induction n generalizing v with
  | zero => rfl
  | succ n ih => rw [tree, tree, ih]; rfl

def reduced (r : Rounding) (f : Schedule) (n : Nat) (imag : Bool) (v : Nat → Entry) : Bound :=
  tree (combine r) (n+1) (fun i => leaf r (f imag i) imag (v i))

theorem reduced_fold (r : Rounding) (f : Schedule) (n row : Nat) (imag : Bool)
    (v : Nat → Entry) (data : Nat → Bound)
    (written : ∀ i < 2^n, data (slot (2^n) row i) =
      combine r (2^n) i (leaf r (f imag i) imag (v i)) (leaf r (f imag (i + 2^n)) imag (v (i + 2^n)))) :
    folded (combine r) (2^n) row n data = reduced r f n imag v := by
  rw [folded_tree _ _ _ _ _ (Nat.le_refl _), reduced, tree]
  exact tree_congr _ _ _ _ written

-- The last step is an absolute-value call followed by a square. It need
-- not use the same rounding as a device addition or a BLAS multiply.
structure Magnitude where
  score : C → Rat
  budget : C → Rat
  error : ∀ z, (score z - ScalarAngle.normSquared z).abs ≤ budget z

def squareMagnitude (root : C → Rat) (err : C → Rat) (square : Rounding)
    (h : ∀ z, (root z * root z - ScalarAngle.normSquared z).abs ≤ err z) : Magnitude :=
  let a := fun z => rounded square ⟨ScalarAngle.normSquared z, root z * root z, err z, h z⟩
  ⟨fun z => (a z).value, fun z => (a z).radius, fun z => (a z).valid⟩

def finish (m : Magnitude) (a b : Bound) : Bound :=
  let p := sumBound (mulBound a a) (mulBound b b)
  let z := (a.value, b.value)
  have h : (m.score z - p.value).abs ≤ m.budget z := m.error z
  ⟨p.ideal, m.score z, m.budget z + p.radius, by
    rw [show m.score z - p.ideal = (m.score z - p.value) + (p.value - p.ideal) by grind]
    have := triangle (m.score z - p.value) (p.value - p.ideal)
    have := p.valid
    grind⟩

theorem gpu_error (r : Rounding) (f : Schedule) (m : Magnitude) (n : Nat) (v : Nat → Entry) :
    let result := finish m (reduced r f n false v) (reduced r f n true v)
    (result.value - pyValue ((List.range (2^(n+1))).map v)).abs ≤ result.radius := by
  intro result
  have h : result.ideal = pyValue ((List.range (2^(n+1))).map v) := by
    change ScalarAngle.normSquared ((reduced r f n false v).ideal, (reduced r f n true v).ideal) = _
    rw [reduced, reduced, tree_ideal, tree_ideal, tree_sum, tree_sum, single]
    simp only [reference, List.map_map, Function.comp_def, ScalarAngle.normSquared, leaf,
      realPart, imagPart, rounded, sumBound, factor_ideal, negate, Bool.false_eq_true,
      ↓reduceIte, Rat.sub_eq_add_neg]
  rw [← h]
  exact result.valid

-- A BLAS implementation may split products into lanes, reorder them, or
-- fuse a multiply with an addition (zero local error for that multiply).
inductive Reduction : List Bound → Bound → Prop where
  | zero : Reduction [] (exactInput 0)
  | scalar (x : Bound) : Reduction [x] x
  | join {xs ys x y} (r : Rounding) : Reduction xs x → Reduction ys y →
      Reduction (xs ++ ys) (rounded r (sumBound x y))
  | reorder {xs ys x} : xs.Perm ys → Reduction xs x → Reduction ys x

theorem Reduction.total {xs : List Bound} {x : Bound} (h : Reduction xs x) :
    x.ideal = (xs.map Bound.ideal).sum := by
  induction h with
  | zero => rfl
  | scalar x => simp [Rat.add_zero]
  | join r _ _ left right =>
    simp only [rounded, sumBound, left, right, List.map_append, List.sum_append]
  | reorder p prior ih =>
    rw [ih]
    clear ih prior
    induction p with
    | nil => rfl
    | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]
    | swap => simp only [List.map_cons, List.sum_cons]; grind
    | trans _ _ ih jh => exact ih.trans jh

def terms (r : Rounding) (imag : Bool) (p : Entry) : List Bound :=
  let mul := fun x y => rounded r (mulBound (exactInput x) (exactInput y))
  let ((br, bi), kr, ki) := p
  if imag then [mul br ki, negate (mul bi kr)]
  else [mul br kr, mul bi ki]

private theorem terms_sum (r : Rounding) (imag : Bool) (xs : Pair) :
    ((xs.flatMap (terms r imag)).map Bound.ideal).sum =
      (xs.map (if imag then imagPart else realPart)).sum := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons]
    cases imag <;> simp [terms, negate, rounded, mulBound, exactInput, imagPart, realPart,
      Rat.add_zero, Rat.sub_eq_add_neg]

theorem blas_error (r : Rounding) (m : Magnitude) (xs : Pair) (a b : Bound)
    (re : Reduction (xs.flatMap (terms r false)) a)
    (im : Reduction (xs.flatMap (terms r true)) b) :
    ((finish m a b).value - pyValue xs).abs ≤ (finish m a b).radius := by
  have h : (finish m a b).ideal = pyValue xs := by
    change ScalarAngle.normSquared (a.ideal, b.ideal) = _
    rw [re.total, im.total, terms_sum, terms_sum, single]
    rfl
  rw [← h]
  exact (finish m a b).valid

def accumulate (r : Rounding) (acc : Bound) (p : Bound × Rat) : Bound :=
  rounded r (sumBound acc (rounded r (mulBound p.1 (exactInput p.2))))

-- Applied separately to real and imaginary weights. Each row may come
-- from a different tree; the Python accumulation must retain input order.
theorem batch_error (r : Rounding) (jobs : List (Bound × Rat)) (acc : Bound) :
    let result := jobs.foldl (accumulate r) acc
    (result.value - jobs.foldl (fun z j => z + j.1.ideal * j.2) acc.ideal).abs ≤
      result.radius := by
  induction jobs generalizing acc with
  | nil => exact acc.valid
  | cons p ps ih => exact ih (accumulate r acc p)

-- NumPy row-major axis zero is the most significant bit. The selection
-- is a conjunction; an empty mapping accepts every represented basis.
def axisMatch (width x : Nat) (query : List (Nat × Bool)) : Bool :=
  query.all fun p => x.testBit (width - 1 - sourceAxis width p.1) == p.2

theorem selection (width x : Nat) (query : List (Nat × Bool))
    (valid : ∀ p ∈ query, p.1 < width) :
    axisMatch width x query = query.all (fun p => x.testBit p.1 == p.2) := by
  apply Bool.eq_iff_iff.mpr
  simp only [axisMatch, List.all_eq_true]
  have h (p : Nat × Bool) (hp : p ∈ query) : width - 1 - sourceAxis width p.1 = p.1 := by
    have := valid p hp
    unfold sourceAxis
    omega
  exact ⟨fun a p hp => by simpa only [h p hp] using a p hp,
    fun a p hp => by rw [h p hp]; exact a p hp⟩

-- The output of a previous successful public evaluation is copied at
-- selected precision, then split into fresh real and imaginary planes.
def reenter (narrow : Rat → Rat) (xs : List C) : List C :=
  let copied := xs.map (fun z => (narrow z.1, narrow z.2))
  (copied.map Prod.fst).zip (copied.map Prod.snd)

theorem replay (widen narrow : Rat → Rat) (xs : List C)
    (same : ∀ p ∈ xs, narrow (widen p.1) = p.1 ∧ narrow (widen p.2) = p.2) :
    reenter narrow (xs.map fun z => (widen z.1, widen z.2)) = xs := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a,b⟩ := same p (by simp)
    have rest := ih (fun q h => same q (List.mem_cons_of_mem _ h))
    simp only [reenter, List.map_cons, a, b, List.zip_cons_cons] at rest ⊢
    rw [rest]

#print axioms selection
#print axioms replay
#print axioms lane_ideal
#print axioms reduced_fold
#print axioms gpu_error
#print axioms blas_error
#print axioms batch_error

-- A row labels its own result, including its numerical certificate.
-- Immediate rows force a flush before sending the next group to the backend.
inductive Kind where
  | prepared | initial | empty

def collect {α : Type} (limit : Nat) (pending : List α) : List (Kind × α) → List α
  | [] => pending
  | (.prepared, x) :: xs =>
    let next := pending ++ [x]
    if next.length = limit then next ++ collect limit [] xs else collect limit next xs
  | (k, x) :: xs =>
    let first := match k with | .initial => flushInitial | _ => flushEmpty
    (if first then pending ++ [x] else x :: pending) ++ collect limit [] xs

theorem mixed_batch {α : Type} (limit : Nat) (pending : List α) (jobs : List (Kind × α)) :
    collect limit pending jobs = pending ++ jobs.map Prod.snd := by
  induction jobs generalizing pending with
  | nil => simp [collect]
  | cons job rest ih =>
    obtain ⟨kind, x⟩ := job
    cases kind <;> simp [collect, flushInitial, flushEmpty, ih]

#print axioms mixed_batch
end Overlap
