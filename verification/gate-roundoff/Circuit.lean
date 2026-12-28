namespace CircuitError

open BranchRoundoff

def mag (x : Rat) := if 0 ≤ x then x else -x

def allowance (wide : Bool) (x : Rat) : Rat :=
  mag x / (2 ^ (if wide then 53 else 24 : Nat) : Rat) +
    1 / (2 ^ (if wide then 1075 else 150 : Nat) : Rat)

structure Format where
  wide : Bool
  round : Rat → Rat

structure Coeff where
  stored : Rat
  reference : Rat
  contracted : Bool

inductive Expr where
  | read (i : Nat)
  | scale (c : Coeff) (x : Expr)
  | neg (x : Expr)
  | add (x y : Expr)

structure Trace where
  actual : Rat
  ideal : Rat
  radius : Rat

def Trace.valid (x : Trace) := Within x.actual x.ideal x.radius

def rounded (f : Format) (a b d : Rat) : Trace :=
  ⟨f.round a, b, d + allowance f.wide a⟩

def product (f : Format) (c : Coeff) (a b d : Rat) : Trace :=
  if c.contracted then ⟨a, b, d⟩ else rounded f a b d

private theorem product_ideal (f : Format) (c : Coeff) (a b d : Rat) :
    (product f c a b d).ideal = b := by
  unfold product
  split <;> rfl

def eval (f : Format) (v : Nat → Trace) : Expr → Trace
  | .read i => v i
  | .neg x =>
    let a := eval f v x
    ⟨-a.actual, -a.ideal, a.radius⟩
  | .scale c x =>
    let a := eval f v x
    product f c (c.stored * a.actual) (c.reference * a.ideal)
      (mag c.stored * a.radius + mag ((c.stored - c.reference) * a.ideal))
  | .add x y =>
    let a := eval f v x
    let b := eval f v y
    rounded f (a.actual + b.actual) (a.ideal + b.ideal) (a.radius + b.radius)

def fits (f : Format) (a : Rat) := Within (f.round a) a (allowance f.wide a)

def safe (f : Format) (v : Nat → Trace) : Expr → Prop
  | .read _ => True
  | .neg x => safe f v x
  | .scale c x => safe f v x ∧ (c.contracted = false → fits f (c.stored * (eval f v x).actual))
  | .add x y => safe f v x ∧ safe f v y ∧ fits f ((eval f v x).actual + (eval f v y).actual)

private theorem mul_bound {x y e : Rat} (c : Rat) (h : Within x y e) :
    Within (c*x) (c*y) (mag c * e) := by
  unfold mag
  split
  · rename_i hc
    have q := fixed_draw_error (draw := c) (threshold := c*x) (roundError := 0)
      hc h (by unfold Within; grind)
    unfold Within at *
    grind
  · have hn : 0 ≤ -c := by grind
    have q := fixed_draw_error (draw := -c) (threshold := -c*x) (roundError := 0)
      hn h (by unfold Within; grind)
    unfold Within at *
    grind

private theorem offset {x y z w d r : Rat} (a : Within x (y + w) d)
    (b : Within z x r) : Within z y (d + mag w + r) := by
  unfold Within at *
  unfold mag
  split <;> grind

theorem step_bound (f : Format) (v : Nat → Trace) (h : ∀ i, (v i).valid)
    (expr : Expr) (ok : safe f v expr) : (eval f v expr).valid := by
  induction expr with
  | read i => exact h i
  | neg x ih =>
    have a := ih ok
    simp only [eval, Trace.valid, Within] at a ⊢
    grind
  | add x y ix iy =>
    obtain ⟨sx, sy, sr⟩ := ok
    exact add_error (ix sx) (iy sy) sr
  | scale c x ih =>
    obtain ⟨sx, sr⟩ := ok
    have a := mul_bound c.stored (ih sx)
    have d : c.stored * (eval f v x).ideal = c.reference * (eval f v x).ideal +
        (c.stored - c.reference) * (eval f v x).ideal := by grind
    rw [d] at a
    cases hc : c.contracted with
    | false =>
      simp only [Trace.valid, eval, product, hc, Bool.false_eq_true, ↓reduceIte, rounded]
      exact offset a (sr hc)
    | true =>
      simp only [Trace.valid, eval, product, hc, ↓reduceIte]
      have same : ∀ x : Rat, Within x x 0 := by unfold Within; grind
      have b := offset a (same _)
      unfold Within at b ⊢
      grind

abbrev Gate := Nat → Expr

def propagate (f : Format) (v : Nat → Trace) (g : Gate) := fun i => eval f v (g i)

def certified (f : Format) (v : Nat → Trace) : List Gate → Prop
  | [] => True
  | g :: gs => (∀ i, safe f v (g i)) ∧ certified f (propagate f v g) gs

theorem circuit_bound (f : Format) (gs : List Gate) (v : Nat → Trace)
    (h : ∀ i, (v i).valid) (ok : certified f v gs) :
    ∀ i, (gs.foldl (propagate f) v i).valid := by
  induction gs generalizing v with
  | nil => exact h
  | cons g gs ih =>
    exact ih _ (fun i => step_bound f v h _ (ok.1 i)) ok.2

#print axioms step_bound
#print axioms circuit_bound

-- Each output component selects its own pair and one of the four rows.
structure Pair where
  index : Nat → Nat
  coeff : Nat → Coeff
  high : Bool
  imag : Bool

def complexRow (p : Pair) (v : Nat → Rat) : Rat :=
  let c := fun i => (p.coeff (i + if p.high then 4 else 0)).reference
  let x := v ∘ p.index
  if p.imag then c 0*x 1 + c 1*x 0 + c 2*x 3 + c 3*x 2
  else c 0*x 0 - c 1*x 1 + c 2*x 2 - c 3*x 3

-- SOURCE_ROWS

theorem row_action (p : Pair) (v : Nat → Trace) (f : Format) :
    (eval f v (sourceRow p)).ideal = complexRow p (fun i => (v i).ideal) := by
  obtain ⟨idx, c, hi, im⟩ := p
  cases hi <;> cases im <;> simp [eval, sourceRow, product_ideal, rounded, complexRow] <;> grind

abbrev Layer := Nat → Pair

theorem stored_circuit (f : Format) (gs : List Layer) (v : Nat → Trace)
    (h : ∀ i, (v i).valid)
    (ok : certified f v (gs.map fun g => sourceRow ∘ g)) :
    let out := (gs.map fun g => sourceRow ∘ g).foldl (propagate f) v
    ∀ i, Within (out i).actual
      (gs.foldl (fun xs g j => complexRow (g j) xs) (fun j => (v j).ideal) i)
      (out i).radius := by
  induction gs generalizing v with
  | nil => exact h
  | cons g gs ih =>
    have bound := ih (propagate f v (sourceRow ∘ g))
      (fun i => step_bound f v h _ (ok.1 i)) ok.2
    have eq : (fun i => (propagate f v (sourceRow ∘ g) i).ideal) =
      (fun i => complexRow (g i) (fun j => (v j).ideal)) := funext fun i => row_action (g i) v f
    rw [eq] at bound
    exact bound

#print axioms row_action
#print axioms stored_circuit
end CircuitError
