import Std
namespace Kraus
open Lean.Grind
variable {I R : Type} [CommSemiring R]
abbrev Mat (I R : Type) := I → I → R

def total {A : Type} (xs : List A) (f : A → R) : R :=
  xs.foldr (fun x s => f x + s) 0

theorem total_mul (xs : List I) (f : I → R) (b : R) :
    total xs f * b = total xs (fun i => f i * b) := by
  induction xs with
  | nil => simp [total, Semiring.zero_mul]
  | cons i xs ih => simp [total, Semiring.right_distrib] at ih ⊢; rw [ih]

def act (basis : List I) (k : Mat I R) (v : I → R) (i : I) : R :=
  total basis (fun j => k i j * v j)

def outer (star : R → R) (v : I → R) : Mat I R :=
  fun i j => v i * star (v j)

-- The same two contractions as in the density kernel, without rounding.
def branch (basis : List I) (star : R → R) (k rho : Mat I R) (i j : I) : R :=
  total basis (fun c => total basis (fun r => k i r * rho r c) * star (k j c))

theorem branch_outer (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (k : Mat I R) (v : I → R) (i j : I) :
    branch basis star k (outer star v) i j = outer star (act basis k v) i j := by
  have cm (f : I → R) : star (total basis f) = total basis (fun i => star (f i)) := by
    induction basis with
    | nil => exact z
    | cons i xs ih => simp [total, add] at ih ⊢; rw [ih]
  simp only [branch, outer, act, cm, mul]
  rw [CommSemiring.mul_comm, total_mul]
  apply congrArg (total basis)
  funext c
  rw [show total basis (fun r => k i r * (v r * star (v c))) =
      total basis (fun r => k i r * v r) * star (v c) from by
        rw [total_mul]; simp only [Semiring.mul_assoc]]
  grind

variable {A B : Type}
theorem total_add (xs : List A) (f g : A → R) :
    total xs (fun a => f a + g a) = total xs f + total xs g := by
  induction xs with
  | nil => simp [total, AddCommMonoid.zero_add]
  | cons a xs ih =>
    simp [total] at ih ⊢
    rw [ih]; grind

theorem total_zero (xs : List A) : total xs (fun _ => (0 : R)) = 0 := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simpa [total, AddCommMonoid.zero_add] using ih

theorem exchange (xs : List A) (ys : List B) (f : A → B → R) :
    total xs (fun x => total ys (f x)) = total ys (fun y => total xs (fun x => f x y)) := by
  induction xs with
  | nil => exact (total_zero ys).symm
  | cons a xs ih =>
    change total ys (f a) + total xs (fun x => total ys (f x)) =
      total ys (fun y => f a y + total xs (fun x => f x y))
    rw [total_add,ih]

def mix (star : R → R) (vs : List (I → R)) (i j : I) : R :=
  total vs (fun v => outer star v i j)

theorem branch_mix (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (k : Mat I R) (vs : List (I → R)) (i j : I) :
    branch basis star k (mix star vs) i j = mix star (vs.map (act basis k)) i j := by
  induction vs with
  | nil =>
    change branch basis star k (fun _ _ => 0) i j = 0
    simp only [branch, Semiring.mul_zero, total_zero, Semiring.zero_mul]
  | cons v vs ih =>
    change branch basis star k (fun x y => outer star v x y + mix star vs x y) i j =
      outer star (act basis k v) i j + mix star (vs.map (act basis k)) i j
    rw [← branch_outer basis star z add mul, ← ih]
    simp only [branch, Semiring.left_distrib, total_add, Semiring.right_distrib]

def channel (basis : List I) (star : R → R) (ks : List (Mat I R)) (rho : Mat I R) (i j : I) : R :=
  total ks (fun k => branch basis star k rho i j)

def paths (basis : List I) (ks : List (Mat I R)) (vs : List (I → R)) : List (I → R) :=
  ks.flatMap (fun k => vs.map (act basis k))

theorem channel_mix (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (ks : List (Mat I R)) (vs : List (I → R)) :
    channel basis star ks (mix star vs) = mix star (paths basis ks vs) := by
  funext i j
  induction ks with
  | nil => rfl
  | cons k ks ih =>
    change branch basis star k (mix star vs) i j + channel basis star ks (mix star vs) i j =
      mix star (vs.map (act basis k) ++ paths basis ks vs) i j
    rw [branch_mix basis star z add mul,ih]
    generalize (vs.map (act basis k)) = xs
    induction xs with
    | nil => exact AddCommMonoid.zero_add _
    | cons x xs h =>
      change (outer star x i j + mix star xs i j) + _ =
        outer star x i j + mix star (xs ++ paths basis ks vs) i j
      rw [Semiring.add_assoc,h]

-- In an unnormalised trajectory, the squared norm carries the accumulated path weight.
theorem sequence_mix (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (steps : List (List (Mat I R))) (vs : List (I → R)) :
    steps.foldl (fun rho ks => channel basis star ks rho) (mix star vs) =
      mix star (steps.foldl (fun xs ks => paths basis ks xs) vs) := by
  induction steps generalizing vs with
  | nil => rfl
  | cons k ks ih => simp [channel_mix basis star z add mul,ih]

-- For any terminal observable O, Tr(O rho) sums the same unnormalised path values.
def observe (basis : List I) (o rho : Mat I R) : R :=
  total basis fun i => total basis fun j => o i j * rho j i

theorem observe_mix (basis : List I) (star : R → R) (o : Mat I R) (vs : List (I → R)) :
    observe basis o (mix star vs) =
      total vs (fun v => observe basis o (outer star v)) := by
  induction vs with
  | nil =>
    change observe basis o (fun _ _ => 0) = 0
    simp only [observe, Semiring.mul_zero, total_zero]
  | cons v vs ih =>
    change observe basis o (fun i j => outer star v i j + mix star vs i j) =
      observe basis o (outer star v) + total vs (fun v => observe basis o (outer star v))
    rw [← ih]
    simp only [observe, Semiring.left_distrib, total_add]

-- For p > 0, instantiate s with the real inverse square root of p.
theorem weighted_outer (star : R → R) (mul : ∀ a b, star (a*b) = star a * star b)
    (p s : R) (hp : p * s * star s = 1) (v : I → R) (i j : I) :
    p * outer star (fun x => s * v x) i j = outer star v i j := by
  simp only [outer,mul]
  calc
    _ = (p * s * star s) * (v i * star (v j)) := by grind
    _ = _ := by rw [hp,Semiring.one_mul]

def trace (basis : List I) (rho : Mat I R) : R := total basis (fun i => rho i i)

-- Keep the actual Gram sum visible even without exact completeness.
theorem trace_channel (basis : List I) (star : R → R) (ks : List (Mat I R))
    (rho : Mat I R) :
    trace basis (channel basis star ks rho) =
      total basis fun c => total basis fun r =>
        (total ks fun k => total basis fun j => k j r * star (k j c)) * rho r c := by
  simp only [trace,channel,branch,total_mul]
  rw [exchange]
  have swap (k : Mat I R) (c : I) :
      (total basis fun j => total basis fun r => k j r * rho r c * star (k j c)) =
      (total basis fun r => total basis fun j => k j r * star (k j c) * rho r c) := by
    rw [exchange]
    congr 1; funext r; congr 1; funext j; grind
  have one (k : Mat I R) :
      (total basis fun j => total basis fun c =>
        total basis fun r => k j r * rho r c * star (k j c)) =
      (total basis fun c => total basis fun r =>
        total basis fun j => k j r * star (k j c) * rho r c) := by
    rw [exchange]
    simp only [swap]
  simp only [one]
  rw [exchange]
  congr 1; funext c
  rw [exchange]

variable [DecidableEq I]

theorem select (xs : List I) (c : I) (f : I → R) (hd : xs.Nodup) :
    (total xs fun r => (if r = c then 1 else 0) * f r) =
      if c ∈ xs then f c else 0 := by
  induction xs with
  | nil => simp [total]
  | cons a xs ih =>
    rw [List.nodup_cons] at hd
    change (if a = c then 1 else 0) * f a +
      (total xs fun r => (if r = c then 1 else 0) * f r) = _
    rw [ih hd.2]
    by_cases h : a = c
    · subst a; simp [hd.1, Semiring.one_mul, AddCommMonoid.add_zero]
    · simp [Ne.symm h,h, Semiring.zero_mul, AddCommMonoid.zero_add]

omit [DecidableEq I] in
theorem total_congr (xs : List I) {f g : I → R}
    (h : ∀ c ∈ xs, f c = g c) : total xs f = total xs g := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    change f a + total xs f = g a + total xs g
    rw [h a List.mem_cons_self, ih (fun c hc => h c (List.mem_cons_of_mem a hc))]

theorem trace_scaled (basis : List I) (star : R → R) (ks : List (Mat I R))
    (rho : Mat I R) (hd : basis.Nodup) (scale : R)
    (gram : ∀ r ∈ basis, ∀ c ∈ basis, (total ks fun k => total basis fun j => k j r * star (k j c)) =
      if r = c then scale else 0) :
    trace basis (channel basis star ks rho) = scale * trace basis rho := by
  rw [trace_channel, trace, CommSemiring.mul_comm scale, total_mul]
  apply total_congr
  intro c hc
  have hs := select basis c (fun r => rho r c * scale) hd
  simp only [hc, ↓reduceIte] at hs
  apply Eq.trans _ hs
  apply total_congr
  intro r hr
  rw [gram r hr c hc]
  by_cases h : r = c <;>
    simp [h, Semiring.zero_mul, Semiring.one_mul, CommSemiring.mul_comm scale]

theorem trace_preserved (basis : List I) (star : R → R) (ks : List (Mat I R))
    (rho : Mat I R) (hd : basis.Nodup)
    (complete : ∀ r ∈ basis, ∀ c ∈ basis, (total ks fun k => total basis fun j => k j r * star (k j c)) =
      if r = c then 1 else 0) :
    trace basis (channel basis star ks rho) = trace basis rho := by
  simpa [Semiring.one_mul] using trace_scaled basis star ks rho hd 1 complete

theorem trace_scaled_sequence (basis : List I) (star : R → R)
    (steps : List (R × List (Mat I R))) (rho : Mat I R) (hd : basis.Nodup)
    (gram : ∀ x ∈ steps, ∀ r ∈ basis, ∀ c ∈ basis,
      (total x.2 fun k => total basis fun j => k j r * star (k j c)) =
        if r = c then x.1 else 0) :
    trace basis (steps.foldl (fun d step => channel basis star step.2 d) rho) =
      (steps.map Prod.fst).prod * trace basis rho := by
  induction steps generalizing rho with
  | nil => simp [Semiring.one_mul]
  | cons x xs ih =>
    simp only [List.foldl_cons, List.map_cons, List.prod_cons]
    rw [ih _ (fun y hy => gram y (List.mem_cons_of_mem x hy)),
      trace_scaled basis star x.2 rho hd x.1 (gram x List.mem_cons_self)]
    grind

/-- info: 'Kraus.trace_scaled_sequence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trace_scaled_sequence
/-- info: 'Kraus.observe_mix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms observe_mix
/-- info: 'Kraus.sequence_mix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sequence_mix
/-- info: 'Kraus.weighted_outer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms weighted_outer
/-- info: 'Kraus.trace_preserved' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trace_preserved
end Kraus
