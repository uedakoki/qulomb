import GpuDensityLayout
import Kraus
import Mathlib.Tactic.Ring
open Lean.Grind
namespace GpuDensityExact
open NativeDensityCell

-- Preserve the sequence of primitive operations on both output components.
-- The following relation instantiates that sequence with exact rational
-- arithmetic; a rounded real device update is *not* asserted equal.
private theorem term_exact {R : Type} [Lean.Grind.CommSemiring R] (star : R → R)
    (re im : R → ℚ)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (starRe : ∀ a, re (star a) = re a) (starIm : ∀ a, im (star a) = -im a)
    (acc l v r : R) :
    update (·+·) (·-·) (·*·) (re acc,im acc) (re l,im l) (re v,im v) (re r,im r) =
      (re (acc+(l*v)*star r), im (acc+(l*v)*star r)) := by
  simp only [update,addRe,addIm,mulRe,mulIm,starRe,starIm]
  congr 1 <;> ring

private theorem ordered_projection {A R : Type} [Lean.Grind.CommSemiring R]
    (step : R → A → R) (machine : (ℚ × ℚ) → A → (ℚ × ℚ)) (project : R → ℚ × ℚ)
    (leaf : ∀ s t, machine (project s) t = project (step s t))
    (terms : List A) (initial : R) :
    terms.foldl machine (project initial) = project (terms.foldl step initial) := by
  induction terms generalizing initial with
  | nil => rfl
  | cons t ts ih => simp [leaf,ih]

private theorem left_as_total {A R : Type} [Lean.Grind.CommSemiring R]
    (terms : List A) (value : A → R) (initial : R) :
    terms.foldl (fun acc term => acc + value term) initial = initial + Kraus.total terms value := by
  induction terms generalizing initial with
  | nil => simp [Kraus.total,AddCommMonoid.add_zero]
  | cons a as ih =>
    change as.foldl (fun acc term => acc + value term) (initial + value a) =
      initial + (value a + Kraus.total as value)
    rw [ih,Semiring.add_assoc]

private theorem total_append {A R : Type} [Lean.Grind.CommSemiring R]
    (a b : List A) (f : A → R) :
    Kraus.total (a ++ b) f = Kraus.total a f + Kraus.total b f := by
  induction a with
  | nil => simp [Kraus.total,AddCommMonoid.zero_add]
  | cons x xs ih =>
    change f x + Kraus.total (xs ++ b) f = (f x + Kraus.total xs f) + Kraus.total b f
    rw [ih,Semiring.add_assoc]

private theorem total_flatMap {A B R : Type} [Lean.Grind.CommSemiring R]
    (a : List A) (g : A → List B) (f : B → R) :
    Kraus.total (a.flatMap g) f = Kraus.total a (fun x => Kraus.total (g x) f) := by
  induction a with
  | nil => rfl
  | cons x xs ih => rw [List.flatMap_cons,total_append,ih]; rfl

-- In exact arithmetic the GPU term-wise accumulation and the two-sided
-- contraction compute the same value, despite their different FP order.
private theorem walk_as_channel {R : Type} [Lean.Grind.CommSemiring R]
    (star : R → R) (dim ops outRow outCol : Nat)
    (localRho : Kraus.Mat Nat R) (matrix : Nat → Kraus.Mat Nat R) :
    (Kraus.total (walk dim ops) (fun (o,r,c) =>
      matrix o outRow r * localRho r c * star (matrix o outCol c))) =
      Kraus.channel (List.range dim) star ((List.range ops).map matrix) localRho outRow outCol := by
  simp only [walk,total_flatMap,Kraus.channel]
  rw [show Kraus.total ((List.range ops).map matrix)
      (fun k => Kraus.branch (List.range dim) star k localRho outRow outCol) =
      Kraus.total (List.range ops)
      (fun o => Kraus.branch (List.range dim) star (matrix o) localRho outRow outCol) by
    simp [Kraus.total,List.foldr_map]]
  apply congrArg (Kraus.total (List.range ops))
  funext o
  unfold Kraus.branch
  simp only [Kraus.total_mul]
  rw [Kraus.exchange]
  apply congrArg (Kraus.total (List.range dim))
  funext r
  simp only [Kraus.total,List.foldr_map]

-- One active lane writes exactly one row-major output cell. This is a
-- *source-level* theorem under valid buffer addressing, noalias and
-- an exact instantiation of the FP primitives, not a binary claim.
theorem source_exact_cell {R : Type} [Lean.Grind.CommSemiring R] (star : R → R)
    (re im : R → ℚ) (zeroRe : re 0 = 0) (zeroIm : im 0 = 0)
    (addRe : ∀ a b, re (a+b) = re a + re b) (addIm : ∀ a b, im (a+b) = im a + im b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (starRe : ∀ a, re (star a) = re a) (starIm : ∀ a, im (star a) = -im a)
    (n index ops : Nat) (targets : List Nat) (state payload : Nat → R)
    (active : index < (2^n)*(2^n)) :
    let len := 2^n
    let dim := 2^targets.length
    let matrix := fun op row col => payload (op * (dim*dim) + row*dim + col)
    let localRho := fun row col => state (replaceBits (index/len) row targets * len +
      replaceBits (index % len) col targets)
    let val := Kraus.channel (List.range dim) star ((List.range ops).map matrix) localRho
      (extractBits (index/len) targets) (extractBits (index % len) targets)
    effects len dim ops index targets 0 (·+·) (·-·) (·*·)
      (fun s => (re (state s),im (state s))) (fun k => (re (payload k),im (payload k))) =
      some (index,(re val,im val)) := by
  simp only [effects,active,↓reduceIte,Option.some.injEq,Prod.mk.injEq,true_and]
  let nqubits := 2^n
  let dim := 2^targets.length
  let project := fun a : R => (re a,im a)
  let term := fun (o,r,c) =>
    let (l,s,t) := addresses nqubits dim index o r c targets
    payload l * state s * star (payload t)
  rw [← show project 0 = (0,0) by simp [project,zeroRe,zeroIm]]
  rw [ordered_projection (fun acc i => acc + term i) _ project
    (by
      intro s a
      rcases a with ⟨op,r,c⟩
      exact term_exact star re im addRe addIm mulRe mulIm starRe starIm s _ _ _)]
  rw [left_as_total,AddCommMonoid.zero_add]
  let mat := fun op row col => payload (op * (dim * dim) + row * dim + col)
  let block := fun row col => state
    (replaceBits (index / nqubits) row targets * nqubits + replaceBits (index % nqubits) col targets)
  have contraction := walk_as_channel star dim ops
    (extractBits (index/nqubits) targets) (extractBits (index%nqubits) targets) block mat
  exact congrArg project contraction

#print axioms source_exact_cell
end GpuDensityExact
