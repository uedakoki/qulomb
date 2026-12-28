import GramError
import Kraus
open Lean.Grind
namespace NoiseGramTraceLink

-- The row is the column of K which is conjugated in the native Gram check.
def gram {I R : Type} [Lean.Grind.CommSemiring R]
    (basis : List I) (star : R → R) (operators : List (Kraus.Mat I R)) (row column : I) : R :=
  Kraus.total operators fun k =>
    Kraus.total basis fun inner => star (k inner row) * k inner column

private theorem read_total {A R : Type} [Lean.Grind.CommSemiring R] (re : R → ℚ)
    (z : re 0 = 0) (add : ∀ a b, re (a+b) = re a + re b)
    (xs : List A) (f : A → R) :
    re (Kraus.total xs f) = Kraus.total xs (fun x => re (f x)) := by
  induction xs with
  | nil => exact z
  | cons a xs ih =>
    change re (f a + Kraus.total xs f) = re (f a) + Kraus.total xs (fun x => re (f x))
    rw [add, ih]

-- For arbitrary conforming complex arithmetic, this connects the exact
-- trace operation to the very entries (i,j) that the validator checks.
theorem trace_reads_gram {I R : Type} [Lean.Grind.CommSemiring R]
    (basis : List I) (star : R → R) (operators : List (Kraus.Mat I R)) (ψ : I → R)
    (re im : R → ℚ) (zero : re 0 = 0) (add : ∀ a b, re (a+b) = re a + re b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (starRe : ∀ a, re (star a) = re a) (starIm : ∀ a, im (star a) = -im a) :
    re (Kraus.trace basis (Kraus.channel basis star operators (Kraus.outer star ψ))) =
      Kraus.total basis fun i => Kraus.total basis fun j =>
        NoiseGramError.errorTerm (re (gram basis star operators i j))
          (im (gram basis star operators i j)) (re (ψ i)) (im (ψ i)) (re (ψ j)) (im (ψ j)) := by
  rw [Kraus.trace_channel, read_total re zero add]
  apply congrArg (Kraus.total basis)
  funext i
  rw [read_total re zero add]
  apply congrArg (Kraus.total basis)
  funext j
  have axis : (Kraus.total operators fun k => Kraus.total basis fun inner =>
        k inner j * star (k inner i)) = gram basis star operators i j := by
    unfold gram
    apply congrArg (Kraus.total operators)
    funext k
    apply congrArg (Kraus.total basis)
    funext inner
    exact Lean.Grind.CommSemiring.mul_comm _ _
  simp only [axis,Kraus.outer,mulRe,mulIm,starRe,starIm,NoiseGramError.errorTerm]
  ring

-- Subtracting the identity Gram contribution is done in the real projection,
-- using these same ordered *i,j* coordinates, before deriving any error bound.
theorem subtract_real_identity (a b x y u v : ℚ) (diagonal : Bool) :
    NoiseGramError.errorTerm (a - (if diagonal then 1 else 0)) b x y u v =
      NoiseGramError.errorTerm a b x y u v - (if diagonal then x*u+y*v else 0) := by
  cases diagonal <;> simp [NoiseGramError.errorTerm]; ring

private theorem select_diagonal {I : Type} [DecidableEq I]
    (basis : List I) (i : I) (f : I → ℚ) (unique : basis.Nodup) :
    (Kraus.total basis fun j => if i = j then f j else 0) = if i ∈ basis then f i else 0 := by
  induction basis with
  | nil => simp [Kraus.total]
  | cons j rest ih =>
    rw [List.nodup_cons] at unique
    change (if i = j then f j else 0) +
      (Kraus.total rest fun q => if i = q then f q else 0) = _
    rw [ih unique.2]
    by_cases e : i = j
    · subst j
      simp [unique.1]
    · simp [List.mem_cons,e]

-- The actual trace difference for one pure state uses the native orientation
-- of both components of the Gram residual, including off-diagonal phase.
theorem trace_defect_reads_gram {I R : Type} [DecidableEq I] [Lean.Grind.CommSemiring R]
    (basis : List I) (unique : basis.Nodup) (star : R → R)
    (operators : List (Kraus.Mat I R)) (ψ : I → R)
    (re im : R → ℚ) (zero : re 0 = 0) (add : ∀ a b, re (a+b) = re a + re b)
    (mulRe : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (mulIm : ∀ a b, im (a*b) = re a * im b + im a * re b)
    (starRe : ∀ a, re (star a) = re a) (starIm : ∀ a, im (star a) = -im a) :
    re (Kraus.trace basis (Kraus.channel basis star operators (Kraus.outer star ψ))) -
      re (Kraus.trace basis (Kraus.outer star ψ)) =
      Kraus.total basis fun i => Kraus.total basis fun j =>
        NoiseGramError.errorTerm
          (re (gram basis star operators i j) - (if i = j then 1 else 0))
          (im (gram basis star operators i j)) (re (ψ i)) (im (ψ i)) (re (ψ j)) (im (ψ j)) := by
  let value (i j : I) :=
    NoiseGramError.errorTerm (re (gram basis star operators i j)) (im (gram basis star operators i j))
      (re (ψ i)) (im (ψ i)) (re (ψ j)) (im (ψ j))
  let diagonal (i j : I) := if i = j then re (ψ i)*re (ψ j) + im (ψ i)*im (ψ j) else 0
  let residual (i j : I) := value i j - diagonal i j
  have same i j : NoiseGramError.errorTerm
      (re (gram basis star operators i j) - (if i = j then 1 else 0))
      (im (gram basis star operators i j)) (re (ψ i)) (im (ψ i)) (re (ψ j)) (im (ψ j)) =
        residual i j := by
    have h := subtract_real_identity (re (gram basis star operators i j))
      (im (gram basis star operators i j)) (re (ψ i)) (im (ψ i)) (re (ψ j)) (im (ψ j))
      (decide (i = j))
    by_cases e : i = j
    · simpa [residual,value,diagonal,e] using h
    · simp [residual,value,diagonal,e]
  rw [trace_reads_gram basis star operators ψ re im zero add mulRe mulIm starRe starIm]
  simp only [same]
  have old_trace : re (Kraus.trace basis (Kraus.outer star ψ)) =
      Kraus.total basis (fun i => Kraus.total basis (diagonal i)) := by
    rw [Kraus.trace,read_total re zero add]
    apply Kraus.total_congr
    intro i member
    have select := select_diagonal basis i (fun j => re (ψ i)*re (ψ j) + im (ψ i)*im (ψ j)) unique
    simp only [member,↓reduceIte] at select
    have expanded := mulRe (ψ i) (star (ψ i))
    change re (ψ i * star (ψ i)) = _
    rw [show (Kraus.total basis (diagonal i)) = _ from select, expanded,starRe,starIm]
    ring
  rw [old_trace]
  have decompose (i : I) :
      Kraus.total basis (value i) =
      Kraus.total basis (fun j => residual i j + diagonal i j) := by
    apply congrArg (Kraus.total basis)
    funext j
    simp [residual]
  change Kraus.total basis (fun i => Kraus.total basis (value i)) - _ = _
  simp only [decompose,Kraus.total_add]
  ring

/-- info: 'NoiseGramTraceLink.trace_defect_reads_gram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trace_defect_reads_gram

/-- info: 'NoiseGramTraceLink.trace_reads_gram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms trace_reads_gram
end NoiseGramTraceLink
