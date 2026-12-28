import Kraus
namespace NoiseEnsemble
open Lean.Grind Kraus
variable {I R : Type} [CommSemiring R]
abbrev Particle (I R : Type) := R × (I → R)

def density (star : R → R) (ensemble : List (Particle I R)) : Mat I R :=
  fun i j => total ensemble (fun (p,v) => p * outer star v i j)

-- `mass` and `scale` are the probability and normalization of a branch, not
-- an implementation of them. A zero-mass branch must have zero outer product.
def unfoldChannel (basis : List I) (ks : List (Mat I R))
    (mass scale : (I → R) → R) (ensemble : List (Particle I R)) :
    List (Particle I R) :=
  ensemble.flatMap fun (p,v) => ks.map fun k =>
    let ψ := act basis k v
    (p * mass ψ, fun x => scale ψ * ψ x)

private theorem append_total {A : Type} (as bs : List A) (f : A → R) :
    total (as ++ bs) f = total as f + total bs f := by
  induction as with
  | nil => simp [total,AddCommMonoid.zero_add]
  | cons a as ih =>
    change f a + total (as ++ bs) f = (f a + total as f) + total bs f
    rw [ih,Semiring.add_assoc]

private theorem total_flatMap {A B : Type} (as : List A) (xs : A → List B) (f : B → R) :
    total (as.flatMap xs) f = total as (fun a => total (xs a) f) := by
  induction as with
  | nil => rfl
  | cons a as ih =>
    rw [List.flatMap_cons,append_total,ih]
    rfl

private theorem total_scale {A : Type} (xs : List A) (p : R) (f : A → R) :
    p * total xs f = total xs (fun x => p * f x) := by
  rw [CommSemiring.mul_comm p,total_mul]
  congr 1; funext x; exact CommSemiring.mul_comm _ _

private theorem branch_density (basis : List I) (star : R → R)
    (k : Mat I R) (xs : List (Particle I R)) (i j : I) :
    branch basis star k (density star xs) i j =
      total xs (fun (p,v) => p * branch basis star k (outer star v) i j) := by
  induction xs with
  | nil =>
    change branch basis star k (fun _ _ => 0) i j = 0
    simp only [branch,Semiring.mul_zero,total_zero,Semiring.zero_mul]
  | cons a xs ih =>
    rcases a with ⟨p,v⟩
    change branch basis star k (fun r c => p * outer star v r c + density star xs r c) i j =
      p * branch basis star k (outer star v) i j +
        total xs (fun (p,v) => p * branch basis star k (outer star v) i j)
    rw [← ih]
    simp only [branch,Semiring.left_distrib,total_add,Semiring.right_distrib]
    congr 1
    rw [total_scale]
    congr 1; funext c
    rw [← Semiring.mul_assoc,total_scale]
    congr 1; apply congrArg (total basis); funext r; grind

theorem channel_ensemble (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (ks : List (Mat I R)) (mass scale : (I → R) → R)
    (law : ∀ ψ i j, (mass ψ = 0 ∧ outer star ψ i j = 0) ∨
      mass ψ * scale ψ * star (scale ψ) = 1)
    (xs : List (Particle I R)) :
    channel basis star ks (density star xs) =
      density star (unfoldChannel basis ks mass scale xs) := by
  funext i j
  simp only [channel,density,unfoldChannel,total_flatMap]
  change (total ks fun k => branch basis star k (density star xs) i j) = _
  simp only [branch_density]
  rw [exchange]
  congr 1
  funext x
  rcases x with ⟨p,v⟩
  simp only [total,List.foldr_map]
  congr 1
  funext k sum
  rw [branch_outer basis star z add mul]
  rcases law (act basis k v) i j with ⟨h,zero⟩ | h
  · simp [h,zero,Semiring.mul_zero,Semiring.zero_mul]
  · rw [Semiring.mul_assoc p,weighted_outer star mul _ _ h]

theorem observe_density (basis : List I) (star : R → R)
    (ensemble : List (Particle I R)) (o : Mat I R) :
    observe basis o (density star ensemble) =
      total ensemble (fun (p,v) => p * observe basis o (outer star v)) := by
  simp only [observe,density,total_scale]
  simp only [exchange basis ensemble]
  congr 1; funext x
  rcases x with ⟨p,v⟩
  congr 1; funext i
  congr 1; funext j; grind

-- A sequence includes deterministic gates as single-operator channels.
-- The equality holds before any sampling; apply to a measurement effect or Pauli.
theorem sequence_observable (basis : List I) (star : R → R)
    (z : star 0 = 0) (add : ∀ a b, star (a+b) = star a + star b)
    (mul : ∀ a b, star (a*b) = star a * star b)
    (steps : List (List (Mat I R))) (mass scale : (I → R) → R)
    (law : ∀ ψ i j, (mass ψ = 0 ∧ outer star ψ i j = 0) ∨
      mass ψ * scale ψ * star (scale ψ) = 1)
    (xs : List (Particle I R)) (o : Mat I R) :
    observe basis o (steps.foldl (fun rho ks => channel basis star ks rho) (density star xs)) =
      total (steps.foldl (fun vs ks => unfoldChannel basis ks mass scale vs) xs)
        (fun (p,v) => p * observe basis o (outer star v)) := by
  simp only [← observe_density]
  induction steps generalizing xs with
  | nil => rfl
  | cons k ks ih => rw [List.foldl_cons,List.foldl_cons,channel_ensemble basis star z add mul k mass scale law, ih]

/-- info: 'NoiseEnsemble.sequence_observable' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sequence_observable
end NoiseEnsemble
