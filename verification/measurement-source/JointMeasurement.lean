import Std

namespace JointMeasurement
open Lean.Grind

abbrev Amplitude := Rat × Rat
abbrev State := Nat → Amplitude

def scale (c : Rat) (v : State) : State :=
  fun i => (c * (v i).1, c * (v i).2)

def project (keep : Nat → Bool) (v : State) : State :=
  fun i => if keep i then v i else (0, 0)

def normOn (basis : List Nat) (v : State) : Rat :=
  basis.foldr (fun i rest => (v i).1 * (v i).1 + (v i).2 * (v i).2 + rest) 0

theorem project_scale (keep : Nat → Bool) (c : Rat) (v : State) :
    project keep (scale c v) = scale c (project keep v) := by
  funext i
  cases kept : keep i <;> simp [project, scale, kept, Rat.mul_zero]

theorem norm_scale (basis : List Nat) (c : Rat) (v : State) :
    normOn basis (scale c v) = c*c * normOn basis v := by
  induction basis with
  | nil => simp [normOn, Rat.mul_zero]
  | cons i rest ih =>
    simp only [normOn, List.foldr_cons, scale] at *
    rw [ih]
    grind

-- For the supported pure-state API, this is Tr(Q U P ρ P U† Q)
-- at ρ = |v⟩⟨v|, by the squared norm of Q U P v. U is any admitted
-- homogeneous gate block; no commutation with either projector is needed.
def joint (basis : List Nat) (p q : Nat → Bool) (u : State → State) (v : State) : Rat :=
  normOn basis (project q (u (project p v)))

theorem normalized_branch_gives_joint
    (basis : List Nat) (p q : Nat → Bool) (u : State → State) (v : State) (c : Rat)
    (linearScale : ∀ k w, u (scale k w) = scale k (u w))
    (normalize : c*c * normOn basis (project p v) = 1) :
    normOn basis (project p v) * normOn basis (project q (u (scale c (project p v)))) =
      joint basis p q u v := by
  rw [linearScale, project_scale, norm_scale]
  unfold joint
  rw [← Rat.mul_assoc, Rat.mul_comm (normOn basis (project p v)) (c*c), normalize, Rat.one_mul]

-- Push forward *joint* branch pairs, not independent marginals. Multiple
-- pairs can map to one public key (e.g. the second write overwrites a bit).
def keyMass (pairs : List (Nat × Nat)) (encode : Nat → Nat → Nat)
    (weight : Nat → Nat → Rat) (key : Nat) : Rat :=
  pairs.foldr (fun (a,b) total => if encode a b = key then weight a b + total else total) 0

theorem joint_key (basis : List Nat) (p q : Nat → Nat → Bool)
    (u : State → State) (v : State) (scaleFor : Nat → Rat)
    (linearScale : ∀ c w, u (scale c w) = scale c (u w))
    (pairs : List (Nat × Nat))
    (normalized : ∀ a b, (a,b) ∈ pairs →
      (scaleFor a)*(scaleFor a) * normOn basis (project (p a) v) = 1)
    (encode : Nat → Nat → Nat) (key : Nat) :
    keyMass pairs encode (fun a b =>
      normOn basis (project (p a) v) *
        normOn basis (project (q b) (u (scale (scaleFor a) (project (p a) v))))) key =
    keyMass pairs encode (fun a b => joint basis (p a) (q b) u v) key := by
  induction pairs with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨a,b⟩ := pair
    have head := normalized_branch_gives_joint
      basis (p a) (q b) u v (scaleFor a) linearScale (normalized a b (by simp))
    unfold keyMass at *
    simp only [List.foldr_cons, head]
    rw [ih (fun x y mem => normalized x y (List.mem_cons_of_mem _ mem))]

end JointMeasurement
