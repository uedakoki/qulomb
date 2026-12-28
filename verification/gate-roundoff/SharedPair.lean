namespace CpuCube

theorem angles (r : Rounding) (p x : Phase) :
    combineAnglesRe r p x = (do
      let a ← r (p.1 * x.1)
      let b ← r (p.2 * x.2)
      r (a - b)) ∧
    combineAnglesIm r p x = (do
      let a ← r (p.2 * x.1)
      let b ← r (p.1 * x.2)
      r (a + b)) := ⟨rfl, rfl⟩

theorem fixed_matrices (h : Rat) (gate : Fixed) :
    fixed h gate = match gate with
    | .X => ([0,1,1,0], [0,0,0,0])
    | .Y => ([0,0,0,0], [0,-1,1,0])
    | .Z => ([1,0,0,-1], [0,0,0,0])
    | .H => ([h,h,h,-h], [0,0,0,0])
    | .S => ([1,0,0,0], [0,0,0,1])
    | .Sdag => ([1,0,0,0], [0,0,0,-1])
    | .T => ([1,0,0,h], [0,0,0,h])
    | .Tdag => ([1,0,0,h], [0,0,0,-h])
    | .SqrtX => ([1/2,1/2,1/2,1/2], [1/2,-(1/2),-(1/2),1/2])
    | .SqrtXdag => ([1/2,1/2,1/2,1/2], [-(1/2),1/2,1/2,-(1/2)])
    | .SqrtY => ([1/2,-(1/2),1/2,1/2], [1/2,-(1/2),1/2,1/2])
    | .SqrtYdag => ([1/2,1/2,-(1/2),1/2], [-(1/2),-(1/2),1/2,-(1/2)]) := by
  cases gate <;> rfl

#print axioms angles
#print axioms fixed_matrices

structure Sample (r : Rat → Rat) where
  exactValue : Rat
  stored : Rat

instance {r} : Mul (Sample r) where
  mul x y := ⟨x.exactValue * y.exactValue, r (x.stored * y.stored)⟩

instance {r} : Add (Sample r) where
  add x y := ⟨x.exactValue + y.exactValue, r (x.stored + y.stored)⟩

instance {r} : Sub (Sample r) where
  sub x y := ⟨x.exactValue - y.exactValue, r (x.stored - y.stored)⟩

def within (x limit : Rat) : Prop := -limit ≤ x ∧ x ≤ limit

def accurate {r} (x : Sample r) (limit : Rat) : Prop :=
  within (x.stored - x.exactValue) limit

def input (r : Rat → Rat) (x : Rat) : Sample r := ⟨x, x⟩

theorem rounded_pair (device : Device) (r : Rat → Rat) (m a : Nat → Rat) (K ε B : Rat)
    (positive : 0 ≤ K) (nonneg : 0 ≤ ε)
    (fits : 4*K + 6*ε ≤ B)
    (rounding : ∀ x, within x B → within (r x - x) ε)
    (products : ∀ i j, i < 8 → j < 4 → within (m i * a j) K) :
    let y := action device (input r ∘ m) (input r ∘ a)
    accurate y.1.1 (7*ε) ∧ accurate y.1.2 (7*ε) ∧
    accurate y.2.1 (7*ε) ∧ accurate y.2.2 (7*ε) := by
  rw [complex_pair]
  have prod (i : Fin 8) (j : Fin 4) :
      within (r (m i * a j) - m i * a j) ε ∧ within (m i * a j) K := by
    have h := products i j i.isLt j.isLt
    exact ⟨rounding _ (by unfold within at *; grind), h⟩
  have component (x y z w : Rat)
      (hx : within (r x - x) ε ∧ within x K)
      (hy : within (r y - y) ε ∧ within y K)
      (hz : within (r z - z) ε ∧ within z K)
      (hw : within (r w - w) ε ∧ within w K) :
      within (r (r (r (r x - r y) + r z) - r w) - (x - y + z - w)) (7*ε) ∧
      within (r (r (r (r x + r y) + r z) + r w) - (x + y + z + w)) (7*ε) := by
    clear products prod
    unfold within at *
    constructor
    · have h := rounding (r x - r y) (by grind)
      have h' := rounding (r (r x - r y) + r z) (by grind)
      have h'' := rounding (r (r (r x - r y) + r z) - r w) (by grind)
      grind
    · have h := rounding (r x + r y) (by grind)
      have h' := rounding (r (r x + r y) + r z) (by grind)
      have h'' := rounding (r (r (r x + r y) + r z) + r w) (by grind)
      grind
  exact ⟨(component _ _ _ _ (prod 0 0) (prod 1 1)
      (prod 2 2) (prod 3 3)).1,
    (component _ _ _ _ (prod 0 1) (prod 1 0)
      (prod 2 3) (prod 3 2)).2,
    (component _ _ _ _ (prod 4 0) (prod 5 1)
      (prod 6 2) (prod 7 3)).1,
    (component _ _ _ _ (prod 4 1) (prod 5 0)
      (prod 6 3) (prod 7 2)).2⟩

#print axioms rounded_pair

end CpuCube
