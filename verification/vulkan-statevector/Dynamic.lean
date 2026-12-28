
namespace VulkanGrid
open NativeRawGrid RawGrid

/-- Every logical index, including the final one, has one physical owner. -/
def Owns (w x y z u : Nat) : Prop :=
  ∀ j < w, ∃ a < x, ∃ b < y, ∃ c < z, ∃ l < u,
    linear x y a b c u l = j ∧
      ∀ a' < x, ∀ b' < y, ∀ c' < z, ∀ l' < u,
        linear x y a' b' c' u l' = j → a' = a ∧ b' = b ∧ c' = c ∧ l' = l

/-- The host uses the device's group size, not the prototype's fixed 64. -/
theorem dynamic_launch {w u mx my mz x y z : Nat}
    (hw : 0 < w) (hu : 0 < u) (hx : 0 < mx) (hy : 0 < my) (hz : 0 < mz)
    (small : 2*w ≤ 2^64) (fits : u ≤ 2^64)
    (x32 : mx < 2^32) (y32 : my < 2^32) (z32 : mz < 2^32)
    (axes : selected needed w u mx my = (x,y,z))
    (operandWide wide : Bool) (supports : Bool → Bool)
    (ok : launch needed w u mx my mz operandWide supports = .ok (x,y,z,wide)) :
    Owns w x y z u ∧ supports wide = true ∧
    (∀ a < x, ∀ b < y, ∀ c < z, ∀ l < u,
      linear x y a b c u l < 2^(if wide then 64 else 32)) := by
  rw [gate_result hw hu hx hy hz small fits x32 y32 z32 axes operandWide supports] at ok
  have cap : w ≤ mx*my*mz*u := by
    apply Classical.byContradiction
    intro h
    simp [h] at ok
  rw [ite_eq_left cap] at ok
  have shape : admission w u x y z mx my mz 64 := by
    have h := (gate_grid_iff hw hu hx hy hz small fits).1.mpr cap
    simp only [selected, Prod.mk.injEq] at axes
    obtain ⟨rfl, rfl, rfl⟩ := axes
    exact h
  have bits : x*y*z*u ≤ 2^(if wide then 64 else 32) ∧ supports wide = true := by
    have cap64 := shape.2.2.2
    cases operandWide <;> cases wide <;> by_cases narrow : x*y*z*u ≤ 2^32 <;>
      cases ht : supports true <;> cases hf : supports false <;> simp [narrow, ht, hf, cap64] at ok ⊢
  exact ⟨fun j hj => active_once .full w x y z u j shape.1.2.1 shape.1.2.2.1 hu
    (checked_grid_has_enough shape) hj, bits.2,
    fun _ ha _ hb _ hc _ hl => all_lanes_fit ha hb hc hl bits.1⟩

/-- A CubeCL spread step rounds up the first axis and doubles its neighbour. -/
theorem spread_cover (x y : Nat) : x*y ≤ needed x 2 * (y*2) := by
  have h := Nat.mul_le_mul_right y (enough x 2 (by decide))
  simpa only [Nat.mul_assoc, Nat.mul_comm 2 y] using h

/-- CubeCL first spreads X over Y, then Y over Z. Any finite sequence
    of these operations preserves capacity, even on odd group counts. -/
inductive Spread (groups : Nat) : Nat → Nat → Nat → Prop where
  | start : Spread groups groups 1 1
  | xy {x y z} : Spread groups x y z → Spread groups (needed x 2) (y*2) z
  | yz {x y z} : Spread groups x y z → Spread groups x (needed y 2) (z*2)

theorem folded_owners {w x y z u : Nat} (hw : 0 < w) (hu : 0 < u)
    (spread : Spread (needed w u) x y z) : Owns w x y z u := by
  have cover : needed w u ≤ x*y*z := by
    induction spread with
    | start => simp
    | xy _ ih => exact Nat.le_trans ih (Nat.mul_le_mul_right _ (spread_cover _ _))
    | yz _ ih =>
      rw [Nat.mul_assoc] at ih ⊢
      exact Nat.le_trans ih (Nat.mul_le_mul_left _ (spread_cover _ _))
  have full := Nat.le_trans (enough w u hu) (Nat.mul_le_mul_right u cover)
  have hx : 0 < x := Nat.pos_of_ne_zero fun e => by simp [e] at full; omega
  have hy : 0 < y := Nat.pos_of_ne_zero fun e => by simp [e] at full; omega
  exact fun j hj => active_once .full w x y z u j hx hy hu full hj

/-- The first fold caps the plane count before computing the required groups. -/
theorem capped_first_owners {w width planes limit x y z : Nat}
    (hw : 0 < w) (hwidth : 0 < width) (hplanes : 0 < planes) (hlimit : 0 < limit)
    (spread : Spread (needed w (width * min planes limit)) x y z) :
    0 < width * min planes limit ∧ width * min planes limit ≤ width * planes ∧
    Owns w x y z (width * min planes limit) := by
  have positive : 0 < width * min planes limit := Nat.mul_pos hwidth (by omega)
  exact ⟨positive, Nat.mul_le_mul_left width (Nat.min_le_left _ _),
    folded_owners hw positive spread⟩

#print axioms dynamic_launch
#print axioms spread_cover
#print axioms folded_owners
#print axioms capped_first_owners
end VulkanGrid
