import NativeRawGrid

namespace RawGrid

open NativeRawGrid (linear gridCovers gridUnique)

/-- Mathematical ceiling for a nonempty group. The zero-work case has no lanes. -/
def needed (work units : Nat) : Nat :=
  work / units + if work % units = 0 then 0 else 1

theorem enough (work units : Nat) (up : 0 < units) : work ≤ needed work units * units := by
  have qr := Nat.div_add_mod work units
  rw [Nat.mul_comm units (work / units)] at qr
  by_cases h : work % units = 0
  · simpa [needed, h] using Nat.le_of_eq (by simpa [h] using qr.symm : work = work / units * units)
  · have r := Nat.mod_lt work up
    simp [needed, h, Nat.add_mul]
    omega

/-- The live guard eliminates all padded positions, but cannot fill missing positions. -/
abbrev live (cut lane : Nat) : Prop := lane < cut

theorem active_once (stage : NativeRawGrid.Task) (len x y z u j : Nat)
    (xpos : 0 < x) (ypos : 0 < y) (upos : 0 < u)
    (covers : NativeRawGrid.work stage len ≤ x*y*z*u)
    (active : live (NativeRawGrid.work stage len) j) :
    ∃ a < x, ∃ b < y, ∃ c < z, ∃ lane < u,
      linear x y a b c u lane = j ∧
      ∀ a' < x, ∀ b' < y, ∀ c' < z, ∀ lane' < u,
        linear x y a' b' c' u lane' = j → a' = a ∧ b' = b ∧ c' = c ∧ lane' = lane := by
  obtain ⟨a, ha, b, hb, c, hc, lane, hl, equal⟩ :=
    gridCovers xpos ypos upos (Nat.lt_of_lt_of_le active covers)
  refine ⟨a, ha, b, hb, c, hc, lane, hl, equal, ?_⟩
  intro a' ha' b' hb' c' _ lane' hl' equal'
  exact gridUnique ha' ha hb' hb hl' hl (equal'.trans equal.symm)

/-- Requirements on the shape and address width supplied at launch. -/
def admission (w u x y z maxX maxY maxZ addressBits : Nat) : Prop :=
  (0 < u ∧ 0 < x ∧ 0 < y ∧ 0 < z) ∧
  (x ≤ maxX ∧ y ≤ maxY ∧ z ≤ maxZ) ∧
  (needed w u ≤ x*y*z ∧ x*y*z*u ≤ 2^addressBits)

theorem checked_grid_has_enough {w u x y z mx my mz bits : Nat}
    (h : admission w u x y z mx my mz bits) :
    w ≤ x*y*z*u := by
  exact Nat.le_trans (enough w u h.1.1) (Nat.mul_le_mul_right _ h.2.2.1)

theorem all_lanes_fit {x y z u b a c t unitIx : Nat}
    (ha : a < x) (hc : c < y) (ht : t < z) (hl : unitIx < u)
    (cap : x*y*z*u ≤ 2^b) :
    linear x y a c t u unitIx < 2^b := by
  have step (i r k n : Nat) (hi : i < n) (hr : r < k) :
      i*k+r < n*k := by
    have h := Nat.mul_le_mul_right k (show i+1 ≤ n by omega)
    rw [Nat.add_mul, Nat.one_mul] at h
    omega
  have b0 := step t c y z ht hc
  have b1 := step (t*y+c) a x (z*y) b0 ha
  have b2 := step ((t*y+c)*x+a) unitIx u (z*y*x) b1 hl
  exact Nat.lt_of_lt_of_le b2 (by simpa only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using cap)

/-- The bound attached to a named actual launch is the one present in both
    that launch's dimension calculation and the kernel entry guard. -/
theorem checked_family_covered {name : String} {stage : NativeRawGrid.Task}
    (_entry : (name, stage) ∈ NativeRawGrid.families) (len u x y z mx my mz bits j : Nat)
    (bounds : admission (NativeRawGrid.work stage len) u x y z mx my mz bits)
    (active : j < NativeRawGrid.work stage len) :
    ∃ a < x, ∃ b < y, ∃ c < z, ∃ lane < u, linear x y a b c u lane = j := by
  exact gridCovers bounds.1.2.1 bounds.1.2.2.1 bounds.1.1
    (Nat.lt_of_lt_of_le active (checked_grid_has_enough bounds))

theorem padding_stops {w lane pad : Nat} (outside : w ≤ lane) (_present : lane < pad) :
    ¬live w lane := Nat.not_lt.mpr outside

/-- At the authenticated guard boundary, representable coordinates cannot
    alias, and passing the guard is exactly being in the logical task range. -/
theorem checked_lane_and_guard {stage : NativeRawGrid.Task} {len x y z u bits a b c unitIx : Nat}
    (ha : a < x) (hb : b < y) (hc : c < z) (hu : unitIx < u)
    (cap : x*y*z*u ≤ 2^bits) :
    let j := linear x y a b c u unitIx
    let device := j % 2^bits
    device = j ∧
      (NativeRawGrid.guarded device (NativeRawGrid.work stage len) ↔
       live (NativeRawGrid.work stage len) j) := by
  have same := Nat.mod_eq_of_lt (all_lanes_fit ha hb hc hu cap)
  simp [same, NativeRawGrid.guarded]

/-- Source projection after checked Rust size and alignment arithmetic succeeds.
    CUDA is the unrounded (alignment one) projection. -/
theorem f32_alignment_never_shrinks (qubits alignment : Nat) :
    4 * 2^qubits ≤ NativeRawGrid.f32Aligned qubits alignment := by
  dsimp [NativeRawGrid.f32Aligned]
  split
  · omega
  · split <;> omega

theorem needed_le {work units groups : Nat} (positive : 0 < units)
    (h : work ≤ groups * units) : needed work units ≤ groups := by
  unfold needed
  by_cases hmod : work % units = 0
  · simpa [hmod] using Nat.div_le_of_le_mul (Nat.mul_comm groups units ▸ h)
  · have q := Nat.div_add_mod work units
    rw [Nat.mul_comm units (work / units)] at q
    have hn : work < groups * units := by
      apply Nat.lt_of_le_of_ne h
      intro equal
      rw [equal, Nat.mul_mod_left] at hmod
      exact hmod rfl
    have hq := (Nat.div_lt_iff_lt_mul positive).2 hn
    simp [hmod]
    omega

theorem shared_rotation_run_task :
    ("shared/launch_rotation_run/apply_rotation_run_kernel", NativeRawGrid.Task.full) ∈
      NativeRawGrid.families := by decide

/-- The checked CUDA calls and the live kernel guards agree on the task. -/
theorem cuda_pauli_tasks :
    ("cuda/launch_pauli_pair/apply_single_qubit_kernel", NativeRawGrid.Task.pair) ∈
      NativeRawGrid.families ∧
    ("cuda/launch_pauli_rotation/apply_pauli_rotation_kernel", NativeRawGrid.Task.full) ∈
      NativeRawGrid.families := by decide

/-- The static selector divides the remaining demand by the chosen X then Y.
    After the host bounds and padded-width checks, apply the existing unique
    lane proof to this grid. -/
theorem checked_static_once (task : NativeRawGrid.Task) (len u x y j : Nat)
    (up : 0 < u) (xp : 0 < x) (yp : 0 < y)
    (active : j < NativeRawGrid.work task len) :
    let w := NativeRawGrid.work task len
    let z := needed (needed (needed w u) x) y
    ∃ a < x, ∃ b < y, ∃ c < z, ∃ lane < u,
      linear x y a b c u lane = j ∧
      ∀ a' < x, ∀ b' < y, ∀ c' < z, ∀ lane' < u,
        linear x y a' b' c' u lane' = j → a' = a ∧ b' = b ∧ c' = c ∧ lane' = lane := by
  let w := NativeRawGrid.work task len
  let n := needed w u
  let yz := needed n x
  let z := needed yz y
  have groups : n ≤ x*y*z := by
    calc
      n ≤ yz*x := enough n x xp
      _ ≤ z*y*x := Nat.mul_le_mul_right x (enough yz y yp)
      _ = x*y*z := by ac_rfl
  exact active_once task len x y z u j xp yp up
    (Nat.le_trans (enough w u up) (Nat.mul_le_mul_right u groups)) active

theorem rounded_work_lt (work units : Nat) (positive : 0 < units) :
    needed work units * units < work + units := by
  have q := Nat.div_add_mod work units
  rw [Nat.mul_comm units (work / units)] at q
  by_cases h : work % units = 0
  · simp [needed, h]
    omega
  · have r : 0 < work % units := Nat.pos_of_ne_zero h
    simp [needed, h, Nat.add_mul]
    omega

#print axioms active_once
#print axioms checked_grid_has_enough
#print axioms shared_rotation_run_task
#print axioms cuda_pauli_tasks
#print axioms checked_static_once
#print axioms checked_family_covered
#print axioms all_lanes_fit
#print axioms checked_lane_and_guard
#print axioms f32_alignment_never_shrinks
private theorem ceil_iff {w u k : Nat} (hu : 0 < u) :
    needed w u ≤ k ↔ w ≤ k*u :=
  ⟨fun h => Nat.le_trans (enough w u hu) (Nat.mul_le_mul_right u h), needed_le hu⟩

private theorem split_ceil {w u x : Nat} (hu : 0 < u) (hx : 0 < x) :
    needed (needed w u) x = needed w (x*u) := by
  apply Nat.le_antisymm
  · rw [ceil_iff hx, ceil_iff hu, Nat.mul_assoc]
    exact enough _ _ (Nat.mul_pos hx hu)
  · rw [ceil_iff (Nat.mul_pos hx hu), ← Nat.mul_assoc, ← ceil_iff hu]
    exact enough _ _ hx

private theorem bounded_axis {w u m cap : Nat} (hw : 0 < w) (hu : 0 < u)
    (hm : 0 < m) (small : 2*w ≤ cap) (fits : u ≤ cap) :
    let x := min (needed w u) m
    0 < x ∧ x*u ≤ cap ∧
      ∀ k, 0 < k → (needed w u ≤ k*x ↔ needed w u ≤ k*m) := by
  have pos : 0 < needed w u := by
    apply Nat.pos_of_ne_zero
    intro h
    have e := enough w u hu
    rw [show needed w u = 0 by omega, Nat.zero_mul] at e
    omega
  refine ⟨by omega, ?_, ?_⟩
  · apply Nat.le_trans (Nat.mul_le_mul_right u (Nat.min_le_left _ _))
    by_cases h : w ≤ u
    · have one : needed w u ≤ 1 := needed_le hu (by simpa using h)
      exact Nat.le_trans (Nat.mul_le_mul_right u one) (by simpa using fits)
    · have := rounded_work_lt w u hu
      omega
  · intro k hk
    by_cases h : needed w u ≤ m
    · rw [Nat.min_eq_left h]
      have big : needed w u ≤ k * needed w u := by
        simpa using Nat.mul_le_mul_right (needed w u) (show 1 ≤ k from hk)
      exact ⟨fun _ => Nat.le_trans big (Nat.mul_le_mul_left k h), fun _ => big⟩
    · rw [Nat.min_eq_right (by omega)]

/-- Exact capacity criterion for the selected shape. The assumptions on the ABI
    follow from a representable power-of-two extent and a representable block. -/
theorem gate_grid_iff {w u mx my mz bits : Nat}
    (hw : 0 < w) (hu : 0 < u) (hx : 0 < mx) (hy : 0 < my) (hz : 0 < mz)
    (small : 2*w ≤ 2^bits) (fits : u ≤ 2^bits) :
    let x := min (needed w u) mx
    let rows := needed (needed w u) x
    let y := min rows my
    let z := needed rows y
    (admission w u x y z mx my mz bits ↔ w ≤ mx*my*mz*u) ∧
      (z ≤ mz ↔ w ≤ mx*my*mz*u) := by
  let x := min (needed w u) mx
  let rows := needed (needed w u) x
  let y := min rows my
  let z := needed rows y
  obtain ⟨xp, xf, xs⟩ := bounded_axis hw hu hx small fits
  have xu := Nat.mul_pos xp hu
  have row : rows = needed w (x*u) := split_ceil hu xp
  have second := bounded_axis hw xu hy small xf
  rw [← row] at second
  obtain ⟨yp, yf, ys⟩ := second
  have yu := Nat.mul_pos yp xu
  have last : z = needed w (y*(x*u)) := by
    change needed rows y = _
    rw [row, split_ceil xu yp]
  have prod : x*y*z*u = z*(y*(x*u)) := by ac_rfl
  have cap : z ≤ mz ↔ w ≤ mx*my*mz*u := by
    change needed rows y ≤ mz ↔ _
    rw [ceil_iff yp, ys mz hz]
    change needed (needed w u) x ≤ mz*my ↔ _
    rw [ceil_iff xp, xs _ (Nat.mul_pos hz hy), ceil_iff hu]
    rw [show mz*my*mx = mx*my*mz by ac_rfl]
  refine ⟨?_, cap⟩
  constructor
  · exact fun h => cap.mp h.2.1.2.2
  · intro h
    have zp : 0 < z := by
      have e := enough w _ yu
      rw [← last] at e
      apply Nat.pos_of_ne_zero
      intro hn
      rw [show z = 0 by omega, Nat.zero_mul] at e
      omega
    refine ⟨⟨hu, xp, yp, zp⟩, ⟨Nat.min_le_right _ _, Nat.min_le_right _ _, cap.mpr h⟩, ?_, ?_⟩
    · apply needed_le hu
      change w ≤ x*y*z*u
      rw [prod, last]
      exact enough _ _ yu
    · change x*y*z*u ≤ _
      rw [prod, last]
      have bound := (bounded_axis hw yu zp small yf).2.1
      rw [← last, Nat.min_self, last] at bound
      exact bound

/-- The lowered Rust axes cover every representable full or pair extent.
    Failure of the capacity test also rules out every other bounded layout. -/
theorem gate_layout {q u mx my mz bits : Nat}
    (width : 2^q < 2^bits) (fits : u ≤ 2^bits) (hu : 0 < u)
    (hx : 0 < mx) (hy : 0 < my) (hz : 0 < mz) :
    let (x, y, z) := NativeRawGrid.selected needed (2^q) u mx my
    admission (2^q) u x y z mx my mz bits ↔
      ∃ a b c, admission (2^q) u a b c mx my mz bits := by
  have exp : q < bits := Nat.lt_of_not_ge fun h =>
    Nat.not_le_of_gt width (Nat.pow_le_pow_right (by decide) h)
  have small : 2*2^q ≤ 2^bits := by
    rw [Nat.mul_comm, ← Nat.pow_succ]
    exact Nat.pow_le_pow_right (by decide) exp
  constructor
  · intro h
    exact ⟨_, _, _, h⟩
  · rintro ⟨a, b, c, h⟩
    obtain ⟨ax, by', cz⟩ := h.2.1
    exact (gate_grid_iff (Nat.pow_pos (by decide)) hu hx hy hz small fits).1.mpr
      (Nat.le_trans (checked_grid_has_enough h)
        (Nat.mul_le_mul_right u (Nat.mul_le_mul (Nat.mul_le_mul ax by') cz)))

#print axioms gate_grid_iff
#print axioms gate_layout

/-- After block validation the host must either return the exact selected
    axes with sufficient width, or report the first applicable failure. -/
theorem gate_result {w u mx my mz x y z : Nat}
    (hw : 0 < w) (hu : 0 < u) (hx : 0 < mx) (hy : 0 < my) (hz : 0 < mz)
    (small : 2*w ≤ 2^64) (fits : u ≤ 2^64)
    (x32 : mx < 2^32) (y32 : my < 2^32) (z32 : mz < 2^32)
    (selected : NativeRawGrid.selected needed w u mx my = (x,y,z))
    (operandWide : Bool) (supports : Bool → Bool) :
    NativeRawGrid.launch needed w u mx my mz operandWide supports =
      if w ≤ mx*my*mz*u then
        let wide := if x*y*z*u ≤ 2^32 then operandWide else true
        if supports wide then .ok (x,y,z,wide)
        else .error (.backendExecutionFailed "unsupported gate grid address width")
      else .error (.backendExecutionFailed "gate grid is not representable") := by
  have shape : (admission w u x y z mx my mz 64 ↔ w ≤ mx*my*mz*u) ∧
      (z ≤ mz ↔ w ≤ mx*my*mz*u) := by
    have h := gate_grid_iff hw hu hx hy hz small fits
    simp only [NativeRawGrid.selected, Prod.mk.injEq] at selected
    obtain ⟨rfl, rfl, rfl⟩ := selected
    exact h
  unfold NativeRawGrid.launch
  rw [selected]
  dsimp only
  by_cases h : w ≤ mx*my*mz*u
  · obtain ⟨_, ⟨ax, ay, az⟩, _, cap⟩ := shape.1.mpr h
    rw [ite_eq_left h, ite_eq_right (by omega), Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt ax x32),
      Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt ay y32), Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt az z32)]
    by_cases narrow : x*y*z*u ≤ 2^32
    · rw [ite_eq_left narrow, ite_eq_right (show ¬(x*y*z*u - 1 > 2^32 - 1) by omega)]
    · rw [ite_eq_right narrow, ite_eq_left (show x*y*z*u - 1 > 2^32 - 1 by omega)]
  · have overflow := Nat.lt_of_not_ge (mt shape.2.mp h)
    rw [ite_eq_right h, ite_eq_left (by omega)]

#print axioms gate_result

end RawGrid
