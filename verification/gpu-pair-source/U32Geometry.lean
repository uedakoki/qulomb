import PairGeometry
namespace CapturedU32

def u32 (x : Nat) := x % 2^32

-- With a 32×1×1 workgroup and no i32 overflow, the compiler's bitwise
-- OR joins disjoint fields. Blocks in other dimensions are excluded.
theorem lane_word {block lane : Nat} (grid : block < 2^27) (bounded : lane < 32) :
    u32 (u32 (block <<< 5) ||| lane) = 32*block + lane := by
  have shift : (block <<< 5) < 2^32 := by
    rw [Nat.shiftLeft_eq]
    omega
  rw [u32, u32, Nat.mod_eq_of_lt shift]
  have disjoint := Nat.shiftLeft_add_eq_or_of_lt (i := 5) bounded block
  rw [← disjoint, Nat.shiftLeft_eq]
  omega

-- A one-dimensional launch covers exactly one (block,lane) coordinate per
-- thread index, provided the runtime gives at least the required capacity.
theorem grid_covers {j count blocks : Nat} (active : j < count)
    (capacity : count ≤ 32 * blocks) :
    ∃ block < blocks, ∃ lane < 32, 32 * block + lane = j := by
  refine ⟨j / 32, ?_, j % 32, Nat.mod_lt _ (by decide), ?_⟩
  · exact (Nat.div_lt_iff_lt_mul (by decide)).2 (by omega)
  · simpa [Nat.add_comm] using Nat.mod_add_div j 32

theorem lane_indices_unique {b₀ b₁ l₀ l₁ : Nat} (l0 : l₀ < 32) (l1 : l₁ < 32)
    (index : 32 * b₀ + l₀ = 32 * b₁ + l₁) :
    b₀ = b₁ ∧ l₀ = l₁ := by
  omega

def sub32 (x y : Nat) := u32 (x + 2^32 - y)

def pairOffsets (j s : Nat) : Nat × Nat :=
  let d := max s 1
  let q := j / d
  let r := sub32 j (u32 (q * d))
  let lo := u32 (u32 (u32 (s * q) * 2) + r)
  (lo, u32 (lo + s))

theorem pair_offsets_correct (n target j : Nat) (width : n ≤ 31)
    (valid : target < n) (guard : j < 2^(n-1)) :
    pairOffsets j (2^target) =
      (GpuPairReceipt.offset target j 0, GpuPairReceipt.offset target j 1) := by
  let s := 2^target
  have sPos : 1 ≤ s := Nat.two_pow_pos _
  have jU32 : j < 2^32 := by
    apply Nat.lt_of_lt_of_le guard
    exact Nat.pow_le_pow_right (by decide) (by omega)
  have quo : (j / s) * s ≤ j := Nat.div_mul_le_self _ _
  have modulo : j % s + (j / s) * s = j := by simpa [Nat.mul_comm] using Nat.mod_add_div j s
  have mulBound : (j / s) * s < 2^32 := Nat.lt_of_le_of_lt quo jU32
  have smulBound : s * (j / s) < 2^32 := by simpa [Nat.mul_comm] using mulBound
  have nBound : 2^n < 2^32 := Nat.pow_lt_pow_right (by decide) (by omega)
  obtain ⟨lower, upper, _⟩ := GpuPairReceipt.guarded_pair n target j valid guard
  have loEQ : (s * (j/s)) * 2 + j % s = GpuPairReceipt.offset target j 0 := by
    dsimp [GpuPairReceipt.offset, s]
    rw [Nat.zero_mul, Nat.add_zero]
    ac_rfl
  have hiEQ : (s * (j/s)) * 2 + j % s + s = GpuPairReceipt.offset target j 1 := by
    dsimp [GpuPairReceipt.offset, s]
    rw [Nat.one_mul]
    ac_rfl
  have loBound : s * (j/s) * 2 + j % s < 2^32 := by
    rw [loEQ]
    exact Nat.lt_trans lower nBound
  have hiBound : s * (j/s) * 2 + j % s + s < 2^32 := by
    rw [hiEQ]
    exact Nat.lt_trans upper nBound
  have doubled : s * (j/s) * 2 < 2^32 := by omega
  have subExact : sub32 j ((j/s) * s) = j % s := by
    unfold sub32 u32
    have eq : j + 2^32 - (j/s) * s = j % s + 2^32 := by omega
    rw [eq, Nat.add_mod_right, Nat.mod_eq_of_lt]
    omega
  change pairOffsets j s = (_, _)
  simp only [pairOffsets, Nat.max_eq_left sPos, u32, Nat.mod_eq_of_lt mulBound,
    Nat.mod_eq_of_lt smulBound, subExact, Nat.mod_eq_of_lt doubled,
    Nat.mod_eq_of_lt loBound, Nat.mod_eq_of_lt hiBound]
  exact Prod.ext loEQ hiEQ

-- The generated Metal path constructs an unsigned 64-bit lane pair and
-- then narrows it for the chosen U32 specialization.
def mslStride (lo hi : Nat) :=
  u32 (lo ||| (hi <<< 32))

theorem msl_stride_low {lo hi : Nat} (valid : lo < 2^32) :
    mslStride lo hi = lo := by
  unfold mslStride u32
  rw [Nat.or_mod_two_pow, Nat.shiftLeft_eq]
  simp [Nat.mod_eq_of_lt valid]

def mslPairOffsets (j lo hi : Nat) : Nat × Nat :=
  let s := mslStride lo hi
  let q := j / s
  let r := j % s
  let i := u32 (u32 (q * u32 (s * 2)) + r)
  (i, u32 (i + s))

theorem msl_offsets_correct (n target j high : Nat) (width : n ≤ 31)
    (valid : target < n) (guard : j < 2^(n-1)) :
    mslPairOffsets j (2^target) high =
      (GpuPairReceipt.offset target j 0, GpuPairReceipt.offset target j 1) := by
  let s := 2^target
  have sHalf : s * 2 < 2^32 := by
    change 2^target * 2 < 2^32
    rw [← Nat.pow_succ]
    apply Nat.pow_lt_pow_right (by decide)
    omega
  have s32 : s < 2^32 := by omega
  have n32 : 2^n < 2^32 := Nat.pow_lt_pow_right (by decide) (by omega)
  obtain ⟨lower, upper, _⟩ := GpuPairReceipt.guarded_pair n target j valid guard
  have lo : j / s * (s * 2) + j % s = GpuPairReceipt.offset target j 0 := by
    dsimp [GpuPairReceipt.offset, s]
    rw [Nat.zero_mul, Nat.add_zero]
  have hi : j / s * (s * 2) + j % s + s = GpuPairReceipt.offset target j 1 := by
    dsimp [GpuPairReceipt.offset, s]
    rw [Nat.one_mul]
  have lo32 : j / s * (s * 2) + j % s < 2^32 := by rw [lo]; exact Nat.lt_trans lower n32
  have hi32 : j / s * (s * 2) + j % s + s < 2^32 := by rw [hi]; exact Nat.lt_trans upper n32
  have block32 : j / s * (s * 2) < 2^32 := by omega
  change mslPairOffsets j s high = (_, _)
  simp only [mslPairOffsets, msl_stride_low s32, u32, Nat.mod_eq_of_lt sHalf,
    Nat.mod_eq_of_lt block32, Nat.mod_eq_of_lt lo32, Nat.mod_eq_of_lt hi32]
  exact Prod.ext lo hi

-- Host state length is 2^n, and selection of the U32 specialization requires
-- that this length is representable. Invalid q is separately refused by the
-- circuit validation; it is not repaired inside the kernel.
theorem selected_u32_width {n : Nat} (fits : 2^n < 2^32) : n ≤ 31 := by
  by_cases narrow : n ≤ 31
  · exact narrow
  · have larger : 2^32 ≤ 2^n := Nat.pow_le_pow_right (by decide) (by omega)
    omega

theorem element_within_buffer {i len : Nat} (valid : i < len) :
    4*i + 4 ≤ 4*len := by omega

-- Pair offsets are in range regardless of whether the driver uses u64
-- device addresses for the f32 element base plus 4 times the logical index.
theorem element_offsets_fit (n i : Nat) (width : n ≤ 31) (valid : i < 2^n) :
    4 * i < 2^64 := by
  have cap : 2^n ≤ 2^31 := Nat.pow_le_pow_right (by decide) width
  omega

/-- info: 'CapturedU32.selected_u32_width' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms selected_u32_width
/-- info: 'CapturedU32.element_within_buffer' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms element_within_buffer
/-- info: 'CapturedU32.msl_stride_low' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms msl_stride_low
/-- info: 'CapturedU32.msl_offsets_correct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms msl_offsets_correct
/-- info: 'CapturedU32.element_offsets_fit' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms element_offsets_fit
/-- info: 'CapturedU32.grid_covers' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms grid_covers
/-- info: 'CapturedU32.lane_indices_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms lane_indices_unique
/-- info: 'CapturedU32.lane_word' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms lane_word
/-- info: 'CapturedU32.pair_offsets_correct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pair_offsets_correct

end CapturedU32
