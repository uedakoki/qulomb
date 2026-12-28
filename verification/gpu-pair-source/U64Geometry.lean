import PairGeometry

namespace GpuPairU64

def word (x : Nat) := x % 2^64

def stride (lo hi : Nat) := lo ||| (hi <<< 32)

theorem stride_words (s : Nat) :
    stride (s % 2^32) (s / 2^32) = s := by
  unfold stride
  rw [Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt (Nat.mod_lt s (by decide)), Nat.shiftLeft_eq]
  simpa [Nat.mul_comm, Nat.add_comm] using Nat.mod_add_div s (2^32)

theorem word_blocks {b lane : Nat} (lanes : Nat) (laneBound : lane < lanes)
    (cap : (b+1)*lanes ≤ 2^64) :
    word (word (b*lanes) + lane) = b*lanes + lane := by
  have h : b*lanes + lane < 2^64 := by
    rw [Nat.add_mul] at cap
    omega
  unfold word
  rw [Nat.mod_eq_of_lt (by omega : b*lanes < 2^64), Nat.mod_eq_of_lt h]

def offsets (j s : Nat) : Nat × Nat :=
  let d := max 1 s
  let q := j / d
  let i := word (word (q * word (s * 2)) + j % d)
  (i, word (i + s))

theorem exact_offsets {n target j : Nat} (width : n ≤ 61)
    (valid : target < n) (guard : j < 2^(n-1)) :
    offsets j (2^target) =
      (GpuPairReceipt.offset target j 0, GpuPairReceipt.offset target j 1) ∧
      4 * GpuPairReceipt.offset target j 0 + 4 < 2^64 ∧
      4 * GpuPairReceipt.offset target j 1 + 4 < 2^64 := by
  let s := 2^target
  have nBound : 2^n ≤ 2^61 := Nat.pow_le_pow_right (by decide) width
  have s2 : s * 2 < 2^64 := by
    change 2^target * 2 < 2^64
    rw [← Nat.pow_succ]
    exact Nat.pow_lt_pow_right (by decide) (by omega)
  obtain ⟨lower, upper, _⟩ := GpuPairReceipt.guarded_pair n target j valid guard
  refine ⟨?_, by omega, by omega⟩
  have lowerEq : (j / s) * (s*2) + j%s = GpuPairReceipt.offset target j 0 := by
    simp [GpuPairReceipt.offset, s]
  have upperEq : (j / s) * (s*2) + j%s + s = GpuPairReceipt.offset target j 1 := by
    simp [GpuPairReceipt.offset, s]
  have bound0 : (j/s) * (s*2) + j%s < 2^64 := by rw [lowerEq]; omega
  have bound1 : (j/s) * (s*2) + j%s + s < 2^64 := by rw [upperEq]; omega
  change offsets j s = _
  have spos : 1 ≤ s := Nat.two_pow_pos target
  simp only [offsets, word, Nat.max_eq_right spos, Nat.mod_eq_of_lt s2,
    Nat.mod_eq_of_lt (by omega : (j / s) * (s*2) < 2^64),
    Nat.mod_eq_of_lt bound0, Nat.mod_eq_of_lt bound1]
  exact Prod.ext lowerEq upperEq

def narrow (x : Nat) := x % 2^32

def highMask := (2^32 - 1) <<< 32

-- LLVM chooses div.u32 only when neither operand has a high word.
theorem fastDivision {j d : Nat} (hj : j < 2^64) (hd : d < 2^64)
    (cleared : (j ||| d) &&& highMask = 0) :
    narrow j / narrow d = j / d := by
  have bit (i : Nat) (lo : 32 ≤ i) (hi : i < 64) :
      j.testBit i = false ∧ d.testBit i = false := by
    have z := congrArg (fun x : Nat => x.testBit i) cleared
    have hm : highMask.testBit i = true := by
      unfold highMask
      rw [Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]
      simp [lo, (show i - 32 < 32 by omega)]
    simpa [Nat.testBit_and, Nat.testBit_or, hm] using z
  have j32 : j < 2^32 := Nat.lt_pow_two_of_testBit _ fun i li => by
    by_cases hi : i < 64
    · exact (bit i li hi).1
    · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hj (Nat.pow_le_pow_right (by decide) (by omega)))
  have d32 : d < 2^32 := Nat.lt_pow_two_of_testBit _ fun i li => by
    by_cases hi : i < 64
    · exact (bit i li hi).2
    · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hd (Nat.pow_le_pow_right (by decide) (by omega)))
  simp [narrow, Nat.mod_eq_of_lt j32, Nat.mod_eq_of_lt d32]

theorem quotientRemainder (j d : Nat) :
    word (j + 2^64 - (j / d) * d) = word (j % d) := by
  have m := Nat.div_add_mod j d
  rw [Nat.mul_comm d (j / d)] at m
  unfold word
  rw [(show j + 2^64 - (j / d) * d = j % d + 2^64 by omega), Nat.add_mod_right]

theorem ptxLane (laneX laneY : Nat) (hx : laneX < 32) :
    (laneY <<< 5) ||| laneX = laneY * 32 + laneX := by
  rw [← Nat.shiftLeft_add_eq_or_of_lt (i := 5) hx, Nat.shiftLeft_eq]

theorem ptxIndex (block shift lane : Nat) (hl : lane < 2^shift) :
    (block <<< shift) ||| lane = block * 2^shift + lane := by
  rw [← Nat.shiftLeft_add_eq_or_of_lt (i := shift) hl, Nat.shiftLeft_eq]

-- A 3-D block position is a mixed-radix representation; the last
-- component is the local linear lane provided by the runtime or decoded
-- (PTX above), with no word wrap by the launch premise.
def linear (nx ny x y z lanes lane : Nat) := (((z*ny + y)*nx + x)*lanes + lane)

theorem gridCovers {j nx ny nz lanes : Nat} (hx : 0 < nx) (hy : 0 < ny)
    (hl : 0 < lanes) (active : j < nx * ny * nz * lanes) :
    ∃ x < nx, ∃ y < ny, ∃ z < nz, ∃ lane < lanes, linear nx ny x y z lanes lane = j := by
  let block := j / lanes
  have hb : block < nx * ny * nz :=
    (Nat.div_lt_iff_lt_mul hl).2 active
  have hby : block / nx < ny * nz := by
    apply (Nat.div_lt_iff_lt_mul hx).2
    simpa [Nat.mul_comm, Nat.mul_assoc, Nat.mul_left_comm] using hb
  have hbyz : block / nx / ny < nz := by
    apply (Nat.div_lt_iff_lt_mul hy).2
    simpa only [Nat.mul_comm] using hby
  refine ⟨block % nx, Nat.mod_lt _ hx, block / nx % ny, Nat.mod_lt _ hy,
    block / nx / ny, hbyz, j % lanes, Nat.mod_lt _ hl, ?_⟩
  unfold linear
  rw [show block / nx / ny * ny + block / nx % ny = block / nx by
        simpa only [Nat.mul_comm] using Nat.div_add_mod (block / nx) ny,
      show block / nx * nx + block % nx = block by
        simpa only [Nat.mul_comm] using Nat.div_add_mod block nx]
  simpa only [block, Nat.mul_comm] using Nat.div_add_mod j lanes

theorem gridUnique {nx ny x y z lane x' y' z' lane' lanes : Nat}
    (hx : x < nx) (hx' : x' < nx) (hy : y < ny) (hy' : y' < ny)
    (hl : lane < lanes) (hl' : lane' < lanes)
    (same : linear nx ny x y z lanes lane = linear nx ny x' y' z' lanes lane') :
    x = x' ∧ y = y' ∧ z = z' ∧ lane = lane' := by
  have p : ∀ b b' r r' k : Nat,
      r < k → r' < k → b*k+r = b'*k+r' → b = b' ∧ r = r' := by
    intro b b' r r' k hr hr' eq
    have hk : 0 < k := by omega
    have rem (a u : Nat) (h : u < k) : (a*k+u)%k = u := by
      rw [Nat.mul_comm a k, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt h]
    have rEqual : r = r' := by
      simpa only [rem b r hr, rem b' r' hr'] using congrArg (· % k) eq
    have prodEqual : b*k = b'*k := by omega
    exact ⟨Nat.eq_of_mul_eq_mul_right hk prodEqual, rEqual⟩
  unfold linear at same
  obtain ⟨blocks, lanesEq⟩ := p _ _ _ _ _ hl hl' same
  obtain ⟨planes, xEq⟩ := p _ _ _ _ _ hx hx' blocks
  obtain ⟨zEq, yEq⟩ := p _ _ _ _ _ hy hy' planes
  exact ⟨xEq, yEq, zEq, lanesEq⟩

def ptxBytes (j s : Nat) : Nat × Nat :=
  let d := max 1 s
  let q := j / d
  let rem := word (j + 2^64 - word (q*d))
  let i := word (word (word (q*s) * 2) + rem)
  let lo := word (4*i)
  (lo, word (lo + word (4*s)))

theorem ptx_bytes_exact {n target j : Nat} (width : n ≤ 61)
    (valid : target < n) (active : j < 2^(n-1)) :
    ptxBytes j (2^target) =
      (4 * GpuPairReceipt.offset target j 0, 4 * GpuPairReceipt.offset target j 1) := by
  let s := 2^target
  have pos : 1 ≤ s := Nat.two_pow_pos target
  have nBound : 2^n ≤ 2^61 := Nat.pow_le_pow_right (by decide) width
  have jBound : j < 2^64 := Nat.lt_of_lt_of_le active (Nat.pow_le_pow_right (by decide) (by omega))
  have prod : (j / s) * s < 2^64 := Nat.lt_of_le_of_lt (Nat.div_mul_le_self j s) jBound
  have remBound : j % s < 2^64 := Nat.lt_of_le_of_lt (Nat.mod_le _ _) jBound
  have slt : s ≤ 2^n := Nat.pow_le_pow_right (by decide) (by omega)
  have s4 : 4*s < 2^64 := by omega
  have hlo : (j / s) * s * 2 + j%s = GpuPairReceipt.offset target j 0 := by
    simp [GpuPairReceipt.offset, s, Nat.mul_assoc]
  have hhi : ((j / s) * s * 2 + j%s) + s = GpuPairReceipt.offset target j 1 := by
    simp [GpuPairReceipt.offset, s, Nat.mul_assoc]
  obtain ⟨lo, hi, _⟩ := GpuPairReceipt.guarded_pair n target j valid active
  have loB : (j / s) * s * 2 + j%s < 2^61 := by rw [hlo]; omega
  have hiB : (j / s) * s * 2 + j%s + s < 2^61 := by rw [hhi]; omega
  change ptxBytes j s = _
  simp only [ptxBytes, Nat.max_eq_right pos, show word ((j/s)*s) = (j/s)*s from Nat.mod_eq_of_lt prod,
    quotientRemainder, show word (j%s) = j%s from Nat.mod_eq_of_lt remBound]
  unfold word
  rw [Nat.mod_eq_of_lt (by omega : (j/s)*s*2 < 2^64),
    Nat.mod_eq_of_lt (by omega : (j/s)*s*2+j%s < 2^64),
    Nat.mod_eq_of_lt (by omega : 4*((j/s)*s*2+j%s) < 2^64),
    Nat.mod_eq_of_lt s4,
    Nat.mod_eq_of_lt (by omega : 4*((j/s)*s*2+j%s)+4*s < 2^64), ← Nat.mul_add, hhi, hlo]

theorem hostSelectsWide {n q : Nat} (valid : q < n) :
    ((2^32 ≤ 2^n) ∨ (2^32 ≤ 2^q)) ↔ 32 ≤ n := by
  constructor
  · intro wide
    by_cases width : 32 ≤ n
    · exact width
    · have h : 2^n < (2^32 : Nat) := Nat.pow_lt_pow_right (by decide) (by omega)
      have stride_lt : 2^q < (2^32 : Nat) :=
        Nat.pow_lt_pow_right (by decide) (by omega)
      omega
  · intro h
    exact Or.inl (Nat.pow_le_pow_right (by decide) h)

def metalThread (nx ny x y z lanes lane : Nat) :=
  word (word (word (word (word (z*ny)*nx) + word (y*nx)) + x) * lanes + lane)

def cudaThread (nx ny x y z shift lane : Nat) :=
  word ((word (word (word (z*ny) + y)*nx + x) <<< shift) ||| lane)

-- Under the launch premise, the distinct instruction groupings in MSL and
-- PTX cannot overflow even for threads outside the active pair guard.
theorem flatten_exact {nx ny nz x y z shift lane : Nat}
    (hx : x < nx) (hy : y < ny) (hz : z < nz) (hl : lane < 2^shift)
    (cap : nx * ny * nz * 2^shift ≤ 2^64) :
    metalThread nx ny x y z (2^shift) lane = linear nx ny x y z (2^shift) lane ∧
    cudaThread nx ny x y z shift lane = linear nx ny x y z (2^shift) lane := by
  have nxPos : 0 < nx := by omega
  have lanesPos : 0 < (2^shift : Nat) := Nat.two_pow_pos _
  have zbound : z*ny + y < nz*ny := by
    have l := Nat.mul_le_mul_right ny (show z+1 ≤ nz by omega)
    rw [Nat.add_mul, Nat.one_mul] at l
    omega
  have xybound : (z*ny+y)*nx+x < nz*ny*nx := by
    have l := Nat.mul_le_mul_right nx (show z*ny+y+1 ≤ nz*ny by omega)
    rw [Nat.add_mul, Nat.one_mul] at l
    omega
  have jbound : ((z*ny+y)*nx+x)*2^shift+lane < 2^64 := by
    have l := Nat.mul_le_mul_right (2^shift) (show (z*ny+y)*nx+x+1 ≤ nz*ny*nx by omega)
    rw [Nat.add_mul, Nat.one_mul] at l
    have cap' : nz*ny*nx*2^shift ≤ 2^64 := by
      simpa only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using cap
    omega
  have group : (z*ny+y)*nx+x < 2^64 :=
    Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_right _ lanesPos) (Nat.le_add_right _ _)) jbound
  have inner : z*ny+y < 2^64 :=
    Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_right _ nxPos) (Nat.le_add_right _ _)) group
  have hzy : z*ny < 2^64 := by omega
  have zx : (z*ny)*nx + y*nx + x = (z*ny+y)*nx+x := by rw [Nat.add_mul]
  have hzx : (z*ny)*nx < 2^64 := by omega
  have hyx : y*nx < 2^64 := by omega
  have mix : (z*ny)*nx + y*nx < 2^64 := by omega
  constructor
  · unfold metalThread linear word
    rw [Nat.mod_eq_of_lt hzy, Nat.mod_eq_of_lt hzx, Nat.mod_eq_of_lt hyx, Nat.mod_eq_of_lt mix,
      zx, Nat.mod_eq_of_lt group, Nat.mod_eq_of_lt jbound]
  · unfold cudaThread linear word
    rw [Nat.mod_eq_of_lt hzy, Nat.mod_eq_of_lt inner, Nat.mod_eq_of_lt group, ptxIndex _ _ _ hl,
      Nat.mod_eq_of_lt jbound]

-- CubeCL 0.11.4 passes the element-workgroup count through u32 before
-- distributing it. At n=38, its actual default group is 32×1 for a
-- 32-lane non-CPU backend (working_units low word is zero).
theorem n38_grid_count_zero : ((2^37 : Nat) / 32) % 2^32 = 0 := by decide

end GpuPairU64
