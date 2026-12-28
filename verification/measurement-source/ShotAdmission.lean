import Std
import ActualShotOutcomeWidth

namespace ShotAdmission

def ceilCount (n units : Nat) : Nat := n / units + if n % units = 0 then 0 else 1

-- Reuse the source-lowered group calculation from the current CUDA host
-- boundary instead of assuming its definition agrees with this oracle.
theorem sourceGroups (work units : Nat) (valid : 0 < units) :
    ShotOutcomeWidth.sourceGpuGroups work units = ceilCount work units := by
  unfold ShotOutcomeWidth.sourceGpuGroups ceilCount
  have parts := Nat.div_add_mod work units
  rw [Nat.mul_comm units] at parts
  have bound := Nat.mod_lt work valid
  split
  · rename_i exact
    apply Nat.div_eq_of_lt_le <;> simp [Nat.add_mul] <;> omega
  · rename_i remainder
    apply Nat.div_eq_of_lt_le <;> simp [Nat.add_mul] <;> omega

theorem ceilCover (work units : Nat) (valid : 0 < units) :
    work ≤ ceilCount work units * units := by
  unfold ceilCount
  rw [Nat.add_mul]
  have parts := Nat.div_add_mod work units
  have bound := Nat.mod_lt work valid
  split <;> simp_all [Nat.mul_comm units] <;> omega

theorem ceilSmallest (work units cubes : Nat) (valid : 0 < units)
    (covers : work ≤ cubes * units) : ceilCount work units ≤ cubes := by
  unfold ceilCount
  have parts := Nat.div_add_mod work units
  have bound := Nat.mod_lt work valid
  apply Nat.le_of_not_gt
  intro h
  have le : cubes ≤ work / units := by split at h <;> omega
  have mul := Nat.mul_le_mul_right units le
  rw [Nat.mul_comm units] at parts
  by_cases eq : cubes = work / units
  · simp [eq] at covers
    have zero : work % units = 0 := by omega
    simp [eq, zero] at h
  · have mul' := Nat.mul_lt_mul_of_pos_right (show cubes < work / units by omega) valid
    omega

-- Greedy CUDA wide grid with independent caps for X, Y and Z.
def wideAxes (cubes maxX maxY : Nat) : Nat × Nat × Nat :=
  let x := min cubes maxX
  let yz := ceilCount cubes x
  let y := min yz maxY
  (x, y, ceilCount yz y)

theorem wideAxesCover (cubes maxX maxY : Nat)
    (c : 0 < cubes) (ax : 0 < maxX) (ay : 0 < maxY) :
    let (x, y, z) := wideAxes cubes maxX maxY
    x ≤ maxX ∧ y ≤ maxY ∧ cubes ≤ x * y * z := by
  have px : 0 < min cubes maxX := by omega
  have first := ceilCover cubes (min cubes maxX) px
  have positiveCount : 0 < ceilCount cubes (min cubes maxX) :=
    Nat.pos_of_ne_zero (by intro h; simp [h] at first; omega)
  have py : 0 < min (ceilCount cubes (min cubes maxX)) maxY := by omega
  have second := ceilCover (ceilCount cubes (min cubes maxX)) _ py
  have lift := Nat.mul_le_mul_right (min cubes maxX) second
  refine ⟨Nat.min_le_right .., Nat.min_le_right .., ?_⟩
  simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using Nat.le_trans first lift

theorem wideAxesFits (cubes maxX maxY maxZ : Nat)
    (c : 0 < cubes) (ax : 0 < maxX) (ay : 0 < maxY) (az : 0 < maxZ) :
    (wideAxes cubes maxX maxY).2.2 ≤ maxZ ↔ cubes ≤ maxX * maxY * maxZ := by
  constructor
  · intro hz
    obtain ⟨hx, hy, cover⟩ := wideAxesCover cubes maxX maxY c ax ay
    exact Nat.le_trans cover (Nat.mul_le_mul (Nat.mul_le_mul hx hy) hz)
  · intro capacity
    change ceilCount (ceilCount cubes (min cubes maxX))
      (min (ceilCount cubes (min cubes maxX)) maxY) ≤ maxZ
    by_cases first : cubes ≤ maxX
    · have hx : min cubes maxX = cubes := Nat.min_eq_left first
      have one : ceilCount cubes cubes = 1 := by simp [ceilCount, Nat.div_self c]
      rw [hx, one, Nat.min_eq_left (show 1 ≤ maxY by omega)]
      simp [ceilCount]
      omega
    · rw [Nat.min_eq_right (show maxX ≤ cubes by omega)]
      let yz := ceilCount cubes maxX
      change ceilCount yz (min yz maxY) ≤ maxZ
      have yzFits : yz ≤ maxY * maxZ := by
        apply ceilSmallest cubes maxX _ ax
        simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using capacity
      by_cases last : yz ≤ maxY
      · rw [Nat.min_eq_left last]
        by_cases p : yz = 0
        · simp [p, ceilCount]
        · simp [ceilCount, Nat.div_self (Nat.pos_of_ne_zero p)]
          omega
      · rw [Nat.min_eq_right (show maxY ≤ yz by omega)]
        exact ceilSmallest yz maxY maxZ ay (by simpa [Nat.mul_comm] using yzFits)

def starts : List Nat → List Nat
  | [] => []
  | len :: tail => 0 :: (starts tail).map (len + ·)

-- A contiguous sequence of actual level counts has no omitted terminal
-- extent. Bounds are for each row; the physical buffer/ABI is a premise.
theorem levelEnd (levels : List Nat) (i : Nat) (ok : i < levels.length) :
    (starts levels)[i]! + levels[i]! ≤ levels.sum := by
  induction levels generalizing i with
  | nil => simp at ok
  | cons len tail ih =>
    cases i with
    | zero => simp [starts]
    | succ i =>
      have h : i < tail.length := by simpa using ok
      have hs : (starts tail).length = tail.length := by
        clear ih ok h
        induction tail with
        | nil => rfl
        | cons head tail prop => simp [starts, prop]
      have pos : i < (starts tail).length := hs ▸ h
      have lower := ih i h
      simp only [starts, List.getElem!_cons_succ, List.sum_cons]
      have mapEntry : ((starts tail).map (len + ·))[i]! = len + (starts tail)[i]! := by
        have pm : i < ((starts tail).map (len+·)).length := by simpa using pos
        rw [getElem!_pos ((starts tail).map (len + ·)) i pm, List.getElem_map,
            getElem!_pos (starts tail) i pos]
      rw [mapEntry]
      omega

theorem ceilCountMono (units a b : Nat) (valid : 0 < units) (hle : a ≤ b) :
    ceilCount a units ≤ ceilCount b units :=
  ceilSmallest a units _ valid (Nat.le_trans hle (ceilCover b units valid))

def treeRecords (tile : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | fuel+1, n =>
    let k := ceilCount n tile
    k + if k ≤ 1 then 0 else treeRecords tile fuel k

-- Taking fewer outcomes does not require more storage, even when the smaller
-- tree terminates sooner. Fuel stands for the host's checked level capacity.
theorem treeRecordsMono (tile fuel a b : Nat) (valid : 0 < tile) (hle : a ≤ b) :
    treeRecords tile fuel a ≤ treeRecords tile fuel b := by
  induction fuel generalizing a b with
  | zero => simp [treeRecords]
  | succ fuel ih =>
    have reduced := ceilCountMono tile a b valid hle
    simp only [treeRecords]
    split
    · omega
    · have follow := ih _ _ reduced
      split <;> omega

theorem activeFits (rows maxRows width maxWidth : Nat)
    (r : rows ≤ maxRows) (w : width ≤ maxWidth) :
    rows * width ≤ maxRows * maxWidth := Nat.mul_le_mul r w

-- The last, possibly short batch reuses the largest tree allocation. The
-- start of each active row uses the current measurement's own tree width.
theorem batchLevelFits (levels : List Nat) (row active capacity width i j : Nat)
    (live : row < active) (bounded : active ≤ capacity) (fits : levels.sum ≤ width)
    (level : i < levels.length) (record : j < levels[i]!) :
    row * levels.sum + ((starts levels)[i]! + j) < capacity * width := by
  have last := levelEnd levels i level
  have endRow := activeFits (row + 1) capacity levels.sum width (by omega) fits
  rw [Nat.succ_mul] at endRow
  omega

theorem paddedAddress (U work words launched i : Nat)
    (lane : i < launched)
    (fits : max (max work words) (launched - 1) ≤ U) :
    i ≤ U ∧ work ≤ U ∧ words ≤ U := by
  have cap := Nat.max_le.mp fits
  have cap' := Nat.max_le.mp cap.1
  exact ⟨by omega, cap'.1, cap'.2⟩

#print axioms sourceGroups
#print axioms ceilCover
#print axioms ceilSmallest
#print axioms wideAxesCover
#print axioms wideAxesFits
#print axioms levelEnd
#print axioms treeRecordsMono
#print axioms activeFits
#print axioms batchLevelFits
#print axioms paddedAddress
end ShotAdmission
