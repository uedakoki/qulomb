-- CC-001: QLNC v1 length in bytes, including the header and checksum.
namespace CompactCounts

def frameBytes (entries indexWidth countWidth : Nat) : Nat :=
  32 + entries * (indexWidth + countWidth) + 4

theorem bounds {n i c : Nat} (hn : n ≤ 2 ^ 24)
    (hi : i = 4 ∨ i = 8) (hc : c = 4 ∨ c = 8) :
    36 ≤ frameBytes n i c ∧ frameBytes n i c ≤ 268435492 ∧ frameBytes n i c < 2 ^ 32 := by
  have width {w : Nat} (h : w = 4 ∨ w = 8) : w ≤ 8 := by
    rcases h with rfl | rfl <;> decide
  have rows := Nat.mul_le_mul hn (Nat.add_le_add (width hi) (width hc))
  have upper : frameBytes n i c ≤ 268435492 :=
    Nat.add_le_add_right (Nat.add_le_add_left rows 32) 4
  exact ⟨Nat.add_le_add_right (Nat.le_add_right 32 _) 4, upper,
    Nat.lt_of_le_of_lt upper (by decide)⟩

theorem maximum : frameBytes (2 ^ 24) 8 8 = 268435492 := by decide

/-- info: 'CompactCounts.bounds' does not depend on any axioms -/
#guard_msgs in
#print axioms bounds
/-- info: 'CompactCounts.maximum' does not depend on any axioms -/
#guard_msgs in
#print axioms maximum

-- CC-006. Each iteration consumes one (basis,count), skipping zeros
-- even at capacity. The first additional live row sets the failure flag.
abbrev Row := Nat × Nat

def scan (nonzero : Nat → Bool) (full : Nat → Nat → Bool) (pack : Row → Row) :
    List Row → Nat → Nat → List Row × Bool
  | [], _, _ => ([], false)
  | row :: rest, used, capacity =>
    if nonzero row.2 then
      if full used capacity then ([], true)
      else
        let result := scan nonzero full pack rest (used + 1) capacity
        (pack row :: result.1, result.2)
    else scan nonzero full pack rest used capacity

def compact := scan (fun n => decide (n ≠ 0)) (fun used cap => decide (used ≥ cap)) id

theorem metal_capacity (rows : List Row) (capacity used : Nat) :
    let live := rows.filter fun p => decide (p.2 ≠ 0)
    let room := capacity - used
    compact rows used capacity = (live.take room, decide (room < live.length)) := by
  unfold compact
  induction rows generalizing used with
  | nil => simp [scan]
  | cons row rest ih =>
    simp at ih
    by_cases dead : row.2 = 0
    · simp [scan, dead, ih]
    · by_cases full : used ≥ capacity
      · have noRoom : capacity - used = 0 := by omega
        simp [scan, dead, full, noRoom]
      · have next : capacity - used = (capacity - (used+1)) + 1 := by omega
        simp [scan, dead, full, next, ih]

#print axioms metal_capacity
end CompactCounts
