import Init.Data.BitVec.Lemmas
namespace MeasurementSeed

private def multiplier : BitVec 64 := 6364136223846793005#64
private def invMultiplier : BitVec 64 := 13877824140714322085#64

def advance (seed : BitVec 64) : BitVec 64 := multiplier * seed + 1
def previous (state : BitVec 64) : BitVec 64 := invMultiplier * (state - 1)

theorem previous_advance (seed : BitVec 64) : previous (advance seed) = seed := by
  unfold previous advance
  rw [BitVec.add_sub_cancel, ← BitVec.mul_assoc]
  have h : invMultiplier * multiplier = 1#64 := by decide
  rw [h, BitVec.one_mul]

theorem advance_previous (state : BitVec 64) : advance (previous state) = state := by
  unfold advance previous
  rw [← BitVec.mul_assoc]
  have h : multiplier * invMultiplier = 1#64 := by decide
  rw [h, BitVec.one_mul, BitVec.sub_add_cancel]

def seedForTick (q r : Nat) : BitVec 64 :=
  previous (BitVec.ofNat 64 (r + 2048 * q))

theorem grid_seed (q r : Nat) (hq : q < 2 ^ 53) (hr : r < 2048) :
    (advance (seedForTick q r)).toNat / 2048 = q ∧
    (advance (seedForTick q r)).toNat % 2048 = r := by
  unfold seedForTick
  rw [advance_previous, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  constructor <;> omega

theorem all_seeds_for_tick (q : Nat) (seed : BitVec 64)
    (h : (advance seed).toNat / 2048 = q) :
    seedForTick q ((advance seed).toNat % 2048) = seed := by
  unfold seedForTick
  rw [← h, Nat.mod_add_div]
  have hv : BitVec.ofNat 64 (advance seed).toNat = advance seed := by simp
  rw [hv, previous_advance]

#print axioms grid_seed
#print axioms all_seeds_for_tick
end MeasurementSeed
