import Cursor
import CallPairs
import TerminalBatch

namespace CpuTerminalCall
open CpuGrid NativeCpuKrausWeight CompactConsumer CompactProducer TerminalRoutes

-- The standard sampler has a u32 seed. It does not draw a new seed per shot.
open GpuTrajectorySeeded

def cursor (seed : BitVec 32) (k : Nat) := cursorAt (seed.zeroExtend 64) k
def draw (seed : BitVec 32) (k : Nat) := (sourceDraw (cursor seed k)).1

theorem bounded (seed : BitVec 32) (k : Nat) : draw seed k < 2^53 := by
  rw [draw, cursor, source_draw_eq]
  change (cursorAt (seed.zeroExtend 64) (k+1)).toNat / 2048 < 2^53
  have := (GpuTrajectorySeeded.cursorAt (seed.zeroExtend 64) (k+1)).isLt
  omega

-- Codes for represented magnitudes and weights use units 2^-26 and 2^-53.
-- Only the normalized product is used below.
def product (q total : Nat) := q * total / 2^53

def pick (single : Bool) (v : List (Nat × Nat)) (seed : BitVec 32) (k : Nat) :=
  NativeCpuTrajectory.terminal (fun _ => true) (fun _ => true) (fun w => decide (0 < w))
    product (subtract id) crossing (fun a b => decide (a ≤ b))
    (fun xs => (reduce id (xs.map term)).toNat) 0 1 2 3 (draw seed k) (weights single id v)

theorem unit_product (q : Nat) : product q (2^53) = (id (q : Int)).toNat := by
  exact Nat.mul_div_cancel q (by decide : 0 < 2^53)

theorem strict : crossing = fun t p => decide (t < p) := by rfl

theorem selected (single : Bool) (v : List (Nat × Nat)) (seed : BitVec 32) (k : Nat)
    (unit : (v.map squareSum).sum = 2^53) (len : v.length ≤ 2^64) :
    pick single v seed k = .ok (CDF.select (v.map squareSum) (draw seed k)) := by
  have rn : Nearest id := by intro x z _ _; simp
  rw [pick, planes single rn v (by omega)]
  rw [strict]
  exact terminal_key rn (v.map squareSum) (draw seed k) unit (bounded seed k) (by rw [List.length_map]; exact len) product
    (unit_product _)

theorem advances (single : Bool) (v : List (Nat × Nat)) (seed : BitVec 32) (k : Nat)
    (unit : (v.map squareSum).sum = 2^53) (len : v.length ≤ 2^64) :
    CursorLaw.observe id product (weights single id v) (cursor seed k) =
      (pick single v seed k, ((), cursor seed (k+1))) := by
  rw [selected single v seed k unit len,
    CursorLaw.terminal_once (r := id) (by intro x z _ _; simp) product single v _ unit len
      (fun q _ => unit_product q), draw, source_draw_eq]
  rfl

variable {n : Nat}
abbrev Planes (n : Nat) := Fin (2^n) → Bool → Nat

def masses (read : Planes n) :=
  (List.ofFn fun i => (read i false, read i true)).map squareSum

def keys (read : Planes n) (seed : BitVec 32) (shots : Nat) :=
  (List.range shots).map fun k => CDF.select (masses read) (draw seed k)

theorem public_call (read : Planes n) (single : Bool) (seed : BitVec 32) (shots : Nat)
    (crc : Checksum) (unit : (masses read).sum = 2^53)
    (pos : 0 < n) (width : n ≤ 63) (positive : 0 < shots) (native : shots < 2^32) :
    let req : Metadata := ⟨if single then 1 else 2, n, shots⟩
    let chosen := keys read seed shots
    let rows := denseRows 0 (TerminalHistogram.counts (2^n) chosen)
    let raw := encodeFrame crc (sourceFrameFields req rows)
    (∀ k < shots, CursorLaw.observe id product (weights single id (sourcePairs read)) (cursor seed k) =
      (pick single (sourcePairs read) seed k, ((), cursor seed (k+1)))) ∧
    (List.range shots).mapM (pick single (sourcePairs read) seed) = .ok chosen ∧
      (rows.length ≤ 2^24 → ∃ pub, consume actual crc raw req true true = .ok pub ∧
        pub.1.sum = shots ∧ ∀ k, pub.2 k =
          if chosen.count k = 0 then none else some (chosen.count k)) := by
  intro req chosen rows raw
  have size : (masses read).length = 2^n := by simp [masses]
  have bound : 2^n ≤ (2:Nat)^64 := Nat.pow_le_pow_right (by decide) (by omega)
  refine ⟨fun k _ => advances single _ seed k unit (by simp only [sourcePairs, List.length_ofFn]; exact bound), ?_, ?_⟩
  · have atShot : ∀ k, pick single (sourcePairs read) seed k =
        Except.ok (CDF.select (masses read) (draw seed k)) := fun k =>
      selected single _ seed k unit (by simp only [sourcePairs, List.length_ofFn]; exact bound)
    unfold chosen keys
    generalize List.range shots = ks
    induction ks with
    | nil => rfl
    | cons k ks ih => rw [List.mapM_cons, atShot, ih]; rfl
  · apply TerminalBatch.chosen_public crc req chosen _ (by simp [chosen, keys, req])
      native positive pos width (by cases single <;> simp [req])
    intro key mem
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp mem
    have lt := (CDF.in_range (masses read) (draw seed k)).2 (by rw [unit]; exact bounded _ _)
    exact size ▸ lt

#print axioms public_call
end CpuTerminalCall
