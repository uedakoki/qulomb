import MetalRaceHash

namespace WideDraw
open MetalRaceHash
abbrev Word := BitVec 32

def high (a b shot ordinal : Word) : Word :=
  let r1 := mix (a ^^^ 0xa511e9b3)
  let r2 := mix (r1 ^^^ b ^^^ 0x63d835a9)
  let r3 := mix (r2 ^^^ shot ^^^ 0x9e3779b9)
  mix (r3 ^^^ ordinal ^^^ 0x85ebca6b)

def low (b ordinal h : Word) : Word := mix (b ^^^ ordinal ^^^ h ^^^ 0x77696465)

private theorem xor_twice (a b : Word) : a ^^^ b ^^^ b = a := by
  simp [BitVec.xor_assoc]

private def stripTail (h shot ordinal : Word) : Word :=
  unmix (unmix (unmix h ^^^ 0x85ebca6b ^^^ ordinal) ^^^ 0x9e3779b9 ^^^ shot)

private theorem stripTail_high (a b shot ordinal : Word) :
    stripTail (high a b shot ordinal) shot ordinal = mix (a ^^^ 0xa511e9b3) ^^^ b ^^^ 0x63d835a9 := by
  simp [stripTail, high, mix_inverse, xor_twice]

def draw (a b shot ordinal : Word) : BitVec 64 :=
  let h := high a b shot ordinal
  h ++ low b ordinal h

def recoverSeed (h l shot ordinal : Word) : Word × Word :=
  let b := unmix l ^^^ 0x77696465 ^^^ h ^^^ ordinal
  let a := unmix (stripTail h shot ordinal ^^^ 0x63d835a9 ^^^ b) ^^^ 0xa511e9b3
  (a,b)

theorem fixedCoordinatesRecoverSeed (a b shot ordinal : Word) :
    recoverSeed (high a b shot ordinal) (low b ordinal (high a b shot ordinal)) shot ordinal = (a,b) := by
  simp [recoverSeed, low, mix_inverse, stripTail_high, xor_twice]

private theorem mix_injective : Function.Injective mix := fun _ _ h => by
  simpa only [mix_inverse] using congrArg unmix h

theorem highVaryLow (b shot ordinal : Word) : Function.Injective (fun a => high a b shot ordinal) := by
  intro a aa h
  have p := congrArg (fun x => stripTail x shot ordinal) h
  simp only [stripTail_high] at p
  exact (BitVec.xor_left_inj _).mp (mix_injective ((BitVec.xor_left_inj _).mp ((BitVec.xor_left_inj _).mp p)))

theorem highVaryHigh (a shot ordinal : Word) : Function.Injective (fun b => high a b shot ordinal) := by
  intro b bb h
  have p := congrArg (fun x => stripTail x shot ordinal) h
  simp only [stripTail_high] at p
  exact (BitVec.xor_right_inj _).mp ((BitVec.xor_left_inj _).mp p)

theorem fixedCoordinatesInjective (shot ordinal : Word) :
    Function.Injective (fun seed : Word × Word => draw seed.1 seed.2 shot ordinal) := by
  intro ⟨a,b⟩ ⟨c,d⟩ eq
  have h := congrArg (BitVec.extractLsb' 32 32) eq
  have l := congrArg (BitVec.extractLsb' 0 32) eq
  simp only [draw, BitVec.extractLsb'_append_eq_left] at h
  simp only [draw, BitVec.extractLsb'_append_eq_right] at l
  have pairs : (high a b shot ordinal, low b ordinal (high a b shot ordinal)) =
      (high c d shot ordinal, low d ordinal (high c d shot ordinal)) := Prod.ext h l
  have rr := congrArg (fun z : Word × Word => recoverSeed z.1 z.2 shot ordinal) pairs
  simpa only [fixedCoordinatesRecoverSeed] using rr

theorem stratum (a b shot ordinal : Word) :
    (high a b shot ordinal).toNat * 2^32 ≤ (draw a b shot ordinal).toNat ∧
    (draw a b shot ordinal).toNat < ((high a b shot ordinal).toNat+1) * 2^32 := by
  rw [draw, BitVec.toNat_append]
  have room := (low b ordinal (high a b shot ordinal)).isLt
  rw [← Nat.shiftLeft_add_eq_or_of_lt room, Nat.shiftLeft_eq]
  omega

#print axioms fixedCoordinatesRecoverSeed
#print axioms fixedCoordinatesInjective
#print axioms highVaryHigh
#print axioms highVaryLow
#print axioms stratum
end WideDraw
