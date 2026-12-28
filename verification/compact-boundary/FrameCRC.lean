namespace FrameCRC

abbrev Remainder := Fin 32 → Bool
abbrev Byte := Fin 8 → Bool

def mirror (bit : Fin 32) : Fin 32 :=
  ⟨31 - bit.val, by omega⟩

def reflect (r : Remainder) : Remainder := fun bit => r (mirror bit)

def rightBit (r : Remainder) : Remainder := fun bit =>
  (if h : bit.val + 1 < 32 then r ⟨bit.val+1, h⟩ else false) ^^
    (r 0 && (0xedb88320 : Nat).testBit bit.val)

def leftBit (r : Remainder) : Remainder := fun bit =>
  (if h : 0 < bit.val then r ⟨bit.val-1, by omega⟩ else false) ^^
    (r 31 && (0x04c11db7 : Nat).testBit bit.val)

private theorem mask_bits :
    ∀ i : Fin 32, (0xedb88320 : Nat).testBit (mirror i).val = (0x04c11db7 : Nat).testBit i.val := by
  decide +kernel

private theorem mirror_last : mirror 31 = 0 := rfl

theorem reflects_bit (r : Remainder) : reflect (rightBit r) = leftBit (reflect r) := by
  funext bit
  simp only [reflect, rightBit, leftBit, mask_bits, mirror_last]
  by_cases zero : bit.val = 0
  · have upper : ¬ (mirror bit).val + 1 < 32 := by unfold mirror; simp [zero]
    simp [upper, zero]
  · have upper : (mirror bit).val + 1 < 32 := by change 31 - bit.val + 1 < 32; omega
    have positive : 0 < bit.val := by omega
    have predecessor : (⟨(mirror bit).val+1, upper⟩ : Fin 32) =
        mirror ⟨bit.val-1, by omega⟩ := by
      apply Fin.ext
      unfold mirror
      simp only
      omega
    simp [upper, positive, predecessor]

theorem reflection_involution (r : Remainder) : reflect (reflect r) = r := by
  funext bit
  unfold reflect
  congr 1
  apply Fin.ext
  unfold mirror
  simp only
  omega

def bits (update : Remainder → Remainder) (r : Remainder) : Nat → Remainder
  | 0 => r
  | n+1 => bits update (update r) n

private theorem reflects_bits (r : Remainder) (n : Nat) :
    reflect (bits rightBit r n) = bits leftBit (reflect r) n := by
  induction n generalizing r with
  | zero => rfl
  | succ n ih => rw [bits, bits, ih, reflects_bit]

def byteLow (byte : Byte) : Remainder := fun bit =>
  if h : bit.val < 8 then byte ⟨bit.val,h⟩ else false

def rightByte (r : Remainder) (b : Byte) : Remainder :=
  bits rightBit (fun i => r i ^^ byteLow b i) 8

def leftByte (r : Remainder) (b : Byte) : Remainder :=
  bits leftBit (fun i => r i ^^ reflect (byteLow b) i) 8

theorem reflects_byte (r : Remainder) (b : Byte) :
    reflect (rightByte r b) = leftByte (reflect r) b := by
  rw [rightByte, leftByte, reflects_bits]
  rfl

theorem reflects_stream (bytes : List Byte) (r : Remainder) :
    reflect (bytes.foldl rightByte r) = bytes.foldl leftByte (reflect r) := by
  induction bytes generalizing r with
  | nil => rfl
  | cons byte rest ih => simp only [List.foldl_cons, ih, reflects_byte]

def ones : Remainder := fun _ => true

theorem reflected_crc (bytes : List Byte) (bit : Fin 32) :
    Bool.not ((bytes.foldl rightByte ones) bit) =
      Bool.not ((reflect (bytes.foldl leftByte ones)) bit) := by
  have h := reflects_stream bytes ones
  change reflect (bytes.foldl rightByte ones) = bytes.foldl leftByte ones at h
  rw [← h, reflection_involution]

#print axioms reflects_stream
#print axioms reflected_crc
end FrameCRC
