import Std

namespace BasisPermutation

-- Specifications are defined bitwise (not by the production OR/XOR update).
def controlledBit (on : Nat → Bool) (target x k : Nat) : Bool :=
  if k = target then x.testBit k ^^ on x else x.testBit k

def swapBit (a b x k : Nat) : Bool :=
  if k = a then x.testBit b else if k = b then x.testBit a else x.testBit k

def enabled (controls : List Nat) (x : Nat) : Bool := controls.all x.testBit

def owner (controls : List Nat) (target x : Nat) : Bool :=
  enabled controls x && ! x.testBit target

def controlled (controls : List Nat) (target x : Nat) : Nat :=
  if enabled controls x then x ^^^ (2^target) else x

def swapOwner (a b x : Nat) : Bool := !(x.testBit a) && x.testBit b

def swap (a b x : Nat) : Nat :=
  if x.testBit a != x.testBit b then x ^^^ ((2^a) ||| (2^b)) else x

theorem controlled_bit_semantics (cs : List Nat) (q x k : Nat) :
    (controlled cs q x).testBit k = controlledBit (enabled cs) q x k := by
  by_cases e : enabled cs x <;> by_cases h : k=q <;>
    simp [controlled, controlledBit, e, h, Ne.symm, Nat.testBit_xor]

-- CNOT / Toffoli use one or two controls; arbitrary lists cover both
-- selections without a truth table restricted to small circuits.
theorem toggling_preserves_controls {cs : List Nat} {q : Nat} (noval : q ∉ cs) (x : Nat) :
    enabled cs (x ^^^ (2^q)) = enabled cs x := by
  induction cs with
  | nil => rfl
  | cons head tail ih =>
    have h : q ≠ head := fun e => noval (List.mem_cons.mpr (Or.inl e))
    have t : q ∉ tail := fun m => noval (List.mem_cons_of_mem _ m)
    change ((x ^^^ 2^q).testBit head && enabled tail (x ^^^ 2^q)) =
      (x.testBit head && enabled tail x)
    rw [ih t]
    simp [Nat.testBit_xor, h]

theorem controlled_involutive {cs : List Nat} {q : Nat} (noval : q ∉ cs) (x : Nat) :
    controlled cs q (controlled cs q x) = x := by
  cases h : enabled cs x with
  | false => simp [controlled, h]
  | true =>
    have k := toggling_preserves_controls noval x
    simp only [controlled, h, ite_true, k, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem controlled_in_range {cs : List Nat} {q n x : Nat} (target : q < n)
    (inside : x < 2^n) : controlled cs q x < 2^n := by
  unfold controlled
  split
  · exact Nat.xor_lt_two_pow inside (Nat.pow_lt_pow_right (by decide) target)
  · exact inside

-- The kernel selects the target-zero member. Its exact OR effect equals
-- the independent pointwise specification for that member, even at a
-- high target position.
theorem controlled_owned_peer {cs : List Nat} {q x : Nat} (selected : owner cs q x = true) :
    x ||| (2^q) = controlled cs q x := by
  have hs : enabled cs x = true ∧ x.testBit q = false := by simpa [owner] using selected
  unfold controlled
  simp only [hs.1, ite_true]
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases h : k=q <;> simp [Nat.testBit_xor, Nat.testBit_or, h, hs.2, Ne.symm]

theorem controlled_unique_owner {cs : List Nat} {q x : Nat} (noval : q ∉ cs) :
    if enabled cs x then owner cs q (controlled cs q x) = !owner cs q x
    else controlled cs q x = x ∧ owner cs q x = false := by
  cases h : enabled cs x with
  | false => simp [controlled, owner, h]
  | true => simp [controlled, owner, h, toggling_preserves_controls noval, Nat.testBit_xor]

theorem swap_bit_semantics {a b : Nat} (distinct : a ≠ b) (x k : Nat) :
    (swap a b x).testBit k = swapBit a b x k := by
  cases u : x.testBit a <;> cases v : x.testBit b <;>
    by_cases ka : k=a <;> by_cases kb : k=b <;>
    simp_all [swap, swapBit, Nat.testBit_xor, Nat.testBit_or, Ne.symm]

theorem swap_involutive {a b : Nat} (distinct : a ≠ b) (x : Nat) :
    swap a b (swap a b x) = x := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [swap_bit_semantics distinct]
  by_cases ka : k=a <;> by_cases kb : k=b <;>
    simp_all [swapBit, swap_bit_semantics distinct, Ne.symm]

theorem swap_in_range {a b n x : Nat} (ha : a < n) (hb : b < n) (inside : x < 2^n) :
    swap a b x < 2^n := by
  unfold swap
  split
  · exact Nat.xor_lt_two_pow inside
      (Nat.or_lt_two_pow (Nat.pow_lt_pow_right (by decide) ha) (Nat.pow_lt_pow_right (by decide) hb))
  · exact inside

theorem swap_owned_peer {a b x : Nat} (selected : swapOwner a b x = true) :
    x ^^^ ((2^a) ||| (2^b)) = swap a b x := by
  have hs : x.testBit a = false ∧ x.testBit b = true := by simpa [swapOwner] using selected
  simp [swap, hs.1, hs.2]

theorem swap_unique_owner {a b x : Nat} (distinct : a ≠ b) :
    if x.testBit a != x.testBit b then
      swapOwner a b (swap a b x) = !swapOwner a b x
    else swap a b x = x ∧ swapOwner a b x = false := by
  cases u : x.testBit a <;> cases v : x.testBit b <;>
    simp [swapOwner, u, v, Nat.testBit_xor, Nat.testBit_or, Ne.symm distinct, swap]

-- For any involution with opposite ownership on non-fixed pairs, different
-- owner invocations cannot touch the same basis location. A gate executes
-- either an exact swap or no effect, independent of inter-pair scheduling.
theorem owner_pairs_disjoint (p : Nat → Nat) (o : Nat → Bool)
    (invol : ∀ x, p (p x) = x)
    (paired : ∀ x, o x = true → o (p x) = false)
    {x y : Nat} (ox : o x = true) (oy : o y = true) (distinct : x ≠ y) :
    x ≠ p y ∧ p x ≠ y ∧ p x ≠ p y := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have hh := paired y oy
    simp [← h, ox] at hh
  · intro h
    have hh := paired x ox
    simp [h, oy] at hh
  · intro h
    apply distinct
    simpa only [invol] using congrArg p h

-- Local slots 0/1 are the owner real/imag; 2/3 are peer real/imag.
-- Each load gets a distinct temporary in program order; stores refer to
-- the actual temporary. This is the interleaving from both compiler outputs.
inductive Effect
  | load (slot tmp : Fin 4)
  | store (slot tmp : Fin 4)

def replace {V : Type} (memory : Fin 4 → V) (slot : Fin 4) (value : V) :
    Fin 4 → V :=
  fun address => if address = slot then value else memory address

def step {V : Type} (m : (Fin 4 → V) × (Fin 4 → V)) :
    Effect → (Fin 4 → V) × (Fin 4 → V)
  | .load slot tmp => (m.1, replace m.2 tmp (m.1 slot))
  | .store slot tmp => (replace m.1 slot (m.2 tmp), m.2)

def emittedInterleaving : List Effect := [
  .load 0 0, .load 1 1, .load 2 2, .store 0 2, .load 3 3, .store 1 3, .store 2 0, .store 3 1]

theorem emitted_local_swap {V : Type} (mem regs : Fin 4 → V) :
    (emittedInterleaving.foldl step (mem, regs)).1 =
      fun slot => mem (slot + 2) := by
  funext slot
  have candidates : slot.val = 0 ∨ slot.val = 1 ∨ slot.val = 2 ∨ slot.val = 3 := by omega
  rcases candidates with h|h|h|h
  · rw [show slot = (0 : Fin 4) from Fin.ext h]
    rfl
  · rw [show slot = (1 : Fin 4) from Fin.ext h]
    rfl
  · rw [show slot = (2 : Fin 4) from Fin.ext h]
    rfl
  · rw [show slot = (3 : Fin 4) from Fin.ext h]
    rfl

-- An observable output uses the one owner touching that index, or keeps the
-- input at a fixed point. Prove this in terms of the independent involution.
def scheduledValue {V : Type} (p : Nat → Nat) (o : Nat → Bool) (input : Nat → V)
    (output : Nat) : V :=
  if o output || o (p output) then input (p output) else input output

theorem schedule_observable {V : Type} (p : Nat → Nat) (o : Nat → Bool) (input : Nat → V)
    (covers : ∀ x, p x ≠ x → o x = true ∨ o (p x) = true) :
    scheduledValue p o input = fun index => input (p index) := by
  funext x
  by_cases h : p x = x
  · unfold scheduledValue
    rw [h]
    split <;> rfl
  · rcases covers x h with c | c <;> simp [scheduledValue, c]

theorem controlled_cover {cs : List Nat} {q x : Nat} (noval : q ∉ cs)
    (moves : controlled cs q x ≠ x) :
    owner cs q x = true ∨ owner cs q (controlled cs q x) = true := by
  have complete := controlled_unique_owner (x := x) noval
  cases on : enabled cs x with
  | false => simp [controlled, on] at moves
  | true =>
    simp only [on, ite_true] at complete
    cases old : owner cs q x <;> simp [old, complete]

theorem swap_cover {a b x : Nat} (distinct : a ≠ b) (moves : swap a b x ≠ x) :
    swapOwner a b x = true ∨ swapOwner a b (swap a b x) = true := by
  cases u : x.testBit a <;> cases v : x.testBit b
  · simp [swap, u, v] at moves
  · simp [swapOwner, u, v]
  · simp [swap_bit_semantics distinct, swapBit, swapOwner, u, v, Ne.symm distinct]
  · simp [swap, u, v] at moves

-- The compiler flattens different guard idioms: u32 tests either the
-- low bit after shifting, or a one-bit mask at the original position.
theorem shift_lowbit (x q : Nat) :
    decide (((x >>> q) &&& 1) = 1) = x.testBit q := by
  have h := Nat.and_two_pow_sub_one_eq_mod (x >>> q) 1
  change ((x >>> q) &&& 1) = (x >>> q) % 2 at h
  rw [h, ← Nat.testBit_zero, Nat.testBit_shiftRight, Nat.add_zero]

theorem test_mask (x q : Nat) :
    (x &&& (2^q)) = if x.testBit q then 2^q else 0 := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i=q <;> cases hq : x.testBit q <;>
    simp [Nat.testBit_and, hq, hi, Ne.symm]

theorem mask_zero (x q : Nat) :
    decide ((((1 : Nat) <<< q) &&& x) = 0) = !x.testBit q := by
  rw [Nat.and_comm, Nat.shiftLeft_eq, Nat.one_mul, test_mask]
  cases x.testBit q <;> simp

theorem shift_pair_lowbit (x a b : Nat) :
    decide ((((x >>> a) &&& (x >>> b)) &&& 1) = 1) =
      (x.testBit a && x.testBit b) := by
  have h := Nat.and_two_pow_sub_one_eq_mod ((x >>> a) &&& (x >>> b)) 1
  change (((x >>> a) &&& (x >>> b)) &&& 1) = ((x >>> a) &&& (x >>> b)) % 2 at h
  rw [h, ← Nat.testBit_zero, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_shiftRight]
  simp

def word (x : Nat) := x % (2^32)

-- Appending log₂(lanes) disjoint low bits, used by PTX for local lanes
-- (32 or 256) and for the block-to-thread join.
theorem shift_or_linear (high shift low : Nat) (fits : low < 2^shift) :
    (high <<< shift) ||| low = high * 2^shift + low := by
  rw [← Nat.shiftLeft_add_eq_or_of_lt (i := shift) fits, Nat.shiftLeft_eq]

-- Generated Metal distributes the multiply over z*ny + y while PTX uses
-- two MADs. Capacity is a premise; notably this does not prove CubeCL
-- can select a covering grid for every supported logical state length.
theorem u32_grid_flatten {nx ny nz x y z shift lane : Nat}
    (hx : x < nx) (hy : y < ny) (hz : z < nz) (hl : lane < 2^shift)
    (cap : nx * ny * nz * 2^shift ≤ 2^32) :
    let lanes := 2^shift
    let b := (z*ny + y)*nx + x
    let j := b*lanes+lane
    word (word (word (word (word (z*ny)*nx) + word (y*nx)) + x) * lanes + lane) = j ∧
    word ((word (word (z*ny+y)*nx+x) <<< shift) ||| lane) = j := by
  dsimp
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
  have jbound : ((z*ny+y)*nx+x)*2^shift+lane < 2^32 := by
    have l := Nat.mul_le_mul_right (2^shift) (show (z*ny+y)*nx+x+1 ≤ nz*ny*nx by omega)
    rw [Nat.add_mul, Nat.one_mul] at l
    have cap' : nz*ny*nx*2^shift ≤ 2^32 := by
      simpa only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using cap
    omega
  have group : (z*ny+y)*nx+x < 2^32 :=
    Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_right _ lanesPos) (Nat.le_add_right _ _)) jbound
  have inner : z*ny+y < 2^32 :=
    Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_right _ nxPos) (Nat.le_add_right _ _)) group
  have hzy : z*ny < 2^32 := by omega
  have zx : (z*ny)*nx + y*nx + x = (z*ny+y)*nx+x := by rw [Nat.add_mul]
  have hzx : (z*ny)*nx < 2^32 := by omega
  have hyx : y*nx < 2^32 := by omega
  have mix : (z*ny)*nx + y*nx < 2^32 := by omega
  constructor
  · unfold word
    rw [Nat.mod_eq_of_lt hzy, Nat.mod_eq_of_lt hzx, Nat.mod_eq_of_lt hyx, Nat.mod_eq_of_lt mix,
      zx, Nat.mod_eq_of_lt group, Nat.mod_eq_of_lt jbound]
  · unfold word
    rw [Nat.mod_eq_of_lt inner, Nat.mod_eq_of_lt group, shift_or_linear _ _ _ hl,
      Nat.mod_eq_of_lt jbound]

theorem u32_byte_offset {n j : Nat} (width : n ≤ 31) (valid : j < 2^n) :
    4*j+4 < 2^64 := by
  have cap : 2^n ≤ 2^31 := Nat.pow_le_pow_right (by decide) width
  omega

end BasisPermutation
