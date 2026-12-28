import Std.Tactic.BVDecide
import NativePauliRotation

namespace MetalPauliRotation
theorem live_mask_membership :
    sourceMaskFlags .x = (true, false, false, false) ∧
    sourceMaskFlags .y = (true, true, false, true) ∧
    sourceMaskFlags .z = (false, false, true, false) := by decide

-- Both host projections feed the same CubeCL kernel.
theorem cuda_mask_membership (axis : Axis) :
    cudaMaskFlags axis = sourceMaskFlags axis := by
  cases axis <;> decide

-- trig denotes the shared (sine, cosine) helper, with no accuracy assumption.
theorem cuda_angles_and_slots (trig : Rat → Rat × Rat) (angle : Rat) :
    let (s, c) := trig angle
    let (sh, ch) := trig (angle / 2)
    cudaPhase trig angle = [(c,s), (0,0), (0,0), (c,s)] ∧
    cudaRotation trig angle = (ch,sh) := by
  simp [cudaPhase, cudaRotation]

-- Independent complex Pauli action: exponent of i for the local truth table.
def axisPhase : Axis × Bool → BitVec 2
  | (.x, _) | (.z, false) => 0
  | (.y, false) => 1
  | (.y, true) => 3
  | (.z, true) => 2

def phasePower : List (Axis × Bool) → BitVec 2
  | [] => 0
  | site :: tail => axisPhase site + phasePower tail

-- The host counts Y mod four. The kernel reads two different parity masks.
abbrev Counts := BitVec 2 × Bool × Bool

def sourceCounts : List (Axis × Bool) → Counts
  | [] => (0, false, false)
  | (axis, bit) :: tail =>
    let (ys, oddY, oddZ) := sourceCounts tail
    let (_, selectY, selectZ, countY) := sourceMaskFlags axis
    (ys+(if countY then 1 else 0), (bit && selectY) ^^ oddY, (bit && selectZ) ^^ oddZ)

def sourcePower (counts : Counts) : BitVec 2 :=
  counts.1 + (if counts.2.1 ^^ counts.2.2 then 2 else 0)

theorem mask_phase (sites : List (Axis × Bool)) :
    sourcePower (sourceCounts sites) = phasePower sites := by
  induction sites with
  | nil => rfl
  | cons head tail ih =>
    rcases head with ⟨axis, bit⟩
    rcases h : sourceCounts tail with ⟨ys, oddY, oddZ⟩
    rw [h] at ih
    cases axis <;> cases bit <;> simp [sourceCounts, sourceMaskFlags, sourcePower, phasePower, axisPhase, h] at ih ⊢
    all_goals first | (rw [← ih] <;> ac_rfl) | (rw [← ih]; cases oddY <;> cases oddZ <;> simp <;> bv_decide)

-- Actual parity bit operation on a masked u32 lane, independent of the host index.
def parity (v : BitVec 32) : Nat → Bool
  | 0 => false
  | n+1 => parity v n ^^ v.getLsbD n

def foldBits (v : BitVec 32) : BitVec 32 :=
  let a := v ^^^ (v >>> 16)
  let b := a ^^^ (a >>> 8)
  let c := b ^^^ (b >>> 4)
  let d := c ^^^ (c >>> 2)
  d ^^^ (d >>> 1)

theorem lane_parity (v : BitVec 32) : (foldBits v).getLsbD 0 = parity v 32 := by
  simp [foldBits, parity]
  bv_decide (config := { timeout := 60 })

theorem joined_parity (lo hi : BitVec 32) :
    (foldBits lo ^^^ foldBits hi).getLsbD 0 = (parity lo 32 ^^ parity hi 32) := by
  rw [BitVec.getLsbD_xor, lane_parity, lane_parity]

theorem pair_indices {lenLog mask index pivot : Nat}
    (bounded : index < 2^lenLog) (validMask : mask < 2^lenLog)
    (isPivot : mask.testBit pivot = true) :
    let peer := index ^^^ mask
    peer < 2^lenLog ∧ peer ^^^ mask = index ∧ peer.testBit pivot = !index.testBit pivot := by
  simp [Nat.xor_lt_two_pow bounded validMask, Nat.xor_assoc, Nat.testBit_xor, isPivot]

abbrev C := Rat × Rat

def product (a b : C) : C := (a.1*b.1-a.2*b.2, a.1*b.2+a.2*b.1)

def ideal (c s : Rat) (old peer phase : C) : C :=
  let rotated := product (0,-s) (product phase peer)
  (c*old.1+rotated.1, c*old.2+rotated.2)

-- Algebra of the two actual SoA writes, given the phase of the peer.
def sourceWrite (c s : Rat) (old peer phase : C) : C :=
  let r := s*phase.2
  let i := -s*phase.1
  (c*old.1 + r*peer.1-i*peer.2, c*old.2+r*peer.2+i*peer.1)

theorem both_complex_writes (c s : Rat) (a b p q : C) :
    (sourceWrite c s a b q, sourceWrite c s b a p) = (ideal c s a b q, ideal c s b a p) := by
  rcases a with ⟨ar,ai⟩
  rcases b with ⟨br,bi⟩
  rcases p with ⟨pr,pi⟩
  rcases q with ⟨qr,qi⟩
  simp [sourceWrite, ideal, product]
  grind

theorem zero_mask_write (c s : Rat) (ar ai phaseR phaseI : Rat) :
    product (c+s*phaseI, -s*phaseR) (ar,ai) = ideal c s (ar,ai) (ar,ai) (phaseR,phaseI) := by
  simp [ideal, product]
  grind

-- A common flip mask gives the same pair. The low Y-count bit selects
-- its axis, while the high bit and the two site parities give the sign.
theorem axis_and_sign (ys : BitVec 2) (y z : Bool) :
    sourcePower (ys, y, z) =
      (if ys.getLsbD 0 then 1 else 0) +
      (if ys.getLsbD 1 ^^ y ^^ z then 2 else 0) := by
  unfold sourcePower
  bv_decide

theorem anchor_clear (i mask anchor : BitVec 32) (owner : i &&& anchor = 0) :
    i &&& (mask &&& ~~~anchor) = i &&& mask := by bv_decide

theorem selector_xor (i mask first : BitVec 32) :
    parity (i &&& (mask ^^^ first)) 32 =
      (parity (i &&& mask) 32 ^^ parity (i &&& first) 32) := by
  have linear (a b : BitVec 32) (n : Nat) :
      parity (a ^^^ b) n = (parity a n ^^ parity b n) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      simp only [parity, ih, BitVec.getLsbD_xor]
      generalize parity a n = x
      generalize parity b n = y
      cases x <;> cases y <;> cases a.getLsbD n <;> cases b.getLsbD n <;> decide
  have h : i &&& (mask ^^^ first) = ((i &&& mask) ^^^ (i &&& first)) := by bv_decide
  rw [h, linear]

theorem relative_sign (i first mask : BitVec 32) :
    (parity (i &&& (mask ^^^ first)) 32 ^^ parity (i &&& first) 32) =
    parity (i &&& mask) 32 := by
  rw [selector_xor]
  cases parity (i &&& first) 32 <;> cases parity (i &&& mask) 32 <;> decide

abbrev Coeff := Rat × Rat × Rat × Rat
abbrev Turn := Bool × Rat × Rat

def sumC (a b : C) : C := (a.1+b.1, a.2+b.2)

def matrixAction (m : Coeff) (v : C × C) : C × C :=
  let (r,x,y,z) := m
  let (a,b) := v
  (sumC (product (r,z) a) (product (-y,-x) b),
   sumC (product (y,-x) a) (product (r,-z) b))

def single (t : Turn) (v : C × C) : C × C :=
  let (odd,c,s) := t
  let (a,b) := v
  if odd then (ideal c s a b (0,-1), ideal c s b a (0,1))
  else (ideal c s a b (1,0), ideal c s b a (1,0))

def step (m : Coeff) (t : Turn) : Coeff :=
  let (r,x,y,z) := m
  let (odd,c,s) := t
  leftCompose odd c s r x y z

theorem left_action (m : Coeff) (t : Turn) (v : C × C) :
    matrixAction (step m t) v = single t (matrixAction m v) := by
  rcases m with ⟨r,x,y,z⟩
  rcases v with ⟨⟨ar,ai⟩,br,bi⟩
  rcases t with ⟨odd,c,s⟩
  cases odd <;> simp [matrixAction, step, leftCompose, single, sumC, ideal, product] <;> grind

theorem run_action (turns : List Turn) (v : C × C) :
    matrixAction (turns.foldl step (1,0,0,0)) v =
      turns.foldl (fun a t => single t a) v := by
  have aux (ts : List Turn) (m : Coeff) :
      matrixAction (ts.foldl step m) v =
        ts.foldl (fun a t => single t a) (matrixAction m v) := by
    induction ts generalizing m with
    | nil => rfl
    | cons t rest ih => rw [List.foldl_cons, ih, left_action, List.foldl_cons]
  rw [aux]
  have id : matrixAction (1,0,0,0) v = v := by
    rcases v with ⟨⟨ar,ai⟩,br,bi⟩
    simp [matrixAction, sumC, product] <;> grind
  rw [id]

theorem run_chunks_action (chunks : List (List Turn)) (v : C × C) :
    chunks.foldl (fun a ts => matrixAction (ts.foldl step (1,0,0,0)) a) v =
      chunks.flatten.foldl (fun a t => single t a) v := by
  induction chunks generalizing v with
  | nil => rfl
  | cons turns rest ih =>
    rw [List.foldl_cons, run_action, ih, List.flatten_cons, List.foldl_append]

def swapSign (m : Coeff) : Coeff :=
  let (r,x,y,z) := m
  (r,-x,-y,z)

def negateTurn (t : Turn) : Turn := (t.1,t.2.1,-t.2.2)

theorem common_sign (turns : List Turn) (m : Coeff) :
    (turns.map negateTurn).foldl step (swapSign m) = swapSign (turns.foldl step m) := by
  induction turns generalizing m with
  | nil => rfl
  | cons t rest ih =>
    have h : step (swapSign m) (negateTurn t) = swapSign (step m t) := by
      rcases m with ⟨r,x,y,z⟩
      rcases t with ⟨odd,c,s⟩
      cases odd <;> simp [step, swapSign, negateTurn, leftCompose] <;> grind
    rw [List.map_cons, List.foldl_cons, h, ih, List.foldl_cons]

def normSq (m : Coeff) : Rat :=
  let (r,x,y,z) := m
  r*r+x*x+y*y+z*z

theorem step_norm (m : Coeff) (odd : Bool) (c s : Rat) :
    normSq (step m (odd,c,s)) = (c*c+s*s) * normSq m := by
  rcases m with ⟨r,x,y,z⟩
  cases odd <;> simp [normSq, step, leftCompose] <;> grind

theorem small_correction (r x y z : Rat) (unit : r*r+x*x+y*y+z*z = 1)
    (near : 1/2 < r) :
    1 + (-(x*x+y*y+z*z))/(1+r) = r := by
  have nonzero : 1+r ≠ 0 := by grind
  have eq : -(x*x+y*y+z*z) = (r-1)*(1+r) := by grind
  rw [eq, Rat.mul_div_cancel nonzero]
  grind

theorem run_writes (base d x y z ar ai br bi : Rat) :
    runWrites base d x y z ar ai br bi =
      matrixAction (base+d,x,y,z) ((ar,ai),(br,bi)) := by
  simp [runWrites, matrixAction, sumC, product]
  grind

#print axioms axis_and_sign
#print axioms anchor_clear
#print axioms selector_xor
#print axioms relative_sign
#print axioms run_action
#print axioms run_chunks_action
#print axioms common_sign
#print axioms step_norm
#print axioms small_correction
#print axioms run_writes

#print axioms live_mask_membership
#print axioms cuda_mask_membership
#print axioms cuda_angles_and_slots
#print axioms mask_phase
#print axioms lane_parity
#print axioms joined_parity
#print axioms pair_indices
#print axioms both_complex_writes
#print axioms zero_mask_write
end MetalPauliRotation
