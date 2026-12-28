import NativeMetalEntry

namespace MetalEntry
open MetalAction MetalInterval MetalOrigin FusedMetal FusedMetal.Wide

-- The library sine and cosine are interpreted only at their actual arguments.
-- The binary64 constant is 0x3fe6a09e667f3bcd.
structure Arithmetic where
  double : Rat → Rat
  cast : Rat → Rat
  sinCos : Rat → C

def invRoot : Rat := 6369051672525773 / 9007199254740992

def narrow (f : Rat → Rat) (z : C) : C := (f z.1, f z.2)

-- Validated matrices retain their original planes for the strict-zero test.
structure Payload where
  re : Nat → Rat
  im : Nat → Rat
  double : Bool

def Payload.atCell (m : Payload) (k : Nat) : C := (m.re k, m.im k)
def Payload.stored (m : Payload) (a : Arithmetic) (k : Nat) :=
  if m.double then narrow a.cast (m.atCell k) else m.atCell k

def strict (dim : Nat) (m : State) :=
  (List.range dim).all fun r => (List.range dim).all fun c =>
    r == c || m (r*dim+c) == (0,0)

theorem strict_iff (dim : Nat) (m : State) :
    strict dim m = true ↔ ∀ r < dim, ∀ c < dim, r ≠ c → m (r*dim+c) = (0,0) := by
  simp [strict, List.all_eq_true]
  grind

def asPair (m : State) : Matrix := fun r c => m (2*r.toNat + c.toNat)

def mask (qs : List Nat) : Mask := qs.foldl (fun z q => z ||| (1 <<< q)) 0

def allZ (sites : Sites) := sites.all fun (_,ax) =>
  match ax with | .z => true | _ => false

inductive Source where
  | named (target : Nat) (kind : Named)
  | global (phi : Rat)
  | cz (control target : Nat)
  | cnot (control target : Nat) (apart : target ≠ control)
  | toffoli (a b target : Nat) (apart : target ∉ [a,b])
  | swap (a b : Nat) (apart : a ≠ b)
  | pauli (sites : Sites)
  | rotation (sites : Sites) (angle : Rat)
  | controlled (cs : List Nat) (q : Nat) (apart : q ∉ cs) (matrix : State)
  | unitary (qs : List Nat) (unique : qs.Nodup) (live : qs ≠ []) (payload : Payload)

def classify (a : Arithmetic) (fused : Bool) : Source → Gate
  | .named q k =>
    let m := fun r c => narrow a.cast (coefficients a.double a.sinCos invRoot k r c)
    if fused && eligible k then .phase (.single q m) else .pair (q,m)
  | .global phi =>
    let (s,c) := narrow a.cast (a.sinCos phi)
    if fused then .phase (.global (c,s)) else .barrier (.pair (0,cells (c,s) zero zero (c,s)))
  | .cz q t => if fused then .phase (.cz q t) else .barrier (.cz q t)
  | .cnot c q h => .barrier (.toggle [c] q (by simpa) (by simp))
  | .toffoli c d q h => .barrier (.toggle [c,d] q h (by simp))
  | .swap q t h => .barrier (.swap q t h)
  | .pauli sites =>
    if fused && allZ sites then .phase (.word (mask (sites.map Prod.fst))) else .word sites
  | .rotation sites angle =>
    let (s,c) := narrow a.cast (a.sinCos (a.double (angle / 2)))
    if fused && allZ sites then .phase (.rotation (mask (sites.map Prod.fst)) c s)
    else .barrier (.rotation sites c s)
  | .controlled cs q h m =>
    let v := narrow a.cast ∘ m
    if fused && strict 2 m then .phase (.controlled (mask cs) q (asPair v))
    else .barrier (.control cs q h (fun r c => v (2*r.val+c.val)))
  | .unitary qs unique _ m =>
    match qs, unique with
    | [q], _ =>
      let v := asPair (m.stored a)
      if fused && strict 2 m.atCell then .phase (.single q v) else .pair (q,v)
    | [q,t], h =>
      if fused && strict 4 m.atCell then .phase (.two q t (m.stored a))
      else .barrier (.two q t (by simpa using h) (m.stored a))
    | rest, _ => .barrier (.unitary rest (m.stored a))

inductive Start (len : Nat) where
  | zero
  | basis (i : Fin len)
  | vector (re im : Fin len → Rat)

structure Circuit where
  n : Nat
  gates : List Source
  fused : Bool
  initial : Start (2^n)

def build (a : Arithmetic) (c : Circuit) : Plan :=
  ⟨c.gates.map (classify a c.fused), c.fused, 2^c.n⟩

def input (c : Circuit) : State := fun i =>
  match c.initial with
  | .zero => if i = 0 then one else zero
  | .basis j => if i = j.val then one else zero
  | .vector re im => if h : i < 2^c.n then (re ⟨i,h⟩,im ⟨i,h⟩) else zero

theorem strict_before_cast (a : Arithmetic) (q : Nat) (m : Payload)
    (off : m.atCell 1 ≠ (0,0) ∨ m.atCell 2 ≠ (0,0)) :
    classify a true (.unitary [q] (by simp) (by simp) m) = .pair (q,asPair (m.stored a)) := by
  have disabled : strict 2 m.atCell = false := by
    cases h : strict 2 m.atCell with
    | false => rfl
    | true =>
      have t := (strict_iff _ _).mp h
      exfalso
      exact off.elim (fun e => e (t 0 (by decide) 1 (by decide) (by decide)))
        (fun e => e (t 1 (by decide) 0 (by decide) (by decide)))
  simp [classify, disabled]

theorem named_diagonal (a : Arithmetic) (k : Named) (enabled : eligible k = true)
    (castZero : a.cast 0 = 0) :
    let m := coefficients a.double a.sinCos invRoot k
    narrow a.cast (m false true) = zero ∧ narrow a.cast (m true false) = zero := by
  cases k <;> simp [eligible, coefficients, cells, narrow, zero, castZero] at enabled ⊢

theorem mask_bit (qs : List Nat) (k : Nat) (live : k < 64) :
    (mask qs).getLsbD k = true ↔ k ∈ qs := by
  suffices h : ∀ z : Mask,
      (qs.foldl (fun (m : Mask) q => m ||| (1 <<< q)) z).getLsbD k = true ↔
        z.getLsbD k = true ∨ k ∈ qs by simpa [mask] using h 0
  induction qs with
  | nil => simp
  | cons q qs ih =>
    intro z
    rw [List.foldl_cons, ih]
    have bit : (BitVec.ofNat 64 (1 <<< q)).getLsbD k = decide (k = q) := by
      rw [BitVec.getLsbD_ofNat, Nat.one_shiftLeft, Nat.testBit_two_pow]
      simp [live, eq_comm]
    simp only [BitVec.getLsbD_or, Bool.or_eq_true, List.mem_cons, or_assoc]
    rw [show ((↑(1 <<< q : Nat) : Mask).getLsbD k) = decide (k = q) from bit, decide_eq_true_eq]

theorem all_z (sites : Sites) :
    allZ sites = true ↔ ∀ p ∈ sites, p.2 = .z := by
  rw [allZ,List.all_eq_true]
  apply forall_congr'
  intro p
  cases p with | mk q ax => cases ax <;> simp

-- Separate checks on the projected Rust arms: axis signs, rotation
-- direction and the argument order of the two independent U3 phases.
theorem axes (a : Arithmetic) (ax : MetalPauliRotation.Axis) :
    coefficients a.double a.sinCos invRoot
      (match ax with | .x => .X | .y => .Y | .z => .Z) = axisMatrix ax := by
  funext r c
  cases ax <;> cases r <;> cases c <;> rfl

theorem rotation_signs (a : Arithmetic) (t : Rat) :
    let (s,c) := a.sinCos (a.double (t/2))
    let f := coefficients a.double a.sinCos invRoot
    f (.Rx t) = cells (c,0) (0,-s) (0,-s) (c,0) ∧
    f (.Ry t) = cells (c,0) (-s,0) (s,0) (c,0) ∧
    f (.Rz t) = cells ((a.sinCos (-(a.double (t/2)))).swap) zero zero (c,s) :=
  ⟨rfl,rfl,rfl⟩

theorem u3_order (a : Arithmetic) (t p l : Rat) :
    let (s,c) := a.sinCos (a.double (t/2))
    let (sp,cp) := a.sinCos p
    let (sl,cl) := a.sinCos l
    let r := a.double
    coefficients r a.sinCos invRoot (.U3 t p l) =
      cells (c,0) (r (-cl*s),r (-sl*s)) (r (cp*s),r (sp*s))
        (r (r (r (cp*cl) - r (sp*sl))*c),r (r (r (sp*cl) + r (cp*sl))*c)) := rfl

theorem from_circuit (a : Arithmetic) (c : Circuit) (dev : Boundary H E) (owners : Owners H)
    (out : Live State H) (ok : execute dev (build a c) ⟨input c,owners⟩ = .ok out) :
    out.value = c.gates.foldl (fun x g => gate act view x (classify a c.fused g)) (input c) := by
  simpa only [build, List.foldl_map] using
    (sequence dev (build a c) ⟨input c,owners⟩).2 out ok

#print axioms axes
#print axioms rotation_signs
#print axioms u3_order
#print axioms mask_bit
#print axioms strict_before_cast
#print axioms named_diagonal
#print axioms from_circuit
end MetalEntry
