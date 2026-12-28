import CpuMixedSchedule
import NativeScalarCpu

/-! Width-independent map for the live CPU f32 and f64 CNOT/Toffoli/SWAP loops.
The extractor requires the full owned-pair loop on both writable planes.
In the interpretation, slice.swap swaps the given in-range locations,
each distinct plane has 2^n entries, and its mask is the validated bit. -/
namespace CpuMixedSource

open CpuMixedSchedule

private theorem low_zero (x q : Nat) :
    decide (((x >>> q) &&& 1) = 0) = !decide (((x >>> q) &&& 1) = 1) := by
  have h := Nat.and_two_pow_sub_one_eq_mod (x >>> q) 1
  change ((x >>> q) &&& 1) = (x >>> q) % 2 at h
  rw [h]
  have bound := Nat.mod_lt (x >>> q) (by decide : 0 < 2)
  have alternatives : (x >>> q) % 2 = 0 ∨ (x >>> q) % 2 = 1 := by omega
  rcases alternatives with zero | one <;> simp [*]

theorem cnot_owner (c t x : Nat) :
    NativeScalarCpu.cnotOwner c t x = cpuCnotOwner c t x := by
  simp only [NativeScalarCpu.cnotOwner, cpuCnotOwner, low_zero]

theorem swap_owner (a b x : Nat) :
    NativeScalarCpu.swapOwner a b x = cpuSwapOwner a b x := by
  simp only [NativeScalarCpu.swapOwner, cpuSwapOwner, low_zero]

private theorem replace_owned_peer {I V : Type*} [DecidableEq I]
    (realPeer referencePeer : I → I) (owner : I → Bool)
    (same : ∀ i, owner i = true → realPeer i = referencePeer i) :
    @pairStore I V _ realPeer owner = pairStore referencePeer owner := by
  funext memory index output
  by_cases h : owner index = true
  · simp [pairStore, h, same index h]
  · simp [pairStore, h]

def cnotPeer (t : Fin n) (x : Basis n) : Basis n :=
  ⟨NativeScalarCpu.cnotPeer t.val x.val,
    Nat.or_lt_two_pow x.isLt (Nat.pow_lt_pow_right (by decide) t.isLt)⟩

def swapPeer (a b : Fin n) (x : Basis n) : Basis n :=
  ⟨NativeScalarCpu.swapPeer a.val b.val x.val,
    Nat.xor_lt_two_pow x.isLt (Nat.or_lt_two_pow
      (Nat.pow_lt_pow_right (by decide) a.isLt) (Nat.pow_lt_pow_right (by decide) b.isLt))⟩

theorem native_cnot {n : Nat} (c t : Fin n) (different : t.val ≠ c.val)
    (memory : Basis n → V) (x : Basis n) :
    (List.finRange (2^n)).foldl
      (pairStore (cnotPeer t) (fun i => NativeScalarCpu.cnotOwner c.val t.val i.val)) memory x =
      memory (cnot c t different x) := by
  have guard : (fun i : Basis n => NativeScalarCpu.cnotOwner c.val t.val i.val) =
      fun i => cpuCnotOwner c.val t.val i.val := by
    funext i
    exact cnot_owner c.val t.val i.val
  rw [guard, replace_owned_peer (cnotPeer t) (cnot c t different)]
  · exact full_cnot_loop c t different memory x
  · intro i select
    exact Fin.ext (owned_cnot_peer c.val t.val i.val select)

theorem native_swap {n : Nat} (a b : Fin n) (different : a.val ≠ b.val)
    (memory : Basis n → V) (x : Basis n) :
    (List.finRange (2^n)).foldl
      (pairStore (swapPeer a b) (fun i => NativeScalarCpu.swapOwner a.val b.val i.val)) memory x =
      memory (swap a b different x) := by
  have guard : (fun i : Basis n => NativeScalarCpu.swapOwner a.val b.val i.val) =
      fun i => cpuSwapOwner a.val b.val i.val := by
    funext i
    exact swap_owner a.val b.val i.val
  rw [guard, replace_owned_peer (swapPeer a b) (swap a b different)]
  · exact full_swap_loop a b different memory x
  · intro i select
    exact Fin.ext (owned_swap_peer a.val b.val i.val select)

-- Apply the same proven source interpretation independently to both
-- real and imaginary memories; a cast, shuffle or recomputation is absent.
theorem cnot_is_exact_barrier {n : Nat} (c t : Fin n) (different : t.val ≠ c.val)
    (memory : State n) (output : Cell n) :
    (List.finRange (2^n)).foldl
      (pairStore (cnotPeer t) (fun i => NativeScalarCpu.cnotOwner c.val t.val i.val))
      (fun i => memory (i, output.2)) output.1 =
      GateRoundoff.act (barrier (cnot c t different)) memory output := by
  rw [native_cnot c t different, barrier_reads_same_plane]
  rfl

theorem toffoli_is_exact_barrier {n : Nat} (a b t : Fin n) (apart : t.val ∉ [a.val, b.val])
    (memory : State n) (output : Cell n) :
    (List.finRange (2^n)).foldl
      (pairStore (cnotPeer t) (fun i => NativeScalarCpu.toffoliOwner a.val b.val t.val i.val))
      (fun i => memory (i, output.2)) output.1 =
      GateRoundoff.act (barrier (controlledX [a.val, b.val] t apart)) memory output := by
  have guard : (fun i : Basis n => NativeScalarCpu.toffoliOwner a.val b.val t.val i.val) =
      fun i => BasisPermutation.owner [a.val, b.val] t.val i.val := by
    funext i
    simp only [NativeScalarCpu.toffoliOwner, low_zero]
    simp [BasisPermutation.owner, BasisPermutation.enabled]
  rw [guard, replace_owned_peer (cnotPeer t) (controlledX [a.val, b.val] t apart)]
  · rw [full_controlled_loop, barrier_reads_same_plane]
    rfl
  · intro i selected
    exact Fin.ext (BasisPermutation.controlled_owned_peer selected)

#print axioms toffoli_is_exact_barrier

theorem swap_is_exact_barrier {n : Nat} (a b : Fin n) (different : a.val ≠ b.val)
    (memory : State n) (output : Cell n) :
    (List.finRange (2^n)).foldl
      (pairStore (swapPeer a b) (fun i => NativeScalarCpu.swapOwner a.val b.val i.val))
      (fun i => memory (i, output.2)) output.1 =
      GateRoundoff.act (barrier (swap a b different)) memory output := by
  rw [native_swap a b different, barrier_reads_same_plane]
  rfl

#print axioms cnot_is_exact_barrier
#print axioms swap_is_exact_barrier

end CpuMixedSource
