import CpuShotTrace
import EmittedKey

namespace CpuClassicalAdmission
open CpuShotTrace Aeneas Aeneas.Std QulombM011.M011 PackedBitBridge

-- Existing builder diagnostics, not classes derived from a corpus of outputs.
inductive Refusal where
  | shape | duplicate | qubit (index : Nat) | classical | outcomeWidth
  deriving DecidableEq

-- The validated lists keep their original positions. Seen lists are only a
-- check for duplicates: neither sorting nor deduplication feeds the snapshot.
def visit (qubits clbits : Nat) (seenQ seenC : List Nat) :
    List (Nat × Nat) → Except Refusal Unit
  | [] => .ok ()
  | (q,c) :: rest =>
    if q ∈ seenQ ∨ c ∈ seenC then .error .duplicate
    else if qubits ≤ q then .error (.qubit q)
    else if !sourceCbitOK c clbits then .error .classical
    else visit qubits clbits (q :: seenQ) (c :: seenC) rest

def validate (qubits clbits maxArity : Nat) (targets cbits : List Nat) : Except Refusal Unit :=
  if targets.isEmpty ∨ targets.length ≠ cbits.length then .error .shape
  else match visit qubits clbits [] [] (targets.zip cbits) with
    | .error e => .error e
    | .ok _ => if maxArity ≤ targets.length then .error .outcomeWidth else .ok ()

-- These projections expose the Rust checked parameter and branch, whereas
-- the specifications below use the mathematical half-open width.
theorem cbit_guard_is_strict (dest width : Nat) :
    sourceCbitOK dest width = decide (dest < width) := rfl

-- Both snapshots use successful Vec copies of the same ordered pair.
theorem snapshot_preserves_order (targets cbits : List Nat) :
    sourceSnapshot targets cbits = (targets, cbits) := rfl

theorem limb_guard_is_checked (width limit : Nat) :
    sourceLimbCount width limit =
      if width + 63 ≤ limit then some ((width + 63) / 64) else none := rfl

-- The branch order comes from the live pinned Rust measurement arm, not
-- from the order of conditionals in visit. Test reached competing refusals
-- for arbitrary prior entries, targets and classical destinations.
private def reachedRefusal (qubits clbits q c : Nat) (seenQ seenC : List Nat) :
    Nat → Option Refusal
  | 0 => if q ∈ seenQ ∨ c ∈ seenC then some .duplicate else none
  | 1 => if qubits ≤ q then some (.qubit q) else none
  | 2 => if !sourceCbitOK c clbits then some .classical else none
  | _ => none

theorem reached_checks_match_source (qubits clbits q c : Nat)
    (seenQ seenC : List Nat) (tail : List (Nat × Nat)) :
    visit qubits clbits seenQ seenC ((q,c) :: tail) =
      match sourceAdmissionOrder.findSome? (reachedRefusal qubits clbits q c seenQ seenC) with
      | some why => .error why
      | none => visit qubits clbits (q :: seenQ) (c :: seenC) tail := by
  by_cases duplicate : q ∈ seenQ ∨ c ∈ seenC
  · simp [visit, sourceAdmissionOrder, reachedRefusal, duplicate]
  by_cases target : qubits ≤ q
  · simp [visit, sourceAdmissionOrder, reachedRefusal, duplicate, target]
  · by_cases classical : sourceCbitOK c clbits
    · simp [visit, sourceAdmissionOrder, reachedRefusal, duplicate, target, classical]
    · simp [visit, sourceAdmissionOrder, reachedRefusal, duplicate, target, classical]

-- Exposing the existing native typed failure; this branch is reached only
-- after the preceding entries and this entry's duplicate and target checks.
theorem reached_cbit_at_width_refuses (qubits clbits q : Nat)
    (seenQ seenC : List Nat) (tail : List (Nat × Nat))
    (fresh : q ∉ seenQ ∧ clbits ∉ seenC) (target : q < qubits) :
    visit qubits clbits seenQ seenC ((q,clbits) :: tail) = .error .classical := by
  rw [reached_checks_match_source]
  simp [sourceAdmissionOrder, reachedRefusal, fresh.1, fresh.2, Nat.not_le.mpr target,
    cbit_guard_is_strict]

-- Require the checked rejection, rather than only the theorem name.
example (qubits clbits q : Nat) (seenQ seenC : List Nat) (tail : List (Nat × Nat))
    (fresh : q ∉ seenQ ∧ clbits ∉ seenC) (target : q < qubits) :
    visit qubits clbits seenQ seenC ((q,clbits) :: tail) = .error .classical :=
  reached_cbit_at_width_refuses qubits clbits q seenQ seenC tail fresh target

private theorem visited (qubits clbits : Nat) (seenQ seenC : List Nat)
    (rows : List (Nat × Nat)) (ok : visit qubits clbits seenQ seenC rows = .ok ()) :
    (∀ p ∈ rows, p.1 < qubits ∧ p.2 < clbits) ∧
      (seenQ ++ rows.map Prod.fst).Nodup ∧ (seenC ++ rows.map Prod.snd).Nodup ↔
    seenQ.Nodup ∧ seenC.Nodup := by
  induction rows generalizing seenQ seenC with
  | nil => simp
  | cons pair rest ih =>
    obtain ⟨q,c⟩ := pair
    simp only [visit, cbit_guard_is_strict] at ok
    split at ok
    · contradiction
    rename_i separate
    split at ok
    · contradiction
    rename_i qLt
    have qok : q < qubits := by omega
    by_cases cok : c < clbits
    · simp [cok] at ok

      have qFresh : q ∉ seenQ := fun h => separate (Or.inl h)
      have cFresh : c ∉ seenC := fun h => separate (Or.inr h)
      rw [List.map_cons, List.map_cons]
      constructor
      · rintro ⟨_, hq, hc⟩
        exact ⟨List.Nodup.of_append_left hq, List.Nodup.of_append_left hc⟩
      · rintro ⟨hq,hc⟩
        have same := (ih _ _ ok).mpr ⟨List.nodup_cons.mpr ⟨qFresh,hq⟩, List.nodup_cons.mpr ⟨cFresh,hc⟩⟩
        refine ⟨?_, ?_, ?_⟩
        · intro p hp
          rcases List.mem_cons.mp hp with rfl | member
          · exact ⟨qok,cok⟩
          · exact same.1 p member
        · have swapped : List.Perm ((q :: seenQ) ++ rest.map Prod.fst) (seenQ ++ q :: rest.map Prod.fst) := by
            exact List.perm_middle.symm
          exact swapped.nodup_iff.mp same.2.1
        · have swapped : List.Perm ((c :: seenC) ++ rest.map Prod.snd) (seenC ++ c :: rest.map Prod.snd) := by
            exact List.perm_middle.symm
          exact swapped.nodup_iff.mp same.2.2
    · simp [cok] at ok

private theorem zipped (ts cs : List Nat) (size : ts.length = cs.length) :
    (ts.zip cs).map Prod.fst = ts ∧ (ts.zip cs).map Prod.snd = cs := by
  induction ts generalizing cs with
  | nil => cases cs <;> simp_all
  | cons t ts ih =>
    cases cs with
    | nil => simp at size
    | cons c cs =>
      obtain ⟨a,b⟩ := ih cs (by simpa using size)
      simp [a,b]

theorem accepted (qubits clbits maxArity : Nat) (targets cbits : List Nat)
    (ok : validate qubits clbits maxArity targets cbits = .ok ()) :
    targets ≠ [] ∧ targets.length = cbits.length ∧ cbits.length < maxArity ∧
      targets.Nodup ∧ cbits.Nodup ∧
      (∀ q ∈ targets, q < qubits) ∧ (∀ c ∈ cbits, c < clbits) := by
  unfold validate at ok
  split at ok
  · contradiction
  rename_i shape
  have len : targets.length = cbits.length := by
    by_contra h; exact shape (Or.inr h)
  have nonempty : targets ≠ [] := by
    intro h; apply shape; simp [h]
  cases good : visit qubits clbits [] [] (targets.zip cbits) with
  | error e => simp [good] at ok
  | ok u =>
    simp [good] at ok
    have harity : targets.length < maxArity := by omega
    obtain ⟨bounds, ndq, ndc⟩ := (visited qubits clbits [] [] _ good).mpr (by simp)
    obtain ⟨qt,cc⟩ := zipped targets cbits len
    have nq : targets.Nodup := by simpa only [List.nil_append, qt] using ndq
    have nc : cbits.Nodup := by simpa only [List.nil_append, cc] using ndc
    refine ⟨nonempty, len, by omega, nq, nc, ?_, ?_⟩
    · intro q h
      rw [← qt] at h
      obtain ⟨p, member, eq⟩ := List.mem_map.mp h
      exact eq ▸ (bounds p member).1
    · intro c h
      rw [← cc] at h
      obtain ⟨p, member, eq⟩ := List.mem_map.mp h
      exact eq ▸ (bounds p member).2

-- From the validated request and actual successful limb calculation, every
-- accepted position reaches an in-range word of an exactly sized allocation.
theorem writer_fits (qubits clbits limit count : Nat) (ts : List Nat)
    (call : WriteCall) (admitted : validate qubits clbits Usize.numBits ts
      (call.1.val.map (fun value => value.val)) = .ok ())
    (sized : sourceLimbCount clbits limit = some count) : CallValid count call := by
  obtain ⟨_, _, arity, _, _, _, bounds⟩ := accepted _ _ _ _ _ admitted
  have words : count = (clbits + 63) / 64 := by
    rw [limb_guard_is_checked] at sized
    split at sized <;> simp_all
  refine ⟨by simpa using arity, ?_⟩
  intro c mem
  have inRange := bounds c.val (List.mem_map.mpr ⟨c, mem, rfl⟩)
  omega

def lastBit (trace : List WriteCall) (i : Nat) : Bool :=
  (((traceWrites trace).reverse.find? (fun w => w.1 == i)).map Prod.snd).getD false

private theorem no_padding_write (qubits clbits : Nat) (trace : List WriteCall)
    (valid : ∀ call ∈ trace, ∃ ts, validate qubits clbits Usize.numBits ts
      (call.1.val.map (fun value => value.val)) = .ok ())
    (write : Nat × Bool) (mem : write ∈ traceWrites trace) : write.1 < clbits := by
  unfold traceWrites at mem
  obtain ⟨call, hcall, hmem⟩ := List.mem_flatMap.mp mem
  obtain ⟨destinations, outcome⟩ := call
  obtain ⟨ts, ok⟩ := valid _ hcall
  obtain ⟨_, _, _, _, _, _, bounds⟩ := accepted _ _ _ _ _ ok
  unfold encodedWrites at hmem
  obtain ⟨⟨dest, j⟩, zip, rfl⟩ := List.mem_map.mp hmem
  have ⟨_, _, member⟩ := List.mem_zipIdx zip
  have hd : dest ∈ destinations.val := by
    rw [member]; exact List.getElem_mem _
  exact bounds _ (List.mem_map.mpr ⟨dest,hd,rfl⟩)

theorem padding_zero (qubits clbits : Nat) (trace : List WriteCall)
    (valid : ∀ call ∈ trace, ∃ ts, validate qubits clbits Usize.numBits ts
      (call.1.val.map (fun value => value.val)) = .ok ()) (i : Nat) (high : clbits ≤ i) :
    lastBit trace i = false := by
  unfold lastBit
  have none : (traceWrites trace).reverse.find? (fun w => w.1 == i) = none := by
    rw [List.find?_eq_none]
    intro w h
    have bound := no_padding_write qubits clbits trace valid w (List.mem_reverse.mp h)
    have hn : w.1 ≠ i := by omega
    simp [hn]
  simp [none]

private theorem render_fits (words : List (BitVec 64)) :
    MeasurementConnection.render words < 2 ^ (64 * words.length) := by
  have limbs : ∀ x ∈ words.map BitVec.toNat, x < 2 ^ 64 := by
    intro x member
    obtain ⟨word, _, rfl⟩ := List.mem_map.mp member
    exact word.isLt
  unfold MeasurementConnection.render
  rw [python_count_key_eq_positional _ limbs]
  clear limbs
  induction words with
  | nil => decide
  | cons word rest ih =>
    simp only [List.map_cons, List.length_cons, positional]
    rw [Nat.mul_succ, Nat.pow_add, Nat.mul_comm (2 ^ (64 * rest.length))]
    have room := Nat.mul_le_mul_left (2 ^ 64) (Nat.succ_le_of_lt ih)
    rw [Nat.mul_succ] at room
    have h := word.isLt
    omega

-- Successful zero initialization and copy preserve source order; this WP
-- uses the actual generated writer, not a second hand-written write loop.
theorem accepted_writes_reach_public_key
    (qubits clbits limit : Nat) (trace : List WriteCall) (initial : Slice U64)
    (valid : ∀ call ∈ trace, ∃ targets, validate qubits clbits Usize.numBits targets
      (call.1.val.map (fun value => value.val)) = .ok ())
    (sized : sourceLimbCount clbits limit = some initial.val.length)
    (zeroed : payload initial = List.replicate initial.val.length 0) :
    replayGeneratedWriter trace initial
      ⦃ out => out.1 = .Ok () ∧ out.2.val.length = initial.val.length ∧
        (∀ i < 64 * initial.val.length,
          (sourceKey 0 0 (payload out.2 |>.map BitVec.toNat)).testBit i = lastBit trace i) ∧
        (∀ i, clbits ≤ i →
          (sourceKey 0 0 (payload out.2 |>.map BitVec.toNat)).testBit i = false) ⦄ := by
  have fits : ∀ call ∈ trace, CallValid initial.val.length call := by
    intro call mem
    obtain ⟨ts, ok⟩ := valid call mem
    exact writer_fits _ _ _ _ ts call ok sized
  apply WP.spec_mono (replay_generated_writer_m011 trace initial fits)
  rintro ⟨tag,final⟩ ⟨success,length,observed⟩
  change final.val.length = initial.val.length at length
  have every (i : Nat) (within : i < 64 * initial.val.length) :
      (sourceKey 0 0 (payload final |>.map BitVec.toNat)).testBit i = lastBit trace i := by
    have withinFinal : i / 64 < (payload final).length := by simp [payload]; omega
    change (MeasurementConnection.render (payload final)).testBit i = _
    rw [MeasurementConnection.render_bit _ _ withinFinal, observed]
    have limb : i / 64 < initial.val.length := by omega
    simp [lastBit, zeroed, bit, limb]
  refine ⟨success,length,every, ?_⟩
  intro i high
  by_cases within : i < 64 * initial.val.length
  · exact (every i within).trans (padding_zero _ _ _ valid i high)
  · have h := render_fits (payload final)
    have hw : (payload final).length = initial.val.length := by simpa [payload] using length
    rw [hw] at h
    exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) (by omega)))

-- The source-linked closure hands the actual copied destinations to the
-- writer. The original measured targets, the accepted cbit list, and the
-- compiled writer's actual Slice stay related, not sorted or reconstructed.
abbrev Handoff := (List Nat × List Nat) × WriteCall

-- Reference reads the original position list, not the translated writer slice.
def sourceOrderBit (rows : List Handoff) (i : Nat) : Bool :=
  (((rows.flatMap fun row =>
    row.1.2.zipIdx.map (fun (c,j) => (c, row.2.2.val.testBit j))).reverse.find?
      (fun w => w.1 == i)).map Prod.snd).getD false

private theorem zipIdx_map {α β γ : Type} (f : α → β) (g : β × Nat → γ)
    (xs : List α) (start : Nat) :
    (xs.zipIdx start).map (fun (x,k) => g (f x,k)) = ((xs.map f).zipIdx start).map g := by
  induction xs generalizing start with
  | nil => rfl
  | cons x xs ih => simp [List.zipIdx_cons, ih]

private theorem sourceOrderBit_eq (rows : List Handoff) (i : Nat)
    (ordered : ∀ row ∈ rows, row.2.1.val.map (fun value => value.val) = row.1.2) :
    lastBit (rows.map Prod.snd) i = sourceOrderBit rows i := by
  have same : traceWrites (rows.map Prod.snd) = rows.flatMap fun row =>
      row.1.2.zipIdx.map (fun (c,j) => (c, row.2.2.val.testBit j)) := by
    simp only [traceWrites, List.flatMap_map]
    apply List.flatMap_congr
    intro row member
    unfold encodedWrites
    rw [zipIdx_map (fun value : Usize => value.val)
      (fun p => (p.1, row.2.2.val.testBit p.2)) row.2.1.val 0, ordered row member]
  simp only [lastBit, sourceOrderBit, same]

theorem measured_public_bits
    (qubits clbits limit : Nat) (calls : List Handoff) (initial : Slice U64)
    (bound : ∀ row ∈ calls,
      validate qubits clbits Usize.numBits row.1.1 row.1.2 = .ok () ∧
        row.2.1.val.map (fun value => value.val) =
          (sourceSnapshot (sourceSnapshot row.1.1 row.1.2).1
            (sourceSnapshot row.1.1 row.1.2).2).2)
    (sized : sourceLimbCount clbits limit = some initial.val.length)
    (zeroed : payload initial = List.replicate initial.val.length 0) :
    replayGeneratedWriter (calls.map Prod.snd) initial
      ⦃ out => out.1 = .Ok () ∧ out.2.val.length = initial.val.length ∧
        (∀ i < 64 * initial.val.length,
          (sourceKey 0 0 (payload out.2 |>.map BitVec.toNat)).testBit i =
            sourceOrderBit calls i) ∧
        (∀ i, clbits ≤ i →
          (sourceKey 0 0 (payload out.2 |>.map BitVec.toNat)).testBit i = false) ⦄ := by
  have ordered : ∀ row ∈ calls, row.2.1.val.map (fun value => value.val) = row.1.2 := by
    intro row member
    simpa only [snapshot_preserves_order] using (bound row member).2
  have valid : ∀ call ∈ calls.map Prod.snd, ∃ ts, validate qubits clbits Usize.numBits ts
      (call.1.val.map (fun value => value.val)) = .ok () := by
    intro call member
    obtain ⟨row,hrow,rfl⟩ := List.mem_map.mp member
    exact ⟨row.1.1, by simpa only [ordered row hrow] using (bound row hrow).1⟩
  apply WP.spec_mono (accepted_writes_reach_public_key qubits clbits limit _ initial valid sized zeroed)
  intro out done
  simpa only [sourceOrderBit_eq calls _ ordered] using done

-- Require the public observation type, not merely an axiom print or name.
example (qubits clbits limit : Nat) (calls : List Handoff) (initial : Slice U64)
    (bound : ∀ row ∈ calls,
      validate qubits clbits Usize.numBits row.1.1 row.1.2 = .ok () ∧
        row.2.1.val.map (fun value => value.val) =
          (sourceSnapshot (sourceSnapshot row.1.1 row.1.2).1
            (sourceSnapshot row.1.1 row.1.2).2).2)
    (sized : sourceLimbCount clbits limit = some initial.val.length)
    (zeroed : payload initial = List.replicate initial.val.length 0) :
    replayGeneratedWriter (calls.map Prod.snd) initial
      ⦃ out => out.1 = .Ok () ∧ out.2.val.length = initial.val.length ∧
        (∀ i < 64 * initial.val.length,
          (sourceKey 0 0 (payload out.2 |>.map BitVec.toNat)).testBit i =
            sourceOrderBit calls i) ∧
        (∀ i, clbits ≤ i →
          (sourceKey 0 0 (payload out.2 |>.map BitVec.toNat)).testBit i = false) ⦄ :=
  measured_public_bits qubits clbits limit calls initial bound sized zeroed

#print axioms reached_cbit_at_width_refuses
#print axioms measured_public_bits
end CpuClassicalAdmission
