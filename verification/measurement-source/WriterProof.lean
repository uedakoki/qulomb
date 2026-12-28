import Std
import Measurement
import Writer.Funs


namespace PackedBitBridge

def writeLimb (word : BitVec 64) (offset : Nat) (v : Bool) : BitVec 64 :=
  let mask := (1 : BitVec 64) <<< offset
  if v then word ||| mask else word &&& ~~~mask

theorem writeLimb_bit (word : BitVec 64) (offset j : Nat) (hj : j < 64) (v : Bool) :
    (writeLimb word offset v).getLsbD j =
      if offset = j then v else word.getLsbD j := by
  have maskBit : (((1 : BitVec 64) <<< offset).getLsbD j) = decide (offset = j) := by
    rw [BitVec.getLsbD_shiftLeft]
    by_cases h : offset = j
    · subst j
      simp [hj]
    · have he : ¬(offset ≤ j ∧ j - offset = 0) := by omega
      rw [decide_eq_false h]
      by_cases b : offset ≤ j <;> simp_all
  cases v
  · unfold writeLimb
    simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_and, BitVec.getLsbD_not, maskBit, hj, decide_true, Bool.true_and]
    by_cases h : offset = j <;> simp [h]
  · unfold writeLimb
    simp only [↓reduceIte, BitVec.getLsbD_or, maskBit]
    by_cases h : offset = j <;> simp [h]

def bit (words : List (BitVec 64)) (i : Nat) : Bool :=
  (words[i / 64]?.getD 0).getLsbD (i % 64)

def writeOne (words : List (BitVec 64)) (w : Nat × Bool) : List (BitVec 64) :=
  let index := w.1 / 64
  let old := words[index]?.getD 0
  words.set index (writeLimb old (w.1 % 64) w.2)

theorem writeOne_bit (words : List (BitVec 64)) (w : Nat × Bool) (i : Nat)
    (hw : w.1 / 64 < words.length) :
    bit (writeOne words w) i = if w.1 = i then w.2 else bit words i := by
  unfold writeOne bit
  by_cases h : w.1 / 64 = i / 64
  · have hi : i / 64 < words.length := h ▸ hw
    simp only [List.getElem?_set, h, hi, ↓reduceIte]
    simp only [Option.getD_some, writeLimb_bit _ _ _ (Nat.mod_lt _ (by decide : 0 < 64))]
    have hrem : w.1 % 64 = i % 64 ↔ w.1 = i := by
      constructor
      · intro h'
        have h1 := Nat.div_add_mod w.1 64
        have h2 := Nat.div_add_mod i 64
        omega
      · intro h'; simp [h']
    simp [hrem]
  · have hne : w.1 ≠ i := fun h' => h (congrArg (· / 64) h')
    simp [h, hne]

theorem fold_refines (words : List (BitVec 64)) (writes : List (Nat × Bool))
    (h : ∀ w ∈ writes, w.1 / 64 < words.length) (i : Nat) :
    bit (writes.foldl writeOne words) i =
      ((writes.reverse.find? (fun w => w.1 == i)).map Prod.snd).getD (bit words i) := by
  rw [← Measurement.classical_last_write_wins]
  induction writes generalizing words with
  | nil => rfl
  | cons w ws ih =>
    rw [List.foldl_cons, Measurement.applyClassicalWrites, List.foldl_cons]
    rw [ih (writeOne words w)]
    · congr 1
      funext j
      rw [writeOne_bit words w j (h w (by simp))]
      by_cases hc : w.1 = j <;> simp [hc]
    · intro w' hw'
      simpa [writeOne, List.length_set] using h w' (by simp [hw'])

#print axioms writeLimb_bit
#print axioms fold_refines

end PackedBitBridge

namespace PackedBitBridge

theorem checked_classical_size (n c : Nat) (hc : c < n) :
    c / 64 < (n + 63) / 64 := by omega

theorem extracted_outcome_low_bit (outcome bit : Nat) :
    ((outcome >>> bit) &&& 1 ≠ 0) ↔ outcome.testBit bit = true := by
  rw [Nat.and_one_is_mod]
  have h : (outcome >>> bit).testBit 0 = outcome.testBit bit := by simp
  rw [← h]
  cases k : (outcome >>> bit) % 2
  · simp [Nat.testBit_zero, k]
  · rename_i n
    have k1 : n = 0 := by
      have h0 := Nat.mod_lt (outcome >>> bit) (by decide : 0 < 2)
      omega
    simp [Nat.testBit_zero, k, k1]

#print axioms checked_classical_size
#print axioms extracted_outcome_low_bit
end PackedBitBridge

open Aeneas Aeneas.Std
open QulombM011

private theorem optSomeSet (xs : List α) (i : Nat) (x : α) :
    xs.set_opt i (some x) = xs.set i x := by
  induction xs generalizing i with
  | nil => simp
  | cons fst rest ih => cases i <;> simp [List.set, ih]

theorem writer_generated_body_cont_updates
    (cbits : Slice Usize) (outcome : Usize) (s : Slice U64) (bit : Usize)
    (hb : bit.val < cbits.val.length) (hwidth : cbits.val.length < Usize.numBits)
    (hcapacity : ∀ c ∈ cbits.val, c.val / 64 < s.val.length) :
    simulator.cpu.measurement.write_measurement_outcome_loop.body cbits outcome s bit
      ⦃ r => ∃ s' b', r = .cont (s', b') ∧ b'.val = bit.val + 1 ∧
        s'.val.length = s.val.length ∧
        s'.val.map (fun x : U64 => x.bv) =
          PackedBitBridge.writeOne (s.val.map (fun x : U64 => x.bv))
            ((cbits.val[bit.val]'hb).val, outcome.val.testBit bit.val) ⦄ := by
  unfold simulator.cpu.measurement.write_measurement_outcome_loop.body
  have h : bit < Slice.len cbits := by scalar_tac
  simp only [h, ↓reduceIte]
  step
  have hc : cbit ∈ cbits.val := by
    rw [cbit_post]
    exact List.getElem_mem hb
  have hcap' := hcapacity cbit hc
  step
  have hi1 : i1.val < s.val.length := by omega
  simp [core.slice.Slice.get_mut, List.getElem?_eq_getElem hi1]
  step
  step
  step
  simp [lift]
  have maskBV : mask.bv = (1 : BitVec 64) <<< (cbit.val % 64) := by
    simpa [i2_post] using mask_post1
  have hzero : (i3 &&& 1#usize = 0#usize) ↔ outcome.val.testBit bit.val = false := by
    have heq : (i3 &&& 1#usize).val = 0 ↔ outcome.val.testBit bit.val = false := by
      have hh := PackedBitBridge.extracted_outcome_low_bit outcome.val bit.val
      simp [i3_post] at *
      have hmod := Nat.mod_lt (outcome.val >>> bit.val) (by decide : 0 < 2)
      cases ht : outcome.val.testBit bit.val <;> simp [ht] at hh ⊢ <;> omega
    constructor
    · intro hz
      exact heq.mp (by simpa using congrArg UScalar.val hz)
    · intro hz
      apply UScalar.eq_of_val_eq
      simpa using heq.mpr hz
  split <;> step <;> simp [Slice.set_opt_val_eq, PackedBitBridge.writeOne]
  all_goals
    constructor
    · assumption
    · have hi : (cbits.val[bit.val]'hb).val / 64 < s.val.length := by simpa [cbit_post] using hcap'
      have maskBV' : mask.bv = (1 : BitVec 64) <<< ((cbits.val[bit.val]'hb).val % 64) := by
        simpa [cbit_post] using maskBV
      simp [i1_post, cbit_post, List.getElem?_eq_getElem hi, PackedBitBridge.writeLimb]
      rw [optSomeSet]
      simp only [List.map_set, UScalar.bv_and, UScalar.bv_or, UScalar.bv_not, maskBV']
      first
      | have hf : outcome.val.testBit bit.val = false := hzero.mp (by assumption)
        simp [hf]
      | have ht : outcome.val.testBit bit.val = true := by
          cases eq : outcome.val.testBit bit.val
          · exact False.elim (show False from (by assumption : ¬ (i3 &&& 1#usize = 0#usize)) (hzero.mpr eq))
          · rfl
        simp [ht]

#print axioms writer_generated_body_cont_updates

open Aeneas Aeneas.Std
open QulombM011

theorem writer_generated_body_done_at_end
    (cbits : Slice Usize) (outcome : Usize) (classical : Slice U64)
    (bit : Usize) (h : bit = Slice.len cbits) :
    simulator.cpu.measurement.write_measurement_outcome_loop.body cbits outcome classical bit =
      Result.ok (ControlFlow.done (core.result.Result.Ok (), classical)) := by
  subst bit
  simp [simulator.cpu.measurement.write_measurement_outcome_loop.body]

#print axioms writer_generated_body_done_at_end

open Aeneas Aeneas.Std
open QulombM011

namespace QulombM011.M011

def encodedWrites (cbits : Slice Usize) (outcome : Usize) : List (Nat × Bool) :=
  cbits.val.zipIdx.map (fun (c, i) => (c.val, outcome.val.testBit i))

private theorem encodedWrites_length (cbits : Slice Usize) (outcome : Usize) :
    (encodedWrites cbits outcome).length = cbits.val.length := by simp [encodedWrites]

private theorem encodedWrites_get (cbits : Slice Usize) (outcome : Usize) (i : Nat)
    (h : i < cbits.val.length) :
    (encodedWrites cbits outcome)[i]'(by simpa [encodedWrites_length] using h) =
      ((cbits.val[i]'h).val, outcome.val.testBit i) := by
  simp [encodedWrites, List.getElem_zipIdx]

def payload (s : Slice U64) : List (BitVec 64) := s.val.map (fun x => x.bv)

theorem writer_generated_loop_prefix
    (cbits : Slice Usize) (outcome : Usize) (initial s : Slice U64) (bit : Usize)
    (hwidth : cbits.val.length < Usize.numBits)
    (hcapacity : ∀ c ∈ cbits.val, c.val / 64 < initial.val.length)
    (hb : bit.val ≤ cbits.val.length)
    (hlen : s.val.length = initial.val.length)
    (hpref : payload s =
      ((encodedWrites cbits outcome).take bit.val).foldl PackedBitBridge.writeOne (payload initial)) :
    simulator.cpu.measurement.write_measurement_outcome_loop s cbits outcome bit
      ⦃ res => res.1 = .Ok () ∧ res.2.val.length = initial.val.length ∧
        payload res.2 = (encodedWrites cbits outcome).foldl PackedBitBridge.writeOne (payload initial) ⦄ := by
  let ws := encodedWrites cbits outcome
  let inv : Slice U64 × Usize → Prop := fun (words, idx) =>
    idx.val ≤ cbits.val.length ∧ words.val.length = initial.val.length ∧
      payload words = (ws.take idx.val).foldl PackedBitBridge.writeOne (payload initial)
  let phase := fun (x : Slice U64 × Usize) => cbits.val.length - x.2.val
  unfold simulator.cpu.measurement.write_measurement_outcome_loop
  apply loop.spec_decr_nat phase inv
  · rintro ⟨words, idx⟩ ⟨hi, hlength, hp⟩
    by_cases hlt : idx.val < cbits.val.length
    · have hcap : ∀ c ∈ cbits.val, c.val / 64 < words.val.length := by
        intro c hc
        simpa [hlength] using hcapacity c hc
      apply WP.spec_mono (writer_generated_body_cont_updates cbits outcome words idx hlt hwidth hcap)
      rintro _ ⟨words', idx', rfl, hidx', hlength', hwords'⟩
      refine ⟨⟨by omega, hlength'.trans hlength, ?_⟩, ?_⟩
      · have hj : idx.val < ws.length := by simpa [ws, encodedWrites_length] using hlt
        change payload words' = (ws.take idx'.val).foldl PackedBitBridge.writeOne (payload initial)
        rw [hidx', List.take_succ_eq_append_getElem hj, List.foldl_append, List.foldl_cons, List.foldl_nil]
        rw [encodedWrites_get cbits outcome idx.val hlt, ← hp]
        exact hwords'
      · change cbits.val.length - idx'.val < cbits.val.length - idx.val
        omega
    · have heq : idx.val = cbits.val.length := by omega
      have hi' : idx = Slice.len cbits := by
        apply UScalar.eq_of_val_eq
        simp [heq]
      have hd : simulator.cpu.measurement.write_measurement_outcome_loop.body cbits outcome words idx
          ⦃ r => r = .done (.Ok (), words) ⦄ := by
        rw [writer_generated_body_done_at_end cbits outcome words idx hi']
        exact (WP.spec_ok _).mpr rfl
      apply WP.spec_mono hd
      rintro _ rfl
      have hw : ws.length ≤ idx.val := by simp [ws, encodedWrites_length, heq]
      exact ⟨rfl, hlength, by simpa [List.take_of_length_le hw] using hp⟩
  · exact ⟨hb, hlen, hpref⟩

theorem writer_generated_last_write_wins
    (cbits : Slice Usize) (outcome : Usize) (initial : Slice U64)
    (hwidth : cbits.val.length < Usize.numBits)
    (hcapacity : ∀ c ∈ cbits.val, c.val / 64 < initial.val.length) :
    simulator.cpu.measurement.write_measurement_outcome initial cbits outcome
      ⦃ res => res.1 = .Ok () ∧ res.2.val.length = initial.val.length ∧
        ∀ i : Nat, PackedBitBridge.bit (payload res.2) i =
          (((encodedWrites cbits outcome).reverse.find? (fun w => w.1 == i)).map Prod.snd).getD
            (PackedBitBridge.bit (payload initial) i) ⦄ := by
  unfold simulator.cpu.measurement.write_measurement_outcome
  apply WP.spec_mono (writer_generated_loop_prefix cbits outcome initial initial 0#usize hwidth hcapacity
    (by simp) rfl (by simp))
  rintro ⟨res, new⟩ ⟨hr, hl, hw⟩
  refine ⟨hr, hl, ?_⟩
  intro i
  change PackedBitBridge.bit (payload new) i = _
  change payload new = _ at hw
  rw [hw]
  apply PackedBitBridge.fold_refines
  intro w hw'
  unfold encodedWrites at hw'
  obtain ⟨⟨c, j⟩, hj, rfl⟩ := List.mem_map.mp hw'
  have ⟨_, hjlen, hc⟩ := List.mem_zipIdx hj
  have hmem : c ∈ cbits.val := by
    rw [hc]
    apply List.getElem_mem
  simpa [payload] using hcapacity c hmem

#print axioms writer_generated_loop_prefix
#print axioms writer_generated_last_write_wins
end QulombM011.M011

open Aeneas Aeneas.Std
open QulombM011.M011

-- The integer result of the actual preflight helper has the expression in hsize
-- when checked_add succeeds. hwidth and valid are the builder-side obligations.
theorem cpu_writer_after_classical_preflight
    (n : Nat) (cbits : Slice Usize) (outcome : Usize) (initial : Slice U64)
    (hwidth : cbits.val.length < Usize.numBits)
    (hsize : initial.val.length = n / 64 + (if n % 64 = 0 then 0 else 1))
    (valid : ∀ c ∈ cbits.val, c.val < n) :
    QulombM011.simulator.cpu.measurement.write_measurement_outcome initial cbits outcome
      ⦃ res => res.1 = .Ok () ∧ res.2.val.length = initial.val.length ∧
        ∀ i : Nat, PackedBitBridge.bit (payload res.2) i =
          (((encodedWrites cbits outcome).reverse.find? (fun w => w.1 == i)).map Prod.snd).getD
            (PackedBitBridge.bit (payload initial) i) ⦄ := by
  apply writer_generated_last_write_wins cbits outcome initial hwidth
  intro c hc
  have hp := valid c hc
  have hcap : n ≤ 64 * initial.val.length := by
    have hn := (Measurement.classical_word_capacity n).1
    omega
  omega

theorem measurement_writes_for_gate_sequence
    (initial : Nat → Bool) (gates : List (List (Nat × Bool))) (bit : Nat) :
    ((gates.foldl Measurement.applyClassicalWrites initial) bit) =
     ((gates.flatten.reverse.find? (fun w => w.1 == bit)).map Prod.snd).getD (initial bit) := by
  have merge (base : Nat → Bool) (gates : List (List (Nat × Bool))) :
      gates.foldl Measurement.applyClassicalWrites base =
        Measurement.applyClassicalWrites base gates.flatten := by
    induction gates generalizing base with
    | nil => rfl
    | cons g gs ih =>
      rw [List.foldl_cons, ih]
      simp only [List.flatten_cons, Measurement.applyClassicalWrites, List.foldl_append]
  rw [merge, Measurement.classical_last_write_wins]

#print axioms cpu_writer_after_classical_preflight
#print axioms measurement_writes_for_gate_sequence

open Aeneas Aeneas.Std
open QulombM011
open QulombM011.M011

namespace QulombM011.M011

abbrev WriteCall := Slice Usize × Usize

def CallValid (wordCount : Nat) (call : WriteCall) : Prop :=
  call.1.val.length < Usize.numBits ∧
    ∀ dest ∈ call.1.val, dest.val / 64 < wordCount

def traceWrites (trace : List WriteCall) : List (Nat × Bool) :=
  trace.flatMap (fun t => encodedWrites t.1 t.2)

/- This is a composition of calls to the actual generated writer, not a generated
   translation of the entire Rust run_shots routine. Outcomes are supplied by a separate trace. -/
def replayGeneratedWriter (trace : List WriteCall) (s : Slice U64) :
    Result (core.result.Result Unit error.CoreError × Slice U64) :=
  match trace with
  | [] => Result.ok (.Ok (), s)
  | (dest, outcome) :: later => do
      let (tag, next) ← simulator.cpu.measurement.write_measurement_outcome s dest outcome
      match tag with
      | .Err e => Result.ok (.Err e, next)
      | .Ok () => replayGeneratedWriter later next

theorem replay_generated_writer_payload
    (trace : List WriteCall) (s : Slice U64)
    (h : ∀ call ∈ trace, CallValid s.val.length call) :
    replayGeneratedWriter trace s
      ⦃ out => out.1 = .Ok () ∧ out.2.val.length = s.val.length ∧
        payload out.2 = (traceWrites trace).foldl PackedBitBridge.writeOne (payload s) ⦄ := by
  induction trace generalizing s with
  | nil =>
      simp [replayGeneratedWriter, WP.spec_ok, traceWrites]
  | cons call rest ih =>
      obtain ⟨dest, outcome⟩ := call
      have hfirst : CallValid s.val.length (dest, outcome) := h _ (by simp)
      unfold replayGeneratedWriter
      have done :
          simulator.cpu.measurement.write_measurement_outcome s dest outcome
            ⦃ out => out.1 = .Ok () ∧ out.2.val.length = s.val.length ∧
              payload out.2 = (encodedWrites dest outcome).foldl PackedBitBridge.writeOne (payload s) ⦄ := by
        unfold simulator.cpu.measurement.write_measurement_outcome
        exact writer_generated_loop_prefix dest outcome s s 0#usize hfirst.1 hfirst.2
          (by simp) rfl (by simp)
      apply WP.spec_bind done
      rintro ⟨tag, next⟩ ⟨htag, hlength, hdata⟩
      change tag = .Ok () at htag
      subst tag
      have hrest : ∀ action ∈ rest, CallValid next.val.length action := by
        intro action hmem
        rw [hlength]
        exact h action (by simp [hmem])
      apply WP.spec_mono (ih next hrest)
      rintro ⟨flag, last⟩ ⟨hflag, hsize, hwords⟩
      refine ⟨hflag, hsize.trans hlength, ?_⟩
      change payload last = _ at hwords ⊢
      rw [hwords, hdata]
      simp [traceWrites, List.foldl_append]

theorem replay_generated_writer_m011
    (trace : List WriteCall) (s : Slice U64)
    (h : ∀ call ∈ trace, CallValid s.val.length call) :
    replayGeneratedWriter trace s
      ⦃ out => out.1 = .Ok () ∧ out.2.val.length = s.val.length ∧
        ∀ bit : Nat, PackedBitBridge.bit (payload out.2) bit =
          (((traceWrites trace).reverse.find? (fun w => w.1 == bit)).map Prod.snd).getD
            (PackedBitBridge.bit (payload s) bit) ⦄ := by
  apply WP.spec_mono (replay_generated_writer_payload trace s h)
  rintro ⟨tag, final⟩ ⟨htag, hlen, hwords⟩
  refine ⟨htag, hlen, ?_⟩
  intro i
  change PackedBitBridge.bit (payload final) i = _
  change payload final = _ at hwords
  rw [hwords]
  apply PackedBitBridge.fold_refines
  intro w hw
  unfold traceWrites at hw
  obtain ⟨call, hcall, hww⟩ := List.mem_flatMap.mp hw
  obtain ⟨targets, outcome⟩ := call
  unfold encodedWrites at hww
  obtain ⟨⟨c, j⟩, hj, rfl⟩ := List.mem_map.mp hww
  have ⟨_, hjlen, hc⟩ := List.mem_zipIdx hj
  change j < 0 + targets.val.length at hjlen
  have hmem : c ∈ targets.val := by rw [hc]; exact List.getElem_mem (by omega)
  simpa [payload] using (h (targets, outcome) hcall).2 c hmem

#print axioms replay_generated_writer_m011
end QulombM011.M011
