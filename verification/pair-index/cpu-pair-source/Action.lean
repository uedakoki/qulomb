import Pair.Traversal

open Aeneas Aeneas.Std Result WP QulombPair
namespace CpuPairRefinement

def pairKeys (blocks stride : Nat) : List (Nat × Nat) :=
  (List.range blocks).flatMap (fun block => (List.range stride).map (Prod.mk block))

private theorem key_mem {blocks stride : Nat} {key : Nat × Nat} :
    key ∈ pairKeys blocks stride ↔ key.1 < blocks ∧ key.2 < stride := by
  cases key with
  | mk block off =>
    simp [pairKeys, List.mem_flatMap, List.mem_map]

private theorem keys_nodup (blocks stride : Nat) : (pairKeys blocks stride).Nodup := by
  apply List.nodup_flatMap.mpr
  refine ⟨fun b _ => List.Nodup.map ?_ List.nodup_range, ?_⟩
  · intro i j hij
    exact congrArg Prod.snd hij
  · apply List.Pairwise.imp ?_ (@List.nodup_range blocks)
    intro b c hne
    apply List.disjoint_left.mpr
    intro ⟨keyBlock, off⟩ hb hc
    simp only [List.mem_map, List.mem_range, Prod.mk.injEq] at hb hc
    obtain ⟨_, _, hb, _⟩ := hb
    obtain ⟨_, _, hc, _⟩ := hc
    exact hne (hb.trans hc.symm)

private def lo (s : Nat) (k : Nat × Nat) : Nat := k.1 * (2 * s) + k.2
private def hi (s : Nat) (k : Nat × Nat) : Nat := lo s k + s

private theorem lo_eq (s : Nat) (k : Nat × Nat) : lo s k = k.1 * (2 * s) + k.2 := rfl
private theorem hi_eq (s : Nat) (k : Nat × Nat) : hi s k = lo s k + s := rfl

private theorem fold_keys {T : Type} [Inhabited T]
    (model : PairValues T → PairValues T) (s blocks : Nat) (state : Buffers T) :
    foldBlocks model s blocks blocks state =
      (pairKeys blocks s).foldl (fun acc k => updatePair model s (k.1 * (2 * s)) acc k.2) state := by
  simp [foldBlocks, foldOffsets, pairKeys, List.foldl_flatMap, List.foldl_map]

private theorem key_of_member {s : Nat} (hs : 0 < s) (k : Nat × Nat) (hr : k.2 < s)
    (member : Fin 2) :
    let i := k.2 + s * (member.val + 2 * k.1)
    (i / s / 2, i % s) = k := by
  obtain ⟨block, off⟩ := k
  simp [Nat.add_mul_div_left _ _ hs, Nat.add_mul_mod_self_left, Nat.div_eq_of_lt hr,
    Nat.mod_eq_of_lt hr, Nat.add_mul_div_left _ _ (by decide : 0 < 2),
    Nat.div_eq_of_lt member.isLt]

private theorem lo_key {s : Nat} (hs : 0 < s) (k : Nat × Nat) (hr : k.2 < s) :
    (lo s k / s / 2, lo s k % s) = k := by
  have := key_of_member hs k hr 0
  simpa [lo, Nat.mul_left_comm, Nat.mul_comm, Nat.add_comm] using this

private theorem hi_key {s : Nat} (hs : 0 < s) (k : Nat × Nat) (hr : k.2 < s) :
    (hi s k / s / 2, hi s k % s) = k := by
  have := key_of_member hs k hr 1
  have equal : hi s k = k.2 + s * (1 + 2 * k.1) := by unfold hi lo; ring
  simpa [← equal] using this

def amplitude {T : Type} [Inhabited T] (st : Buffers T) (index : Nat) : T × T :=
  (st.1[index]!, st.2[index]!)

private def inputsOf {T : Type} [Inhabited T] (s : Nat) (k : Nat × Nat) (state : Buffers T) :
    PairValues T := Array.make 2#usize [amplitude state (lo s k), amplitude state (hi s k)]

private theorem frame {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (s : Nat) (k : Nat × Nat) (state : Buffers T) (i : Nat)
    (hl : lo s k ≠ i) (hh : hi s k ≠ i) :
    amplitude (updatePair model s (k.1 * (2 * s)) state k.2) i = amplitude state i := by
  unfold amplitude updatePair
  simp only [List.getElem!_eq_getElem?_getD]
  simp only [← lo_eq, ← hi_eq, List.getElem?_set_ne hl, List.getElem?_set_ne hh]

private theorem preserves_length {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (s : Nat) (k : Nat × Nat) (state : Buffers T) :
    let out := updatePair model s (k.1 * (2 * s)) state k.2
    out.1.length = state.1.length ∧ out.2.length = state.2.length := by
  simp [updatePair]

private theorem installed {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (s : Nat) (k : Nat × Nat) (state : Buffers T) (hs : 0 < s)
    (hreal : hi s k < state.1.length) (himag : hi s k < state.2.length) :
    let state' := updatePair model s (k.1 * (2 * s)) state k.2
    amplitude state' (lo s k) = (model (inputsOf s k state)).val[0]! ∧
    amplitude state' (hi s k) = (model (inputsOf s k state)).val[1]! := by
  have hlt : lo s k < hi s k := by unfold hi; omega
  have hr : lo s k < state.1.length := lt_trans hlt hreal
  have hil : lo s k < state.2.length := lt_trans hlt himag
  have hne := Nat.ne_of_lt hlt
  simp only [amplitude, updatePair, inputsOf, ← lo_eq, ← hi_eq]
  simp only [List.getElem!_eq_getElem?_getD]
  simp [Ne.symm hne, hr, hil, hreal, himag]


private theorem disjoint_pair {s : Nat} {k target : Nat × Nat} (hs : 0 < s)
    (hk : k.2 < s) (ht : target.2 < s) (hne : k ≠ target) :
    (lo s k ≠ lo s target ∧ hi s k ≠ lo s target) ∧
    (lo s k ≠ hi s target ∧ hi s k ≠ hi s target) := by
  have hkl := lo_key hs k hk
  have hkh := hi_key hs k hk
  have htl := lo_key hs target ht
  have hth := hi_key hs target ht
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> intro h
  · exact hne (hkl.symm.trans ((congrArg (fun i : Nat => (i / s / 2, i % s)) h).trans htl))
  · exact hne (hkh.symm.trans ((congrArg (fun i : Nat => (i / s / 2, i % s)) h).trans htl))
  · exact hne (hkl.symm.trans ((congrArg (fun i : Nat => (i / s / 2, i % s)) h).trans hth))
  · exact hne (hkh.symm.trans ((congrArg (fun i : Nat => (i / s / 2, i % s)) h).trans hth))

private theorem frame_fold {T : Type} [Inhabited T] (model : PairValues T → PairValues T)
    (s : Nat) (keys : List (Nat × Nat)) (state : Buffers T) (i : Nat)
    (hf : ∀ k ∈ keys, lo s k ≠ i ∧ hi s k ≠ i) :
    amplitude (keys.foldl (fun acc k => updatePair model s (k.1 * (2 * s)) acc k.2) state) i =
      amplitude state i := by
  induction keys generalizing state with
  | nil => rfl
  | cons k rest ih =>
    rw [List.foldl_cons, ih _ (fun k h => hf k (List.mem_cons_of_mem _ h))]
    have hk := hf k List.mem_cons_self
    exact frame model s k state i hk.1 hk.2

private theorem fold_installs_target {T : Type} [Inhabited T]
    (model : PairValues T → PairValues T) (s : Nat) (keys : List (Nat × Nat))
    (target : Nat × Nat) (state : Buffers T) (hs : 0 < s)
    (hnodup : keys.Nodup) (ht : target ∈ keys) (hvalid : ∀ k ∈ keys, k.2 < s)
    (hreal : hi s target < state.1.length) (himag : hi s target < state.2.length) :
    let state' := keys.foldl (fun acc k => updatePair model s (k.1 * (2 * s)) acc k.2) state
    amplitude state' (lo s target) = (model (inputsOf s target state)).val[0]! ∧
    amplitude state' (hi s target) = (model (inputsOf s target state)).val[1]! := by
  have htOff := hvalid target ht
  induction keys generalizing state with
  | nil => cases ht
  | cons k rest ih =>
    let next := updatePair model s (k.1 * (2 * s)) state k.2
    have hrest := (List.nodup_cons.mp hnodup).2
    have hrestValid : ∀ k ∈ rest, k.2 < s := fun k hk => hvalid k (List.mem_cons_of_mem _ hk)
    simp only [List.foldl_cons]
    by_cases h : k = target
    · subst k
      have hne : target ∉ rest := hnodup.notMem
      rw [frame_fold model s rest next (lo s target), frame_fold model s rest next (hi s target)]
      · exact installed model s target state hs hreal himag
      · intro k hk
        exact (disjoint_pair hs (hrestValid k hk) htOff (fun e => hne (e ▸ hk))).2
      · intro k hk
        exact (disjoint_pair hs (hrestValid k hk) htOff (fun e => hne (e ▸ hk))).1
    · have htd : target ∈ rest := (List.mem_cons.mp ht).resolve_left (Ne.symm h)
      have hsep := disjoint_pair hs (hvalid k List.mem_cons_self) htOff h
      have exposed : inputsOf s target next = inputsOf s target state := by
        unfold inputsOf
        rw [frame model s k state _ hsep.1.1 hsep.1.2, frame model s k state _ hsep.2.1 hsep.2.2]
      have hlens := preserves_length model s k state
      change next.1.length = state.1.length ∧ next.2.length = state.2.length at hlens
      have hreal' : hi s target < next.1.length := by simpa only [hlens.1] using hreal
      have himag' : hi s target < next.2.length := by simpa only [hlens.2] using himag
      have hf := ih next hrest htd hrestValid hreal' himag'
      rw [exposed] at hf
      exact hf


/-- The generated Rust traversal applies the supplied operation to each distinct
    pair of *original* amplitudes and leaves both buffer lengths unchanged. -/
theorem actual_pair_loop_applies_to_every_original_pair {T F : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n q : Nat} (hq : q < n) (stride : Usize) (hstride : stride.val = 2 ^ q)
    (re im : Slice T) (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform ⦃ final =>
      final.1.val.length = re.val.length ∧ final.2.val.length = im.val.length ∧
      ∀ (block : Nat) (off : Fin (2 ^ q)), block < 2 ^ (n - (q + 1)) →
        let lo := PairIndex.encode (target := q) (block, 0, off)
        let hi := PairIndex.encode (target := q) (block, 1, off)
        let result := model (Array.make 2#usize
          [amplitude (re.val, im.val) lo, amplitude (re.val, im.val) hi])
        amplitude (final.1.val, final.2.val) lo = result.val[0]! ∧
        amplitude (final.1.val, final.2.val) hi = result.val[1]! ⦄ := by
  let blocks := 2 ^ (n - (q + 1))
  have hsizePow : 2^n = blocks * (2 * 2^q) := by
    unfold blocks
    rw [Nat.mul_comm 2 (2^q), ← Nat.pow_succ, ← Nat.pow_add]
    congr 1
    omega
  have hsize : re.val.length = blocks * (2 * stride.val) := by rw [hre, hstride, hsizePow]
  have hs : 0 < stride.val := by rw [hstride]; exact Nat.two_pow_pos q
  have hblockpos : 0 < blocks := Nat.two_pow_pos _
  have hstep : 2 * stride.val ≤ Usize.max := by
    calc
      2 * stride.val = 1 * (2 * stride.val) := (Nat.one_mul _).symm
      _ ≤ blocks * (2 * stride.val) := Nat.mul_le_mul_right _ hblockpos
      _ = re.val.length := hsize.symm
      _ ≤ Usize.max := Slice.length_ineq re
  apply WP.spec_mono (apply_refines copy inst transform model hfun stride re im blocks hs hstep
    hsize (him.trans hre.symm))
  rintro final ⟨hsweep, hfinalRe, hfinalIm⟩
  refine ⟨hfinalRe, hfinalIm, ?_⟩
  intro block off hb
  let target := (block, off.val)
  have hk : target ∈ pairKeys blocks stride.val := key_mem.mpr ⟨hb, by simpa only [hstride] using off.isLt⟩
  have hvalid : ∀ k ∈ pairKeys blocks stride.val, k.2 < stride.val := fun k h => (key_mem.mp h).2
  have hlow : lo stride.val target = PairIndex.encode (target := q) (block, 0, off) := by
    simp [lo, target, PairIndex.encode, hstride]; ring
  have hhigh : hi stride.val target = PairIndex.encode (target := q) (block, 1, off) := by
    simp [hi, lo, target, PairIndex.encode, hstride]; ring
  have hbound : hi stride.val target < 2^n := by
    rw [hhigh]
    exact (PairIndex.encode_lt_iff hq _).mpr hb
  have hfinal := fold_installs_target model stride.val (pairKeys blocks stride.val)
    target (re.val, im.val) hs (keys_nodup _ _) hk hvalid
    (by simpa only [hre] using hbound) (by simpa only [him] using hbound)
  rw [← fold_keys, ← hsweep] at hfinal
  simp only [inputsOf, hlow, hhigh] at hfinal
  exact hfinal

/-- info: 'CpuPairRefinement.actual_pair_loop_applies_to_every_original_pair' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in
#print axioms actual_pair_loop_applies_to_every_original_pair

/-- A local numerical relation on each calculated cell lifts to every amplitude
    of the actual Rust loop. Its proof does not assume an error size or rounding mode. -/
theorem actual_pair_loop_lifts_pointwise_contract {T F V : Type} [Inhabited T]
    (copy : core.marker.Copy T) (inst : core.ops.function.Fn F (PairValues T) (PairValues T))
    (transform : F) (model : PairValues T → PairValues T)
    (hfun : ∀ a, inst.call transform a = .ok (model a))
    {n q : Nat} (hq : q < n) (stride : Usize) (hstride : stride.val = 2 ^ q)
    (re im : Slice T) (hre : re.val.length = 2 ^ n) (him : im.val.length = 2 ^ n)
    (expected : Nat → V) (related : T × T → V → Prop)
    (localContract : ∀ (block : Nat) (off : Fin (2 ^ q)), block < 2 ^ (n - (q + 1)) →
      let lo := PairIndex.encode (target := q) (block, 0, off)
      let hi := PairIndex.encode (target := q) (block, 1, off)
      let result := model (Array.make 2#usize
        [amplitude (re.val, im.val) lo, amplitude (re.val, im.val) hi])
      related result.val[0]! (expected lo) ∧ related result.val[1]! (expected hi)) :
    simulator.cpu.kernels.pair.apply copy inst re im stride transform ⦃ final =>
      ∀ index < 2 ^ n, related (amplitude (final.1.val, final.2.val) index) (expected index) ⦄ := by
  apply WP.spec_mono (actual_pair_loop_applies_to_every_original_pair copy inst transform model
    hfun hq stride hstride re im hre him)
  rintro final ⟨_, _, coverage⟩ index hi
  obtain ⟨⟨b, side, off⟩, hb, heq, _⟩ := PairIndex.unique_coord hq hi
  have side_eq : side = 0 ∨ side = 1 := by fin_cases side <;> simp
  obtain rfl | rfl := side_eq
  · rw [← heq, (coverage b off hb).1]
    exact (localContract b off hb).1
  · rw [← heq, (coverage b off hb).2]
    exact (localContract b off hb).2

/-- info: 'CpuPairRefinement.actual_pair_loop_lifts_pointwise_contract' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_pair_loop_lifts_pointwise_contract
end CpuPairRefinement
