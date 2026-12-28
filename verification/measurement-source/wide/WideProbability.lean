import Init.Data.BitVec.Bitblast
import ActualWideRank
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace WideProbability

private theorem and_parity (a b : Nat) :
    (a &&& b) % 2 = (a % 2) * (b % 2) := by
  have h := Nat.and_mod_two_eq_one (a := a) (b := b)
  have hc := Nat.mod_two_eq_zero_or_one (a &&& b)
  rcases Nat.mod_two_eq_zero_or_one a with ha | ha <;>
    rcases Nat.mod_two_eq_zero_or_one b with hb | hb <;>
    simp only [ha, hb, Nat.zero_mul, Nat.mul_zero, Nat.one_mul] at h ⊢ <;> (first | omega | exact h.mpr ⟨trivial, trivial⟩)

private theorem or_add (w a b : Nat) (room : a + b < 2^w) (disj : a &&& b = 0) :
    a ||| b = a + b := by
  have aa : a < 2^w := by omega
  have bb : b < 2^w := by omega
  have f : BitVec.ofNat w a &&& BitVec.ofNat w b = 0 := by
    rw [← BitVec.ofNat_and, disj]; rfl
  have eq := congrArg BitVec.toNat (BitVec.add_eq_or_of_and_eq_zero
    (BitVec.ofNat w a) (BitVec.ofNat w b) f)
  simpa only [BitVec.toNat_or, BitVec.toNat_add, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt aa, Nat.mod_eq_of_lt bb, Nat.mod_eq_of_lt room] using eq.symm

-- Unsigned subtraction followed by a masked complement step. For a strict
-- predecessor this is the actual wrapped subtraction, not Nat subtraction.
def next (w mask part : Nat) : Nat := (2^w + part - mask) &&& mask

-- The independent successor contract forbids gaps, not just wrong membership.
theorem next_is_least (w mask part : Nat) (fits : mask < 2^w)
    (sub : part &&& mask = part) (more : part < mask) :
    let n := next w mask part
    n &&& mask = n ∧ part < n ∧
      ∀ x, x &&& mask = x → part < x → n ≤ x := by
  induction w generalizing mask part with
  | zero => simp at fits; omega
  | succ w ih =>
    dsimp only
    unfold next
    refine ⟨by rw [Nat.and_assoc, Nat.and_self], ?_⟩
    have hw : 0 < 2^w := Nat.two_pow_pos w
    have fm : mask / 2 < 2^w := by rw [Nat.pow_succ] at fits; omega
    have sm : part / 2 &&& (mask / 2) = part / 2 := by
      have h : (part &&& mask) / 2 = part / 2 := congrArg (fun z => z / 2) sub
      rwa [Nat.and_div_two] at h
    have sp : part % 2 = (part % 2) * (mask % 2) := by
      have h : (part &&& mask) % 2 = part % 2 := congrArg (fun z => z % 2) sub
      rw [and_parity] at h
      exact h.symm
    let k := 2^(w+1) + part - mask
    let result := k &&& mask
    change part < result ∧ _
    have divEq : result / 2 = k / 2 &&& (mask / 2) := Nat.and_div_two
    have modEq : result % 2 = (k % 2) * (mask % 2) := and_parity k mask
    have bound : part / 2 ≤ mask / 2 := by omega
    rcases (show mask % 2 = 0 ∨ mask % 2 = 1 by omega) with hm | hm
    · have hp : part % 2 = 0 := by simpa [hm] using sp
      have smaller : part / 2 < mask / 2 := by omega
      obtain ⟨_, larger, least⟩ := ih _ _ fm sm smaller
      have kd : k / 2 = 2^w + part / 2 - mask / 2 := by
        dsimp [k]; rw [Nat.pow_succ]; omega
      have resultDiv : result / 2 = next w (mask / 2) (part / 2) := by
        rw [divEq, kd]; rfl
      have resultMod : result % 2 = 0 := by simp [modEq, hm]
      refine ⟨by omega, ?_⟩
      intro x hx hxlt
      have xdiv : x / 2 &&& (mask / 2) = x / 2 := by
        have h : (x &&& mask) / 2 = x / 2 := congrArg (fun z => z / 2) hx
        rwa [Nat.and_div_two] at h
      have xp := congrArg (fun z => z % 2) hx
      rw [and_parity, hm, Nat.mul_zero] at xp
      have lo := least _ xdiv (by omega)
      change result ≤ x
      omega
    · rcases (show part % 2 = 0 ∨ part % 2 = 1 by omega) with hp | hp
      · have kd : k / 2 = 2^w + part / 2 - mask / 2 - 1 := by
          dsimp [k]; rw [Nat.pow_succ]; omega
        have km : k % 2 = 1 := by dsimp [k]; rw [Nat.pow_succ]; omega
        let complement := 2^w - 1 - mask / 2
        have zero : mask / 2 &&& complement = 0 := by
          have h := congrArg BitVec.toNat (BitVec.and_not_self (BitVec.ofNat w (mask / 2)))
          change (BitVec.ofNat w (mask / 2) &&& ~~~BitVec.ofNat w (mask / 2)).toNat = 0 at h
          simpa only [complement, BitVec.toNat_and, BitVec.toNat_not,
            BitVec.toNat_ofNat, Nat.mod_eq_of_lt fm] using h
        have disjoint : (part / 2) &&& complement = 0 := by
          rw [← sm, Nat.and_assoc, zero, Nat.and_zero]
        have ka : k / 2 = (part / 2) ||| complement := by
          rw [kd, or_add w _ _ (by dsimp [complement]; omega) disjoint]
          dsimp [complement]; omega
        have rdiv : result / 2 = part / 2 := by
          rw [divEq, ka, Nat.and_or_distrib_right, sm, Nat.and_comm complement, zero, Nat.or_zero]
        have rmod : result % 2 = 1 := by simp [modEq, km, hm]
        refine ⟨by omega, ?_⟩
        intro x _ h
        change result ≤ x
        omega
      · have smaller : part / 2 < mask / 2 := by omega
        obtain ⟨_, larger, least⟩ := ih _ _ fm sm smaller
        have kd : k / 2 = 2^w + part / 2 - mask / 2 := by
          dsimp [k]; rw [Nat.pow_succ]; omega
        have km : k % 2 = 0 := by dsimp [k]; rw [Nat.pow_succ]; omega
        have resultDiv : result / 2 = next w (mask / 2) (part / 2) := by
          rw [divEq, kd]; rfl
        have resultMod : result % 2 = 0 := by simp [modEq, km, hm]
        refine ⟨by omega, ?_⟩
        intro x hx hxlt
        have xdiv : x / 2 &&& (mask / 2) = x / 2 := by
          have h : (x &&& mask) / 2 = x / 2 := congrArg (fun z => z / 2) hx
          rwa [Nat.and_div_two] at h
        have lo := least _ xdiv (by omega)
        change result ≤ x
        omega


theorem wrapped_next (w mask part : Nat) (fits : mask < 2^w) (more : part < mask) :
    ((BitVec.ofNat w part - BitVec.ofNat w mask) &&& BitVec.ofNat w mask).toNat =
      next w mask part := by
  have hp : part < 2^w := by omega
  have hd : 2^w + part - mask < 2^w := by omega
  simp only [next, BitVec.toNat_and, BitVec.toNat_sub, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hp, Nat.mod_eq_of_lt fits]
  have eq : 2^w - mask + part = 2^w + part - mask := by omega
  rw [eq, Nat.mod_eq_of_lt hd]

def walk (w mask part : Nat) : List Nat :=
  if _h : mask < 2^w ∧ part &&& mask = part ∧ part < mask then
    part :: walk w mask (next w mask part)
  else [part]
termination_by mask - part
decreasing_by
  have s := (next_is_least w mask part _h.1 _h.2.1 _h.2.2).2.1
  omega

theorem walk_exact (w mask part : Nat) (fits : mask < 2^w)
    (sub : part &&& mask = part) :
    (walk w mask part).Pairwise (· < ·) ∧
    ∀ x, x ∈ walk w mask part ↔ x &&& mask = x ∧ part ≤ x := by
  rw [walk]
  by_cases more : part < mask
  · have ok : mask < 2^w ∧ part &&& mask = part ∧ part < mask := ⟨fits, sub, more⟩
    rw [dite_eq_left ok]
    have ⟨nextSub, grows, least⟩ := next_is_least w mask part fits sub more
    obtain ⟨sorted, members⟩ := walk_exact w mask (next w mask part) fits nextSub
    refine ⟨List.pairwise_cons.mpr ⟨fun x hx => Nat.lt_of_lt_of_le grows (members x |>.mp hx).2,
      sorted⟩, ?_⟩
    intro x
    rw [List.mem_cons, members]
    constructor
    · rintro (rfl | ⟨contained, lower⟩)
      · exact ⟨sub, Nat.le_refl _⟩
      · exact ⟨contained, by omega⟩
    · rintro ⟨contained, lower⟩
      exact if h : x = part then Or.inl h else Or.inr ⟨contained, least x contained (by omega)⟩
  · rw [dite_eq_right (fun h => more h.2.2)]
    refine ⟨by simp, fun x => ?_⟩
    simp only [List.mem_singleton]
    have hp : part ≤ mask := sub ▸ Nat.and_le_right
    constructor
    · rintro rfl; exact ⟨sub, Nat.le_refl _⟩
    · rintro ⟨sx, lo⟩
      have hx : x ≤ mask := sx ▸ Nat.and_le_right
      omega
termination_by mask - part
decreasing_by omega

def targetMask : List Nat → Nat
  | [] => 0
  | t :: ts => 2^t ||| targetMask ts

def fixedBits (reverse : Bool) (arity outcome : Nat) : List Nat → Nat → Nat
  | [], _ => 0
  | t :: ts, q =>
    (if outcome.testBit (if reverse then arity - 1 - q else q) then 2^t else 0) |||
      fixedBits reverse arity outcome ts (q+1)

-- Independent: measure each requested physical bit into its original
-- descriptor slot. The qubit list need not be in physical order.
def inFiber (basis outcome : Nat) : List Nat → Nat → Prop
  | [], _ => True
  | t :: ts, q => basis.testBit t = outcome.testBit q ∧ inFiber basis outcome ts (q+1)

def orderedKey (basis : Nat) : List Nat → Nat
  | [] => 0
  | t :: ts => (if basis.testBit t then 1 else 0) + 2 * orderedKey basis ts

theorem ordered_key_fits (basis : Nat) (ts : List Nat) : orderedKey basis ts < 2^ts.length := by
  induction ts with
  | nil => simp [orderedKey]
  | cons t ts ih =>
    simp only [orderedKey, List.length_cons, Nat.pow_succ]
    split <;> omega

private theorem fiber_div (ts : List Nat) (basis outcome q : Nat) :
    inFiber basis outcome ts (q+1) ↔ inFiber basis (outcome/2) ts q := by
  induction ts generalizing q with
  | nil => rfl
  | cons t ts ih =>
    simp only [inFiber, Nat.testBit_succ]
    rw [← ih (q+1)]

theorem fiber_key (ts : List Nat) (basis outcome : Nat) (bin : outcome < 2^ts.length) :
    inFiber basis outcome ts 0 ↔ orderedKey basis ts = outcome := by
  induction ts generalizing outcome with
  | nil =>
    simp only [inFiber, orderedKey, List.length_nil, Nat.pow_zero] at *
    exact ⟨fun _ => by omega, fun _ => trivial⟩
  | cons t ts ih =>
    simp only [inFiber, orderedKey, List.length_cons, Nat.pow_succ] at *
    rw [fiber_div, ih _ (by omega), Nat.testBit_zero]
    change (basis.testBit t = decide (outcome % 2 = 1) ∧ orderedKey basis ts = outcome / 2) ↔ _
    cases bit : basis.testBit t
    · simp only [Bool.false_eq, Bool.true_eq_false, ite_false, Nat.zero_add, decide_eq_false_iff_not]
      constructor <;> intro h <;> omega
    · simp only [ite_true, Bool.true_eq, decide_eq_true_eq]
      constructor <;> intro h <;> omega

theorem target_has_bit (ts : List Nat) (i : Nat) :
    (targetMask ts).testBit i = decide (i ∈ ts) := by
  induction ts with
  | nil => simp [targetMask]
  | cons t ts ih => simp [targetMask, Nat.testBit_two_pow, ih, eq_comm]

private theorem testBit_cond_pow (b : Bool) (t i : Nat) :
    (if b then 2^t else 0).testBit i = (b && decide (t = i)) := by
  cases b <;> simp [Nat.testBit_two_pow]

theorem fixed_is_subset (rev : Bool) (arity outcome : Nat) (ts : List Nat) (q i : Nat) :
    (fixedBits rev arity outcome ts q).testBit i = true → i ∈ ts := by
  induction ts generalizing q with
  | nil => simp [fixedBits]
  | cons t ts ih =>
    simp only [fixedBits, Nat.testBit_or, testBit_cond_pow, Bool.or_eq_true,
      Bool.and_eq_true, decide_eq_true_eq, List.mem_cons]
    rintro (⟨_, h⟩ | rest)
    · exact Or.inl h.symm
    · exact Or.inr (ih (q+1) rest)

theorem mask_eq_matches (ts : List Nat) (basis outcome q arity : Nat) (uniq : ts.Nodup) :
    basis &&& targetMask ts = fixedBits false arity outcome ts q ↔ inFiber basis outcome ts q := by
  induction ts generalizing q with
  | nil => simp [targetMask, fixedBits, inFiber]
  | cons t ts ih =>
    have ⟨absent, tail⟩ := List.nodup_cons.mp uniq
    simp only [inFiber]
    rw [← ih (q+1) tail]
    constructor
    · intro h
      have bit := congrArg (fun x => x.testBit t) h
      have noFix : (fixedBits false arity outcome ts (q+1)).testBit t = false := by
        cases e : (fixedBits false arity outcome ts (q+1)).testBit t
        · rfl
        · exact False.elim (absent (fixed_is_subset _ _ _ _ _ _ e))
      have head : basis.testBit t = outcome.testBit q := by
        simpa [targetMask, fixedBits, Nat.testBit_two_pow, testBit_cond_pow, noFix] using bit
      refine ⟨head, Nat.eq_of_testBit_eq fun i => ?_⟩
      by_cases atHead : i = t
      · subst i; simp [target_has_bit, absent, noFix]
      · have eq := congrArg (fun x => x.testBit i) h
        simpa [targetMask, fixedBits, Nat.testBit_two_pow, testBit_cond_pow, Ne.symm atHead] using eq
    · rintro ⟨head, ht⟩
      apply Nat.eq_of_testBit_eq
      intro i
      by_cases atHead : i = t
      · subst i
        have noFix : (fixedBits false arity outcome ts (q+1)).testBit t = false := by
          cases e : (fixedBits false arity outcome ts (q+1)).testBit t
          · rfl
          · exact False.elim (absent (fixed_is_subset _ _ _ _ _ _ e))
        simp [targetMask, fixedBits, testBit_cond_pow, head, noFix]
      · have eq := congrArg (fun x => x.testBit i) ht
        simpa [targetMask, fixedBits, Nat.testBit_two_pow, testBit_cond_pow, Ne.symm atHead] using eq


def complement (n : Nat) (ts : List Nat) : Nat := (2^n - 1) ^^^ targetMask ts

def bases (reverse : Bool) (w n : Nat) (ts : List Nat) (outcome : Nat) : List Nat :=
  (walk w (complement n ts) 0).map ((fixedBits reverse ts.length outcome ts 0) ||| ·)

private theorem mask_bound (ts : List Nat) (n : Nat) (valid : ∀ t ∈ ts, t < n) :
    targetMask ts < 2^n := by
  induction ts with
  | nil => exact Nat.two_pow_pos n
  | cons t ts ih =>
    apply Nat.or_lt_two_pow (Nat.pow_lt_pow_right (by decide) (valid _ (by simp)))
    exact ih (fun u h => valid _ (by simp [h]))

private theorem off_target (n : Nat) (ts : List Nat) (i : Nat)
    (valid : ∀ t ∈ ts, t < n) :
    (complement n ts).testBit i = decide (i < n ∧ i ∉ ts) := by
  rw [complement, Nat.testBit_xor, Nat.testBit_two_pow_sub_one, target_has_bit]
  by_cases hi : i < n <;> by_cases ht : i ∈ ts <;> simp_all

theorem visits_conditioned_bases (w n : Nat) (ts : List Nat) (outcome : Nat)
    (wide : n ≤ w) (valid : ∀ t ∈ ts, t < n) (uniq : ts.Nodup) :
    let order := bases false w n ts outcome
    order.Pairwise (· < ·) ∧
    ∀ basis, basis ∈ order ↔ basis < 2^n ∧ inFiber basis outcome ts 0 := by
  dsimp only
  let mask := complement n ts
  let fixed := fixedBits false ts.length outcome ts 0
  have lim : ∀ x, x < 2^n → x < 2^w :=
    fun x hx => Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by decide) wide)
  have mb : mask < 2^n := Nat.xor_lt_two_pow (by have := Nat.two_pow_pos n; omega)
    (mask_bound ts n valid)
  have fb : fixed < 2^n := by
    apply Nat.lt_of_not_ge
    intro bad
    obtain ⟨i, hi, bit⟩ := Nat.exists_ge_and_testBit_of_ge_two_pow bad
    exact (Nat.not_lt_of_ge hi) (valid i (fixed_is_subset _ _ _ _ _ _ bit))
  have maskBit (i : Nat) : mask.testBit i = decide (i < n ∧ i ∉ ts) :=
    off_target n ts i valid
  have bitSplit (i : Nat) : fixed.testBit i = true → i ∈ ts :=
    fixed_is_subset _ _ _ _ _ i
  have maskEq (basis : Nat) (bound : basis < 2^n) :
      basis &&& targetMask ts = fixed ↔
        ∃ rest, rest &&& mask = rest ∧ fixed ||| rest = basis := by
    constructor
    · intro measured
      refine ⟨basis &&& mask, by rw [Nat.and_assoc, Nat.and_self], ?_⟩
      apply Nat.eq_of_testBit_eq
      intro i
      have m := congrArg (fun x => x.testBit i) measured
      simp only [Nat.testBit_and, target_has_bit] at m
      simp only [Nat.testBit_and, Nat.testBit_or, maskBit]
      by_cases hi : i < n
      · by_cases ht : i ∈ ts <;> simp_all
      · have bn : basis.testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le bound (Nat.pow_le_pow_right (by decide) (by omega)))
        simp [bn, hi] at m ⊢
        exact m
    · rintro ⟨p, ps, rfl⟩
      apply Nat.eq_of_testBit_eq
      intro i
      have e := congrArg (fun x => x.testBit i) ps
      simp only [Nat.testBit_and, maskBit] at e
      simp only [Nat.testBit_and, Nat.testBit_or, target_has_bit]
      by_cases ht : i ∈ ts
      · simp [ht] at e ⊢
        simp [e]
      · have f : fixed.testBit i = false := by
          cases b : fixed.testBit i
          · rfl
          · exact False.elim (ht (bitSplit i b))
        simp [ht, f]
  obtain ⟨sorted, contents⟩ := walk_exact w mask 0 (lim _ mb) (by simp)
  have disjoint (x : Nat) (hx : x ∈ walk w mask 0) : fixed &&& x = 0 := by
    have equation := (contents _ |>.mp hx).1
    apply Nat.eq_of_testBit_eq
    intro i
    have e := congrArg (fun y => y.testBit i) equation
    simp only [Nat.testBit_and, maskBit] at e
    cases f : fixed.testBit i
    · simp [f]
    · have target := bitSplit i f
      simp [target] at e
      simp [f, ← e]
  have plus (x : Nat) (hx : x ∈ walk w mask 0) : fixed ||| x = fixed + x :=
    or_add (fixed+x) _ _ Nat.lt_two_pow_self (disjoint x hx)
  unfold bases
  rw [List.pairwise_map]
  refine ⟨sorted.imp_of_mem (fun {a b} ha hb h => by rw [plus _ ha, plus _ hb]; omega), ?_⟩
  intro basis
  rw [List.mem_map, ← mask_eq_matches _ _ _ _ ts.length uniq]
  constructor
  · rintro ⟨part, member, rfl⟩
    have sub := (contents _ |>.mp member).1
    have pbound : part < 2^n := Nat.lt_of_le_of_lt (sub ▸ Nat.and_le_right) mb
    have bound := Nat.or_lt_two_pow fb pbound
    exact ⟨bound, (maskEq _ bound).mpr ⟨part, sub, rfl⟩⟩
  · rintro ⟨bound, eq⟩
    obtain ⟨part, sub, rfl⟩ := (maskEq _ bound).mp eq
    exact ⟨part, (contents _).mpr ⟨sub, by omega⟩, rfl⟩


noncomputable def conditioned (n : Nat) (targets : List Nat) (outcome : Nat) : List Nat :=
  open Classical in
  (List.range (2^n)).filter (fun basis => decide (inFiber basis outcome targets 0))

theorem bases_eq_conditioned (w n : Nat) (ts : List Nat) (outcome : Nat)
    (wide : n ≤ w) (valid : ∀ t ∈ ts, t < n) (uniq : ts.Nodup) :
    bases false w n ts outcome = conditioned n ts outcome := by
  obtain ⟨s1, mem⟩ := visits_conditioned_bases w n ts outcome wide valid uniq
  have s2 : (conditioned n ts outcome).Pairwise (· < ·) :=
    List.Pairwise.filter _ List.pairwise_lt_range
  refine List.Perm.eq_of_pairwise (le := (· ≤ ·)) (fun _ _ _ _ ab ba => Nat.le_antisymm ab ba)
    (s1.imp Nat.le_of_lt) (s2.imp Nat.le_of_lt) ?_
  apply (List.perm_ext_iff_of_nodup (s1.imp Nat.ne_of_lt) (s2.imp Nat.ne_of_lt)).mpr
  intro a
  rw [mem]
  simp [conditioned]

-- Consume the projected live descriptor order before older source-only
-- custody checks. A recognized reversed shift must fail here, not at a hash.
theorem active_bases_eq_conditioned (w n : Nat) (ts : List Nat) (outcome : Nat)
    (wide : n ≤ w) (valid : ∀ t ∈ ts, t < n) (uniq : ts.Nodup) :
    bases ActualWideRank.reverseOutcomeBits w n ts outcome = conditioned n ts outcome := by
  have order : ActualWideRank.reverseOutcomeBits = false := rfl
  rw [order, bases_eq_conditioned _ _ _ _ wide valid uniq]

theorem real_probability_partition (w n : Nat) (ts : List Nat) (basis : Nat)
    (wide : n ≤ w) (valid : ∀ t ∈ ts, t < n) (uniq : ts.Nodup) (state : basis < 2^n) :
    let key := orderedKey basis ts
    key < 2^ts.length ∧
    ∀ bin < 2^ts.length, basis ∈ bases ActualWideRank.reverseOutcomeBits w n ts bin ↔ bin = key := by
  refine ⟨ordered_key_fits _ _, fun bin range => ?_⟩
  rw [active_bases_eq_conditioned _ _ _ _ wide valid uniq]
  simp only [conditioned, List.mem_filter, List.mem_range, decide_eq_true_eq, state, true_and]
  exact (fiber_key _ _ _ range).trans eq_comm

theorem source_subtraction_on_reached_parts (w n : Nat) (ts : List Nat)
    (wide : n ≤ w) (valid : ∀ t ∈ ts, t < n) :
    let mask := complement n ts
    ∀ part ∈ walk w mask 0, part ≠ mask →
      ((BitVec.ofNat w part - BitVec.ofNat w mask) &&& BitVec.ofNat w mask).toNat =
        next w mask part := by
  dsimp only
  let mask := complement n ts
  have m : mask < 2^n := Nat.xor_lt_two_pow (by have := Nat.two_pow_pos n; omega)
    (mask_bound ts n valid)
  have fits := Nat.lt_of_lt_of_le m (Nat.pow_le_pow_right (by decide) wide)
  intro part member notEnd
  have sub := ((walk_exact w mask 0 fits (by simp)).2 part |>.mp member).1
  have le : part ≤ mask := sub ▸ Nat.and_le_right
  exact wrapped_next _ _ _ fits (by omega)

-- Bounds in elements. Host preflight selects an address width large enough
-- for the padded launch and provisions nonaliasing buffer views separately.
-- The valid thread accesses only its logical row, and one thread owns a bin.
theorem lane_and_writer (shots outcomes stride state shot outcome basis : Nat)
    (active : shot < shots) (sized : outcome < outcomes)
    (index : basis < state) (padded : state ≤ stride) :
    let bin := shot * outcomes + outcome
    bin < shots * outcomes ∧ bin / outcomes = shot ∧ bin % outcomes = outcome ∧
      shot * stride + basis < shots * stride := by
  have positive : 0 < outcomes := by omega
  have hlo := Nat.mul_le_mul_right outcomes (Nat.succ_le_of_lt active)
  have hls := Nat.mul_le_mul_right stride (Nat.succ_le_of_lt active)
  rw [Nat.succ_mul] at hlo hls
  refine ⟨by omega, ?_, ?_, by omega⟩
  · rw [Nat.mul_comm shot outcomes, Nat.mul_add_div positive, Nat.div_eq_of_lt sized, Nat.add_zero]
  · rw [Nat.mul_comm shot outcomes, Nat.mul_add_mod, Nat.mod_eq_of_lt sized]

-- The capture for each backend evaluates the real square/add and then the
-- imaginary square/add. The primitive here is the bit-level f32 FMA of THAT
-- capture; adherence to IEEE RNE/FTZ on a selected runtime remains a premise.
abbrev Fma := BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32

def foldRow (fma : Fma) (real imag : Nat → BitVec 32)
    (offset : Nat) (order : List Nat) : BitVec 32 :=
  order.foldl (fun acc basis =>
    let r := real (offset + basis)
    let i := imag (offset + basis)
    fma i i (fma r r acc)) 0

-- Independent binary32 finite nonnegative decoding in units of 2^-149.
-- Signed zero is zero and not an invalid negative probability.
def dyadic (word : BitVec 32) : Option Nat :=
  let magnitude := word.toNat % 2^31
  let exponent := magnitude / 2^23
  let significand := magnitude % 2^23
  if magnitude = 0 then some 0
  else if word.toNat ≥ 2^31 ∨ exponent = 255 then none
  else if exponent = 0 then some significand
  else some ((2^23 + significand) * 2^(exponent-1))

set_option exponentiation.threshold 277 in
theorem dyadic_fits (word : BitVec 32) (mass : Nat) (stored : dyadic word = some mass) :
    mass < 2^277 := by
  simp only [dyadic] at stored
  split at stored
  · cases stored; exact Nat.two_pow_pos _
  · split at stored
    · contradiction
    · rename_i valid
      split at stored
      · cases stored; have := Nat.mod_lt (word.toNat % 2^31) (by decide : 0 < 2^23)
        omega
      · have mag := Nat.mod_lt word.toNat (by decide : 0 < 2^31)
        have exp : word.toNat % 2^31 / 2^23 < 256 := by omega
        have exp' : word.toNat % 2^31 / 2^23 - 1 ≤ 253 := by omega
        have s := Nat.mod_lt (word.toNat % 2^31) (by decide : 0 < 2^23)
        cases stored
        have hg : 2^23 + word.toNat % 2^31 % 2^23 < 2^24 := by omega
        have hf : 2^(word.toNat % 2^31 / 2^23 - 1) ≤ 2^253 :=
          Nat.pow_le_pow_right (by decide) exp'
        calc
          _ < 2^24 * 2^(word.toNat % 2^31 / 2^23 - 1) :=
            Nat.mul_lt_mul_of_pos_right hg (Nat.two_pow_pos _)
          _ ≤ 2^277 := Nat.mul_le_mul_left _ hf

-- The specification folds pairs obtained from the logical row. It does
-- not call the physical writer, whose two indexing expressions are checked
-- against this one row selection.
def foldPairValues (fma : Fma) (pairs : List (BitVec 32 × BitVec 32)) : BitVec 32 :=
  pairs.foldl (fun acc (r, i) => fma i i (fma r r acc)) 0

theorem both_planes_use_selected_origin (fma : Fma) (real imag : Nat → BitVec 32)
    (offset : Nat) (order : List Nat) :
    foldRow fma real imag offset order =
      foldPairValues fma (order.map fun basis =>
        let lane := offset + basis
        (real lane, imag lane)) := by
  simp [foldRow, foldPairValues, List.foldl_map]

end WideProbability
