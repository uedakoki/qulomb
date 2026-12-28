import GramMass
import GpuDensityLayout
import Slot

namespace DistributionEmbedding
open CpuDensityEstimateRun (slot replaceBits pack Z)
open GpuDensityLayout DistributionBranches DistributionMass TrajectoryBatch
open QuriTrajectoryBridge (Application)
local notation "adj" => CpuDensityEstimateRun.star
variable {w : Nat} {qs : List Nat}
open scoped Classical

-- The logical fold reads the current word. The kernel reads the original
-- word at each target. Distinct targets make these reads identical.
theorem replace_eq (x a : Nat) (unique : qs.Nodup) :
    replaceBits qs x a = NativeDensityCell.replaceBits x a qs := by
  have bit (v k : Nat) : (v >>> k) &&& 1 = (v.testBit k).toNat := by
    rw [Nat.shiftRight_eq_div_pow,Nat.and_one_is_mod,Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (v / 2^k) with h | h <;> simp [h]
  unfold replaceBits NativeDensityCell.replaceBits
  have inj (p q : Bool) : p.toNat = q.toNat ↔ p = q := by cases p <;> cases q <;> decide
  suffices aux : ∀ (ts : List Nat) (j acc : Nat), ts.Nodup →
      (∀ q ∈ ts, acc.testBit q = x.testBit q) →
      (ts.zipIdx j).foldl (fun s (q,b) =>
        if s.testBit q = a.testBit b then s else s ^^^ (1 <<< q)) acc =
      (ts.zipIdx j).foldl (fun s (q,b) =>
        if ((x >>> q) &&& 1) ≠ ((a >>> b) &&& 1) then s ^^^ (1 <<< q) else s) acc by
    exact aux qs 0 x unique (fun _ _ => rfl)
  intro ts
  induction ts with
  | nil => intros; rfl
  | cons q ts ih =>
    intro j acc nodup same
    rw [List.zipIdx_cons,List.foldl_cons,List.foldl_cons]
    simp only [same q List.mem_cons_self,bit,ne_eq,inj,ite_not]
    simp only [bit,ne_eq,inj,ite_not] at ih
    apply ih _ _ (List.nodup_cons.mp nodup).2
    intro k hk
    have ne : k ≠ q := fun e => (List.nodup_cons.mp nodup).1 (e ▸ hk)
    split
    · exact same _ (List.mem_cons_of_mem _ hk)
    · simpa [Nat.testBit_xor,Nat.shiftLeft_eq,ne,Ne.symm ne] using
        same _ (List.mem_cons_of_mem _ hk)

def Same (qs : List Nat) (x y : Nat) := ∀ k ∉ qs, x.testBit k = y.testBit k

theorem support (unique : qs.Nodup) (x y : Nat) :
    replaceBits qs x (slot qs y) = y ↔ Same qs x y := by
  rw [replace_eq _ _ unique,DensityJoin.cpu_slot]
  constructor
  · intro h k hk
    exact (source_replace_other x _ k qs hk).symm.trans (congrArg (fun z : Nat => z.testBit k) h)
  · intro h
    apply Nat.eq_of_testBit_eq
    intro k
    by_cases mem : k ∈ qs
    · obtain ⟨j,hj,rfl⟩ := List.mem_iff_getElem.mp mem
      exact (source_replace_selected _ _ qs unique ⟨j,hj⟩).trans
        (source_pack_selected y qs ⟨j,hj⟩)
    · exact (source_replace_other _ _ k qs mem).trans (h k mem)

def atSlot (qs : List Nat) (x : Nat) : Fin (2^qs.length) :=
  ⟨slot qs x,by rw [DensityJoin.cpu_slot]; exact source_pack_in_range _ _⟩

def put (valid : ∀ q ∈ qs, q < w) (x : Fin (2^w)) (b : Fin (2^qs.length)) : Fin (2^w) :=
  ⟨NativeDensityCell.replaceBits x b qs,source_replace_in_register _ _ _ _ valid x.isLt⟩

theorem read_put (unique : qs.Nodup) (valid : ∀ q ∈ qs, q < w) (x : Fin (2^w))
    (b : Fin (2^qs.length)) : atSlot qs (put valid x b) = b := by
  apply Fin.ext
  exact (DensityJoin.cpu_slot _ _).trans (source_pack_after_replace _ _ qs unique b.isLt)

private theorem finite_sum {n : Nat} (f : Fin n → Z) :
    Kraus.total (List.finRange n) f = ∑ i, f i := by
  rw [← List.toFinset_finRange,List.sum_toFinset _ (List.nodup_finRange n)]
  generalize List.finRange n = xs
  induction xs with
  | nil => rfl
  | cons i xs ih => change f i + Kraus.total xs f = _; rw [ih]; rfl

abbrev Coeff := Nat → Nat → ℚ × ℚ

def restrict (qs : List Nat) (k : Coeff) : TrajectorySpec.Matrix (2^qs.length) ℚ :=
  fun i j => k i.val j.val

noncomputable def lift (qs : List Nat) (k : Coeff) : TrajectorySpec.Matrix (2^w) ℚ := fun i j =>
  if Same qs i j then k (slot qs i) (slot qs j) else (0,0)

theorem from_payload (app : Application ℚ) (unique : app.targets.Nodup) :
    DistributionInput.embed (n := 2^w) app = app.operators.map (lift (w := w) app.targets) := by
  apply List.map_congr_left
  intro k _
  funext i j
  simp only [lift,support unique]

private theorem inner (unique : qs.Nodup) (valid : ∀ q ∈ qs, q < w)
    (k : Coeff) (i j : Fin (2^w)) :
    (∑ r : Fin (2^w), adj (matrix (lift qs k) r i) * matrix (lift qs k) r j) =
      if Same qs i j then
        ∑ b : Fin (2^qs.length), adj (matrix (restrict qs k) b (atSlot qs i)) *
          matrix (restrict qs k) b (atSlot qs j)
      else 0 := by
  have outside (r : Fin (2^w)) (h : ¬Same qs r i) :
      adj (matrix (lift qs k) r i) * matrix (lift qs k) r j = 0 := by
    rw [show adj (matrix (lift qs k) r i) = 0 by simp [matrix,lift,h,pack,CpuDensityEstimateRun.star],zero_mul]
  split
  next same =>
    symm
    apply Fintype.sum_of_injective (put valid i)
      (Function.LeftInverse.injective (g := fun r : Fin (2^w) => atSlot qs r) (read_put unique valid i))
    · intro r missing
      apply outside
      intro inside
      apply missing
      refine ⟨atSlot qs r,Fin.ext ?_⟩
      have eq := (support unique i r).mpr (fun q h => (inside q h).symm)
      rwa [replace_eq _ _ unique] at eq
    · intro b
      have hi : Same qs (put valid i b) i := fun q h => source_replace_other _ _ q _ h
      have hj : Same qs (put valid i b) j := fun q h => (hi q h).trans (same q h)
      have get : slot qs (put valid i b) = b.val := congrArg Fin.val (read_put unique valid i b)
      simp only [matrix,restrict,atSlot,lift,ite_eq_left hi,ite_eq_left hj,get]
  next diff =>
    apply Finset.sum_eq_zero
    intro r _
    by_cases hi : Same qs r i
    · have hj : ¬Same qs r j := fun hj => diff (fun q h => (hi q h).symm.trans (hj q h))
      rw [show matrix (lift qs k) r j = 0 by simp [matrix,lift,hj,pack],mul_zero]
    · exact outside r hi

theorem embedded (app : Application ℚ) (unique : app.targets.Nodup)
    (valid : ∀ q ∈ app.targets, q < w) (i j : Fin (2^w)) :
    gram (.inr (DistributionInput.embed app)) i j =
      if Same app.targets i j then
        gram (.inr (app.operators.map (restrict app.targets)))
          (atSlot app.targets i) (atSlot app.targets j)
      else 0 := by
  rw [from_payload app unique]
  simp only [gram,NoiseGramTraceLink.gram,operators,List.map_map]
  generalize app.operators = ks
  induction ks with
  | nil => simp [Kraus.total]
  | cons k ks ih =>
    simp only [List.map_cons,Function.comp_apply,Kraus.total,List.foldr_cons] at ih ⊢
    rw [ih]
    have step := inner unique valid k i j
    simp only [← finite_sum,Kraus.total] at step
    rw [step]
    split <;> simp

-- A diagonal local column pair is diagonal globally exactly within a block.
theorem peak_local (app : Application ℚ) (unique : app.targets.Nodup)
    (valid : ∀ q ∈ app.targets, q < w) :
    peak (.inr (DistributionInput.embed (n := 2^w) app)) ≤
      peak (.inr (app.operators.map (restrict app.targets))) := by
  let op : Op (2^app.targets.length) ℚ := .inr (app.operators.map (restrict app.targets))
  obtain ⟨pos,bound⟩ := (peak_le op _).mp le_rfl
  refine (peak_le _ _).mpr ⟨pos,?_⟩
  intro i j
  unfold residual
  rw [embedded app unique valid]
  split
  next h =>
    have diag : i = j ↔ atSlot app.targets i = atSlot app.targets j := by
      refine ⟨fun e => e ▸ rfl,fun e => Fin.ext ?_⟩
      have self := (support unique i i).mpr (fun _ _ => rfl)
      have eq := (support unique i j).mpr h
      rw [← show slot app.targets i = slot app.targets j from congrArg Fin.val e] at eq
      exact self.symm.trans eq
    simp only [diag]
    exact bound _ _
  next h =>
    have ne : i ≠ j := by rintro rfl; exact h (fun _ _ => rfl)
    simpa [ne] using pos

open GpuDensityExecution (place placedSpec)
open DistributionInput (embed)

private theorem placed (r : Request (2^w) ℚ) (groups : List (List (Application ℚ)))
    (b : Nat) (xs : List (Op (2^w) ℚ)) :
    (placedSpec (gateAt r) (appendChannel embed) groups b xs).filterMap Sum.getRight? =
      xs.filterMap Sum.getRight? ++ (place b groups).map (fun a => embed a.2) := by
  have group (as : List (Application ℚ)) (ys : List (Op (2^w) ℚ)) :
      (as.foldl (appendChannel embed) ys).filterMap Sum.getRight? =
        ys.filterMap Sum.getRight? ++ as.map embed := by
    induction as generalizing ys with
    | nil => simp
    | cons a as ih => simp [ih,appendChannel,Sum.getRight?]
  have gate (i : Nat) (ys : List (Op (2^w) ℚ)) :
      (gateAt r i ys).filterMap Sum.getRight? = ys.filterMap Sum.getRight? := by
    unfold gateAt
    cases r.gates[i]? <;> simp [Sum.getRight?]
  induction groups generalizing b xs with
  | nil => simp [placedSpec,place]
  | cons as rest ih =>
    rw [placedSpec,place]
    cases rest with
    | nil => simp [group,place,Function.comp_def]
    | cons a rest =>
      simp only [List.isEmpty_cons,Bool.false_eq_true,↓reduceIte,ih,gate,group,
        List.map_append,List.map_map,Function.comp_def,List.append_assoc]

-- Count preceding channels, not gates. This identifies even duplicate
-- applications by occurrence, with the actual state before that occurrence.
theorem occurrence {E : Type} {r : Request (2^w) ℚ} {apps : List (Application ℚ)}
    {prepare : Prepare (2^w) ℚ E} {shots dirty device a}
    (pre post : List (Op (2^w) ℚ)) (ks : List (TrajectorySpec.Matrix (2^w) ℚ))
    (ready : Prepared embed prepare r apps shots dirty device (pre ++ .inr ks :: post) a)
    (targets : ∀ app ∈ apps, app.targets.Nodup ∧ ∀ q ∈ app.targets, q < w) :
    let idx := (pre.filterMap Sum.getRight?).length
    let vs := pre.foldl advance [start r]
    ∃ app, QuriTrajectoryBridge.sourceApplication apps idx = some app ∧
      ks = embed app ∧
      ∀ b, peak (.inr (app.operators.map (restrict app.targets))) ≤ b →
        |total (advance vs (.inr ks)) - total vs| ≤ 2 * b * (2^w : Nat) * total vs := by
  intro idx vs
  obtain ⟨groups,_,order,plan⟩ := ordered _ _ _ _ _ _ _ _ ready
  have eq := placed r groups 0 []
  rw [plan,order] at eq
  simp only [List.filterMap_append,List.filterMap_cons,Sum.getRight?,List.filterMap_nil,
    List.nil_append,List.map_map,Function.comp_def] at eq
  have hit := congrArg (fun l => l[idx]?) eq
  rw [List.getElem?_append_right (le_refl _),Nat.sub_self,List.getElem?_cons_zero,
    List.getElem?_map] at hit
  obtain ⟨app,found,eqk⟩ := Option.map_eq_some_iff.mp hit.symm
  obtain ⟨unique,valid⟩ := targets app (List.mem_of_getElem? found)
  refine ⟨app,(QuriTrajectoryBridge.exact_application apps idx).trans found,eqk.symm,?_⟩
  intro b bound
  rw [← eqk]
  exact bounded_layer _ vs ((peak_local app unique valid).trans bound)

-- Recover both row-major coefficient offsets of the generated density kernel.
theorem addresses (app : Application ℚ) (i : Fin (2^w * 2^w))
    (k : Fin app.operators.length) (r c : Fin (2^app.targets.length))
    (valid : ∀ q ∈ app.targets, q < w) :
    let len := 2^w
    let d := 2^app.targets.length
    let a := NativeDensityCell.addresses len d i k r c app.targets
    a.1 = k.val * (d*d) + slot app.targets (i.val / len) * d + r.val ∧
    a.2.2 = k.val * (d*d) + slot app.targets (i.val % len) * d + c.val ∧
    a.1 < app.operators.length * (d*d) ∧ a.2.1 < len*len ∧
      a.2.2 < app.operators.length * (d*d) := by
  intro len d a
  refine ⟨?_,?_,source_addresses_bounded _ _ _ _ _ _ _ valid i.isLt k.isLt r.isLt c.isLt⟩ <;>
    simp only [a,NativeDensityCell.addresses,DensityJoin.cpu_slot]

#print axioms addresses
#print axioms embedded
#print axioms peak_local
#print axioms occurrence
end DistributionEmbedding
