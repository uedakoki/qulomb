import GramMass
import NativeTrajectoryGeometry

namespace DistributionFinite
open QuriTrajectoryBridge (Application Counts)
open DistributionBranch DistributionLaw TrajectoryBatch DistributionBranches
variable {n : Nat} {E : Type}

-- Each atom is an entire outer stream at the same call cursor. Repetition
-- gives integer weights. No resampling within a call or across its shots.
abbrev Source := List (Nat → UInt64)
abbrev Result (E : Type) := Except E Counts

def accepted (xs : List (Result E)) := xs.filterMap Except.toOption
def refusal (tag : E → Bool) : Result E → Bool
  | .error e => tag e
  | .ok _ => false

def rejected (xs : List (Result E)) := xs.countP (refusal fun _ => true)

theorem partition (xs : List (Result E)) :
    (accepted xs).length + rejected xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [accepted,rejected,refusal,Except.toOption,List.filterMap_cons,List.countP_cons] at * <;> omega

-- A tag is a predicate on the original typed error, not a second outcome.
def rate (xs : List (Result E)) (tag : E → Bool) : ℚ :=
  (xs.countP (refusal tag) : ℚ) / xs.length

theorem split_rejection (xs : List (Result E)) (tag : E → Bool) :
    rate xs tag + rate xs (fun e => !tag e) = (rejected xs : ℚ) / xs.length := by
  unfold rate
  rw [← add_div,← Nat.cast_add]
  have h : xs.countP (refusal tag) + xs.countP (refusal fun e => !tag e) = rejected xs := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      unfold rejected at *
      cases x with
      | ok => simpa [List.countP_cons,refusal] using ih
      | error e =>
        cases ht : tag e <;> simp [List.countP_cons,refusal,ht] <;> omega
  rw [h]

-- Count every rejected batch exactly once, even if its insert failed
-- after a terminal key had already been selected.
def hits (k : Nat) (row : Counts) := (row k).getD 0
def centered (k shots : Nat) (p : ℚ) (row : Counts) : ℚ :=
  hits k row - shots * p

def outside (k shots : Nat) (p δ : ℚ) : Result E → Bool
  | .error _ => true
  | .ok row => decide (shots * δ ≤ |centered k shots p row|)

def squares (k shots : Nat) (p : ℚ) (xs : List (Result E)) :=
  ((accepted xs).map fun row => centered k shots p row ^ 2).sum

private theorem tail_count (xs : List (Result E)) (k shots : Nat) (p δ : ℚ) (pos : 0 < δ) :
    (xs.countP (outside k shots p δ) : ℚ) * (shots * δ)^2 ≤
      rejected xs * (shots * δ)^2 + squares k shots p xs := by
  induction xs with
  | nil => simp [rejected,squares,accepted]
  | cons x xs ih =>
    cases x with
    | error e =>
      simp only [List.countP_cons,outside,rejected,refusal,ite_true,Nat.cast_add,Nat.cast_one,
        squares,accepted,List.filterMap_cons,Except.toOption,add_mul,one_mul] at ih ⊢
      rw [add_right_comm]
      exact add_le_add_left ih _
    | ok row =>
      have extra :
          ((if shots * δ ≤ |centered k shots p row| then 1 else 0 : Nat) : ℚ) * (shots * δ)^2 ≤
            centered k shots p row ^ 2 := by
        split
        next h =>
          rw [Nat.cast_one,one_mul]
          exact sq_le_sq.mpr (by rwa [abs_of_nonneg (mul_nonneg (Nat.cast_nonneg _) pos.le)])
        next => simpa using sq_nonneg (centered k shots p row)
      simp only [List.countP_cons,outside,decide_eq_true_eq,rejected,refusal,Bool.false_eq_true,
        ↓reduceIte,Nat.add_zero,Nat.cast_add,squares,accepted,List.filterMap_cons,
        Except.toOption,List.map_cons,List.sum_cons,add_mul] at ih ⊢
      rw [add_comm (centered k shots p row ^ 2),← add_assoc]
      exact add_le_add ih extra

-- An exact finite-source second moment, not an IID variance estimate.
theorem risk (xs : List (Result E)) (k shots : Nat) (p δ : ℚ)
    (nonempty : 0 < xs.length) (issued : 0 < shots) (pos : 0 < δ) :
    (xs.countP (outside k shots p δ) : ℚ) / xs.length ≤
      (rejected xs : ℚ) / xs.length +
        squares k shots p xs / (xs.length * (shots * δ)^2) := by
  have size : (0 : ℚ) < xs.length := by exact_mod_cast nonempty
  have scale : (0 : ℚ) < (shots * δ)^2 := by positivity
  rw [mul_comm (xs.length : ℚ),← div_div,← add_div]
  apply (div_le_div_iff_of_pos_right size).mpr
  rw [← sub_le_iff_le_add', le_div_iff₀ scale,sub_mul]
  exact sub_le_iff_le_add'.mpr (tail_count xs k shots p δ pos)

def returned (xs : List (Result E)) (k : Nat) := ((accepted xs).map (hits k)).sum

-- No successful batch means no conditional frequency, not probability zero.
def conditional (xs : List (Result E)) (k shots : Nat) : Option ℚ :=
  if (accepted xs).length * shots = 0 then none
  else some ((returned xs k : ℚ) / ((accepted xs).length * (shots : ℚ)))

-- Two accepted batches always return key 0. At reference 1/2 and
-- deviation 1/2 every batch is outside, and the post-hoc bound is 1.
theorem biased :
    let row : Counts := fun k => if k = 0 then some 1 else none
    let xs : List (Result Unit) := [.ok row, .ok row]
    conditional xs 0 1 = some 1 ∧
    (xs.countP (outside 0 1 (1/2) (1/2)) : ℚ) / xs.length = 1 ∧
    (rejected xs : ℚ) / xs.length +
      squares 0 1 (1/2) xs / (xs.length * ((1 : ℚ) * (1/2))^2) = 1 := by
  norm_num [conditional, returned, accepted, rejected, refusal, squares, outside,
    centered, hits, Except.toOption, List.filterMap_cons, List.countP_cons]

#print axioms biased

theorem frequency (xs : List (Result E)) (k shots : Nat) (p : ℚ)
    (issued : 0 < shots) (someSuccess : rejected xs < xs.length) :
    let denom := ((xs.length - rejected xs : Nat) : ℚ) * shots
    conditional xs k shots =
      some (p + ((accepted xs).map (centered k shots p)).sum / denom) := by
  intro denom
  have balance := partition xs
  have size : 0 < (accepted xs).length := by omega
  have sum (ys : List Counts) :
      (ys.map (centered k shots p)).sum = ((ys.map (hits k)).sum : ℚ) - ys.length * shots * p := by
    induction ys with
    | nil => simp
    | cons y ys ih =>
      simp only [List.map_cons,List.sum_cons,List.length_cons,ih,Nat.cast_add,Nat.cast_one,centered]
      ring
  have den : denom = (accepted xs).length * (shots : ℚ) := by
    unfold denom
    rw [show xs.length - rejected xs = (accepted xs).length by omega]
  rw [conditional,ite_eq_right (Nat.mul_pos size issued).ne',den,sum,sub_div,
    mul_div_cancel_left₀ _ (show ((accepted xs).length : ℚ) * shots ≠ 0 by positivity)]
  unfold returned
  congr 1
  ring

variable (a : Arithmetic) (zero bad : E) (prepare : UInt64 → Prepare n ℚ E)
    (cursor shots : Nat) (env : TrajectoryController.Entropy E)

def outcomes (input : Except E (Request n ℚ × List (Application ℚ))) (src : Source) :=
  src.map fun stream =>
    (publicCall a zero bad DistributionInput.embed (prepare (stream cursor)) input stream cursor shots env).2

theorem early (stream : Nat → UInt64) (e : E) :
    publicCall a zero bad DistributionInput.embed (prepare (stream cursor)) (.error e) stream cursor shots env =
      if shots = 0 then (cursor,.ok (QuriTrajectoryBridge.counts [])) else (cursor,.error e) := by
  simp [publicCall,QuriTrajectoryBridge.invoke]

-- Forall₂ retains repeated streams and pairs each result with its own seed,
-- prefix and final cursor. Neither a history nor a set of accepted seeds is input.
theorem origins (r : Request n ℚ) (apps : List (Application ℚ)) (src : Source)
    (guide : Guide n) (issued : 0 < shots) :
    List.Forall₂ (fun stream out => Origin a zero bad guide DistributionInput.embed
      (prepare (stream cursor)) r apps stream cursor shots (cursor+1,out)) src
      (outcomes a zero bad prepare cursor shots env (.ok (r,apps)) src) := by
  induction src with
  | nil => exact .nil
  | cons stream src ih =>
    refine .cons ?_ ih
    let out := publicCall a zero bad DistributionInput.embed (prepare (stream cursor)) (.ok (r,apps))
      stream cursor shots env
    have moved : out.1 = cursor+1 := by
      simp [out,publicCall,QuriTrajectoryBridge.invoke,issued.ne']
    rw [← moved]
    exact DistributionLaw.submitted a zero bad guide DistributionInput.embed (prepare (stream cursor)) r apps
      stream cursor shots env

-- The same empirical law applies to CPU results, whose controller and
-- terminal scan differ from the GPU tree.
theorem statistics (ops : List (Op n ℚ)) (initial : V n ℚ) (xs : List (Result E))
    (k : Fin n) (δ : ℚ) (nonempty : 0 < xs.length) (issued : 0 < shots) (pos : 0 < δ) :
    let vs := ops.foldl advance [initial]
    let bins := fun i => (vs.map fun v => TrajectorySpec.born v i).sum
    let p := (density ops initial k k).re / (List.ofFn bins).sum
    (∀ tag, rate xs tag + rate xs (fun e => !tag e) = (rejected xs : ℚ) / xs.length) ∧
    (rejected xs = xs.length → conditional xs k shots = none) ∧
    (0 < (List.ofFn bins).sum →
      p = bins k / (List.ofFn bins).sum ∧ 0 ≤ p ∧ p ≤ 1 ∧
      (xs.countP (outside k shots p δ) : ℚ) / xs.length ≤
        (rejected xs : ℚ) / xs.length + squares k shots p xs / (xs.length * (shots * δ)^2) ∧
      (rejected xs < xs.length →
        conditional xs k shots = some (p + ((accepted xs).map (centered k shots p)).sum /
          (((xs.length - rejected xs : Nat) : ℚ) * shots)))) := by
  intro vs bins p
  refine ⟨split_rejection xs,?_,?_⟩
  · intro all
    have balance := partition xs
    have empty : (accepted xs).length = 0 := by omega
    simp [conditional,empty]
  intro positive
  have eq : p = bins k / (List.ofFn bins).sum := by unfold p; rw [diagonal]
  have nn (i : Fin n) : 0 ≤ bins i := by
    apply List.sum_nonneg
    intro x hx
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hx
    exact add_nonneg (sq_nonneg _) (sq_nonneg _)
  have upper : bins k ≤ (List.ofFn bins).sum := by
    apply List.single_le_sum _ _ (List.mem_ofFn.mpr ⟨k,rfl⟩)
    intro x hx
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
    exact nn i
  refine ⟨eq,eq.symm ▸ div_nonneg (nn k) positive.le,
    eq.symm ▸ div_le_one_of_le₀ upper positive.le,?_,?_⟩
  · exact risk xs k shots p δ nonempty issued pos
  · exact frequency xs k shots p issued

-- The reference is the exact diagonal of this ordered request, normalized
-- by its own total, even when rounded admission permits trace drift.
theorem submitted (r : Request n ℚ) (apps : List (Application ℚ)) (src : Source)
    (k : Fin n) (δ : ℚ) (nonempty : 0 < src.length) (issued : 0 < shots) (pos : 0 < δ) :
    let ops := orderedPlan DistributionInput.embed r (fun i => apps[i]?)
    let vs := ops.foldl advance [start r]
    let bins := fun i => (vs.map fun v => TrajectorySpec.born v i).sum
    let xs := outcomes a zero bad prepare cursor shots env (.ok (r,apps)) src
    let p := (density ops (start r) k k).re / (List.ofFn bins).sum
    (∀ guide, List.Forall₂ (fun stream out => Origin a zero bad guide DistributionInput.embed
      (prepare (stream cursor)) r apps stream cursor shots (cursor+1,out)) src xs) ∧
    (∀ tag, rate xs tag + rate xs (fun e => !tag e) = (rejected xs : ℚ) / src.length) ∧
    (rejected xs = src.length → conditional xs k shots = none) ∧
    (0 < (List.ofFn bins).sum →
      p = bins k / (List.ofFn bins).sum ∧ 0 ≤ p ∧ p ≤ 1 ∧
      (xs.countP (outside k shots p δ) : ℚ) / src.length ≤
        (rejected xs : ℚ) / src.length + squares k shots p xs / (src.length * (shots * δ)^2) ∧
      (rejected xs < src.length →
        conditional xs k shots = some (p + ((accepted xs).map (centered k shots p)).sum /
          (((src.length - rejected xs : Nat) : ℚ) * shots)))) := by
  intro ops vs bins xs p
  have len : xs.length = src.length := List.length_map _
  refine ⟨fun guide => origins a zero bad prepare cursor shots env r apps src guide issued,?_⟩
  rw [← len]
  exact statistics shots ops (start r) xs k δ (len.symm ▸ nonempty) issued pos

open DistributionTrajectory (Tree gpu)
open GpuTrajectorySeeded (specifiedDraw ticks consecutive_ticks)

private theorem next_shot (calls : Actions n ℚ E) (guide : Guide n)
    (ops : List (Op n ℚ)) (v : V n ℚ) (x y : Frame n ℚ) (key : Nat)
    (done : Logged a calls zero bad guide ops v x key y) :
    y.1.1.shot = x.1.1.shot + 1 := by
  have same {xs : List (Op n ℚ)} {u : V n ℚ} {b e : Frame n ℚ} {rs}
      (tr : Trace a calls zero bad guide xs b u e rs) : e.1.1.shot = b.1.1.shot := by
    induction tr with
    | nil => rfl
    | channel _ _ _ _ ih => exact ih
    | gate sent _ ih =>
      rw [ih]
      rename_i start _ _ _ _ _ _ _
      rcases start with ⟨⟨site,state⟩,word⟩
      simp only [execute] at sent
      split at sent <;> cases sent
      rfl
  obtain ⟨mid,_,tr,_,terminal,_⟩ := done
  have h := same tr
  rcases mid with ⟨⟨site,state⟩,word⟩
  simp only [steps] at terminal
  split at terminal
  · cases terminal
  split at terminal <;> cases terminal
  exact congrArg Nat.succ h

-- Apply to either Each in Origin, including the unpublished prefix. A
-- completed shot consumes one word per channel and one terminal word.
theorem key_at (calls : Actions n ℚ E) (tree : Tree n ℚ E) (guide : Guide n)
    (ops : List (Op n ℚ)) (v : V n ℚ) (x y : Frame n ℚ)
    (pre : List Nat) (key : Nat) (tail : List Nat)
    (log : Each a {calls with read := gpu tree} zero bad guide ops v x (pre ++ key::tail) y) :
    let word := (ticks specifiedDraw (pre.length * (channels ops + 1)) x.2).2
    let tick := (specifiedDraw (ticks specifiedDraw (channels ops) word).2).1
    tick < 2^53 ∧ ∃ mid rs,
      Trace a {calls with read := gpu tree} zero bad guide ops ((⟨x.1.1.shot + pre.length,0⟩,v),word) v mid rs ∧
      let read := tree.read mid.1.1 mid.1.2
      read 1 ≠ 0 ∧ key = (FiniteTree.walk read tree.sub
        (fun q => tree.mul (tree.cast q) (read 1)) tick tree.depth).1 - 2^tree.depth := by
  induction pre generalizing x with
  | nil =>
    obtain ⟨next,head,_⟩ := log
    obtain ⟨mid,rs,tr,⟨pos,_,eq⟩,_⟩ := tree_key a calls zero bad guide tree ops v x next key head
    simp only [List.length_nil,zero_mul,ticks]
    refine ⟨?_,mid,rs,tr,pos,eq⟩
    unfold specifiedDraw
    dsimp only
    exact Nat.div_lt_of_lt_mul (by exact BitVec.isLt _)
  | cons k pre ih =>
    obtain ⟨next,head,rest⟩ := log
    obtain ⟨_,_,_,⟨_,step,_⟩,_⟩ := tree_key a calls zero bad guide tree ops v x next k head
    have consume : (ticks specifiedDraw (channels ops + 1) x.2).2 = next.2 := by
      rw [consecutive_ticks]
      exact step.symm
    rw [List.length_cons,Nat.succ_mul,Nat.add_comm (pre.length * _),consecutive_ticks]
    dsimp only
    rw [consume]
    have nextIndex := next_shot a zero bad _ guide ops v x next k head
    have later := ih next rest
    rw [nextIndex, Nat.add_assoc, Nat.add_comm 1] at later
    exact later

open NativeTrajectoryGeometry (leaf children treeElements)

-- Local f32 operations only. No callback receives a frame, tree or key.
structure Kernel (E : Type) where
  squareSum : ℚ → ℚ → Nat
  add : Nat → Nat → Nat
  cast : Nat → Nat
  mul : Nat → Nat → Nat
  sub : Nat → Nat → Nat
  invalid : E

-- Resolve a read through the unique writers, starting at the last level.
def heap (f : Kernel E) (s : V n ℚ) (j : Nat) : Nat :=
  if h : 0 < j ∧ j < n then
    f.add (heap f s (2*j)) (heap f s (2*j+1))
  else if i : j - n < n then
    let z := s ⟨j-n,i⟩
    f.squareSum z.1 z.2
  else 0
termination_by n-j
decreasing_by all_goals omega

def terminalTree (f : Kernel E) (d : Nat) : Tree n ℚ E :=
  ⟨fun _ s => heap f s, f.cast, f.mul, f.sub, d, f.invalid⟩

theorem current_key (calls : Actions n ℚ E) (f : Kernel E) (d : Nat) (dim : n = 2^d)
    (guide : Guide n) (ops : List (Op n ℚ)) (v : V n ℚ) (x y : Frame n ℚ)
    (pre : List Nat) (key : Nat) (tail : List Nat)
    (log : Each a {calls with read := gpu (terminalTree f d)} zero bad guide ops v x
      (pre ++ key::tail) y) :
    let word := (ticks specifiedDraw (pre.length * (channels ops + 1)) x.2).2
    let tick := (specifiedDraw (ticks specifiedDraw (channels ops) word).2).1
    tick < 2^53 ∧ ∃ mid rs,
      Trace a {calls with read := gpu (terminalTree f d)} zero bad guide ops
        ((⟨x.1.1.shot + pre.length,0⟩,v),word) v mid rs ∧
      let s := mid.1.2
      let read := (terminalTree (n := n) f d).read mid.1.1 s
      (∀ i : Fin n, leaf n i < treeElements n ∧
        read (NativeTrajectory.terminalLeafSlot n i) = f.squareSum (s i).1 (s i).2) ∧
      (∀ j, 0 < j → j < n → (children j).2 < treeElements n ∧
        read j = f.add (read (children j).1) (read (children j).2)) ∧
      read 1 ≠ 0 ∧ key < n ∧
      key = (FiniteTree.walk (heap f s) f.sub
        (fun q => f.mul (f.cast q) (heap f s 1)) tick d).1 - n := by
  obtain ⟨lt,mid,rs,tr,pos,eq⟩ :=
    key_at a zero bad calls (terminalTree f d) guide ops v x y pre key tail log
  refine ⟨lt,mid,rs,tr,?_,?_,pos,?_,?_⟩
  · intro i
    unfold NativeTrajectory.terminalLeafSlot leaf treeElements
    refine ⟨by omega, ?_⟩
    change heap f mid.1.2 (n+i.val) = _
    rw [heap]
    simp [i.isLt]
  · intro j hj hn
    simp only [children, treeElements, Nat.mul_comm j 2]
    refine ⟨by omega, ?_⟩
    change heap f mid.1.2 j = _
    rw [heap, dite_eq_left ⟨hj,hn⟩]
    rfl
  · rw [eq]
    simp only [terminalTree]
    generalize (specifiedDraw _).1 = q
    have bound := (FiniteTree.depth (heap f mid.1.2)
      (fun q => f.mul (f.cast q) (heap f mid.1.2 1)) f.sub d q).2
    rw [Nat.pow_succ] at bound
    omega
  · simpa only [terminalTree, ← dim] using eq

#print axioms current_key

#print axioms key_at
#print axioms early
#print axioms submitted
#print axioms frequency
end DistributionFinite
