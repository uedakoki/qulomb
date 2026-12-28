import BlockProof
import Kraus
open Aeneas Aeneas.Std Block.simulator.density Lean.Grind

namespace NoiseBlock

private theorem fold_focus {S A X : Type} [DecidableEq A]
    (changeAt : S → A → S) (read : S → X) (step : X → X)
    (key : A) (h : ∀ s a, read (changeAt s a) = if a = key then step (read s) else read s)
    (xs : List A) (unique : xs.Nodup) (s : S) :
    read (xs.foldl changeAt s) = if key ∈ xs then step (read s) else read s := by
  induction xs generalizing s with
  | nil => simp
  | cons a xs ih =>
    obtain ⟨noDup, unique⟩ := List.nodup_cons.mp unique
    simp only [List.foldl_cons, ih unique,h,List.mem_cons]
    by_cases ha : a = key
    · subst a
      simp [noDup]
    · simp [ha, Ne.symm ha]

theorem square_focus {S X : Type}
    (action : S → Nat → Nat → S) (read : S → X) (step : X → X)
    (dim row col : Nat) (hr : row < dim) (hc : col < dim) (s : S)
    (leaf : ∀ q i j, read (action q i j) =
      if i = row ∧ j = col then step (read q) else read q) :
    read (square action dim s) = step (read s) := by
  have rowsNodup : (List.range dim).Nodup := List.nodup_range
  have inRow : row ∈ List.range dim := List.mem_range.mpr hr
  have inCol : col ∈ List.range dim := List.mem_range.mpr hc
  have oneRow (q : S) (i : Nat) :
      read ((List.range dim).foldl (fun v j => action v i j) q) =
        if i = row then step (read q) else read q := by
    by_cases h : i = row
    · subst i
      simpa [inCol] using
        fold_focus (action · row ·) read step col
          (fun v j => by simpa using leaf v row j) (List.range dim) rowsNodup q
    · simpa [h] using
        fold_focus (action · i ·) read id col
          (fun v j => by simpa [h] using leaf v i j) (List.range dim) rowsNodup q
  simp only [square,foldFrom,Nat.sub_zero, ← List.range_eq_range']
  simpa [inRow] using fold_focus _ read step row oneRow (List.range dim) rowsNodup s

variable {R : Type} [Lean.Grind.CommSemiring R]
abbrev M (R : Type) := Kraus.Mat Nat R

def store (m : M R) (i j : Nat) (scalar : R) : M R :=
  fun x y => if i = x ∧ j = y then scalar else m x y

def leftValue (dim : Nat) (k rho : M R) (i j : Nat) : R :=
  Kraus.total (List.range dim) (fun inner => k i inner * rho inner j)

def rightValue (dim : Nat) (star : R → R) (k scratch : M R) (i j : Nat) : R :=
  Kraus.total (List.range dim) (fun inner => scratch i inner * star (k j inner))

-- Pointwise effects of the two numeric leaves. The global source block
-- passed as rho is immutable while scratch and destination are distinct.
def cell (dim : Nat) (star : R → R) (k rho : M R) (s : M R × M R)
    (side : Side) (i j : Nat) : M R × M R :=
  match side with
  | .Left => (store s.1 i j (leftValue dim k rho i j), s.2)
  | .Right => (s.1, store s.2 i j (s.2 i j + rightValue dim star k s.1 i j))

theorem pointed_entry (dim : Nat) (star : R → R) (k rho : M R)
    (s : M R × M R) (row col : Nat) (hr : row < dim) (hc : col < dim) :
    (square (cell dim star k rho · .Right) dim
      (square (cell dim star k rho · .Left) dim s)).2 row col =
      s.2 row col + Kraus.branch (List.range dim) star k rho row col := by
  let left := square (cell dim star k rho · .Left) dim s
  have exactLeft (i j : Nat) (hi : i < dim) (hj : j < dim) : left.1 i j = leftValue dim k rho i j := by
    refine square_focus (cell dim star k rho · .Left) (fun x : M R × M R => x.1 i j)
      (fun _ => leftValue dim k rho i j) dim i j hi hj s ?_
    intro x a b
    by_cases h : a = i ∧ b = j
    · obtain ⟨rfl,rfl⟩ := h; simp [cell,store]
    · simp [cell,store,h]
  have dst : left.2 row col = s.2 row col := by
    exact square_focus _ (fun x : M R × M R => x.2 row col) id dim row col hr hc s
      (by intro; simp [cell])
  have right :
      (square (cell dim star k rho · .Right) dim left).2 row col =
        left.2 row col + rightValue dim star k left.1 row col := by
    have both := square_focus (cell dim star k rho · .Right)
      (fun x : M R × M R => (x.1,x.2 row col))
      (fun x : M R × R => (x.1,x.2 + rightValue dim star k x.1 row col))
      dim row col hr hc left ?_
    · exact congrArg Prod.snd both
    · intro x a b
      by_cases h : a = row ∧ b = col
      · obtain ⟨rfl,rfl⟩ := h; simp [cell,store]
      · simp [cell,store,h]
  rw [right,dst]
  congr 1
  have related : ∀ i ∈ List.range dim, left.1 row i =
      Kraus.total (List.range dim) (fun k' => k row k' * rho k' i) :=
    fun i hi => exactLeft row i hr (List.mem_range.mp hi)
  unfold rightValue Kraus.branch
  change Kraus.total (List.range dim) (fun i => left.1 row i * star (k col i)) =
    Kraus.total (List.range dim) (fun i => leftValue dim k rho row i * star (k col i))
  have h (xs : List Nat) (same : ∀ i ∈ xs, left.1 row i = leftValue dim k rho row i) :
      Kraus.total xs (fun i => left.1 row i * star (k col i)) =
        Kraus.total xs (fun i => leftValue dim k rho row i * star (k col i)) := by
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      change left.1 row i * star (k col i) +
        Kraus.total xs (fun j => left.1 row j * star (k col j)) =
        leftValue dim k rho row i * star (k col i) +
          Kraus.total xs (fun j => leftValue dim k rho row j * star (k col j))
      rw [same i List.mem_cons_self, ih (fun j hj => same j (List.mem_cons_of_mem i hj))]
  exact h (List.range dim) related


theorem actual_add_branch (f : core.ops.function.FnMut (M R × M R) (Side × Usize × Usize) Unit)
    (dim : Usize) (star : R → R) (k rho : M R) (s : M R × M R)
    (leaf : ∀ x side (r c : Usize),
      f.call_mut x (side,r,c) = .ok ((),cell dim.val star k rho x side r.val c.val))
    (r c : Nat) (hr : r < dim.val) (hc : c < dim.val) :
    two_sided_cells f dim s ⦃ out =>
      out.2 r c = s.2 r c + Kraus.branch (List.range dim.val) star k rho r c ⦄ := by
  apply WP.spec_mono (actual_two_sides f (cell dim.val star k rho) leaf dim s)
  intro out h
  rw [h]
  exact pointed_entry dim.val star k rho s r c hr hc

private theorem fold_project {S X A : Type} (read : S → X) (act : S → A → S)
    (step : X → A → X) (h : ∀ s a, read (act s a) = step (read s) a) (xs : List A) (s : S) :
    read (xs.foldl act s) = xs.foldl step (read s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih => simp [ih,h]

private theorem fold_additions {G : Type} (xs : List G) (term : G → R) (s : R) :
    xs.foldl (fun x k => x + term k) s = s + Kraus.total xs term := by
  induction xs generalizing s with
  | nil => exact (AddCommMonoid.add_zero s).symm
  | cons x xs ih =>
    rw [List.foldl_cons,ih]
    change s + term x + Kraus.total xs term = s + (term x + Kraus.total xs term)
    exact Semiring.add_assoc _ _ _

-- This step keeps the true non-target block completely separate from the
-- inner row and column. All Kraus operands of that block contribute once.
theorem blocks_accumulate {S G : Type}
    (action : S → Nat → Nat → G → S) (read : S → R) (term : G → R)
    (n mask row col : Nat) (r : row < n) (c : col < n)
    (mr : row &&& mask = 0) (mc : col &&& mask = 0)
    (ops : List G) (s : S)
    (leaf : ∀ q i j k, read (action q i j k) =
      if i = row ∧ j = col then read q + term k else read q) :
    read (foldFrom (rowStep action mask n ops) n 0 s) = read s + Kraus.total ops term := by
  have colAct (q : S) (i j : Nat) :
      read (columnStep action mask i ops q j) =
        if i = row ∧ j = col then read q + Kraus.total ops term else read q := by
    unfold columnStep
    by_cases eq : i = row ∧ j = col
    · obtain ⟨rfl,rfl⟩ := eq
      simp only [mc,↓reduceIte,true_and]
      have h := fold_project read (fun state k => action state i j k)
        (fun x k => x + term k) (fun state k => by simp [leaf]) ops q
      exact h.trans (fold_additions ops term (read q))
    · by_cases pass : j &&& mask = 0
      · rw [ite_eq_left pass,ite_eq_right eq]
        have h := fold_project read (fun state k => action state i j k) (fun x _ => x)
          (fun state k => by rw [leaf,ite_eq_right eq]) ops q
        rw [h]; simp
      · rw [ite_eq_right pass,ite_eq_right eq]
  have rowAct (q : S) (i : Nat) :
      read (rowStep action mask n ops q i) =
        if i = row then read q + Kraus.total ops term else read q := by
    unfold rowStep
    by_cases eq : i = row
    · subst i
      simp only [mr,↓reduceIte]
      simpa [foldFrom, ← List.range_eq_range',List.mem_range.mpr c] using
        fold_focus (columnStep action mask row ops) read (· + Kraus.total ops term) col
        (fun state j => by simpa using colAct state row j) (List.range n) List.nodup_range q
    · by_cases pass : i &&& mask = 0
      · rw [ite_eq_left pass,ite_eq_right eq]
        simpa [foldFrom, ← List.range_eq_range'] using
          fold_focus (columnStep action mask i ops) read id col
          (fun state j => by simp [colAct,eq]) (List.range n) List.nodup_range q
      · rw [ite_eq_right pass,ite_eq_right eq]
  simpa [foldFrom, ← List.range_eq_range',List.mem_range.mpr r] using
    fold_focus (rowStep action mask n ops) read (· + Kraus.total ops term) row rowAct
      (List.range n) List.nodup_range s

theorem actual_accumulates_channel {S G : Type}
    (f : core.ops.function.FnMut S (Usize × Usize × G) Unit)
    (action : S → Nat → Nat → G → S)
    (call : ∀ q (r c : Usize) k, f.call_mut q (r,c,k) = .ok ((),action q r.val c.val k))
    (read : S → R) (dim : Nat) (star : R → R) (matrix : G → M R) (rho : M R)
    (baseRow baseCol row col : Nat) (len mask : Usize) (ops : Slice G) (s : S)
    (r : baseRow < len.val) (c : baseCol < len.val)
    (mr : baseRow &&& mask.val = 0) (mc : baseCol &&& mask.val = 0)
    (leaf : ∀ q i j k, read (action q i j k) =
      if i = baseRow ∧ j = baseCol
      then read q + Kraus.branch (List.range dim) star (matrix k) rho row col else read q) :
    kraus_blocks f len mask ops s ⦃ out =>
      read out = read s +
        Kraus.channel (List.range dim) star (ops.val.map matrix) rho row col ⦄ := by
  apply WP.spec_mono (actual_blocks f action call len mask ops s)
  intro out h
  rw [h, blocks_accumulate action read _ _ _ _ _ r c mr mc ops.val s leaf]
  simp [Kraus.channel,Kraus.total,List.foldr_map]

/-- info: 'NoiseBlock.actual_add_branch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_add_branch
/-- info: 'NoiseBlock.actual_accumulates_channel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_accumulates_channel
end NoiseBlock
