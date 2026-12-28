import Block.Funs
open Aeneas Aeneas.Std Block.simulator.density

namespace NoiseBlock

-- A suffix of a finite index interval, processed in ascending order.
def foldFrom {S : Type} (step : S → Nat → S) (bound start : Nat) (s : S) : S :=
  (List.range' start (bound - start)).foldl step s

private theorem fold_next {S : Type} (step : S → Nat → S) (bound start : Nat) (s : S)
    (h : start < bound) :
    foldFrom step bound start s = foldFrom step bound (start+1) (step s start) := by
  have hs : bound-start = bound-(start+1)+1 := by omega
  unfold foldFrom
  rw [hs,List.range'_succ]
  rfl

private theorem indexed_loop {S : Type} (bound : Nat) (step : S → Nat → S)
    (body : S × Usize → Result (ControlFlow (S × Usize) S))
    (advance : ∀ s i, i.val < bound → body (s,i) ⦃ r =>
      match r with
      | .done _ => False
      | .cont (next,j) => next = step s i.val ∧ j.val = i.val+1 ⦄)
    (stop : ∀ s i, bound ≤ i.val → body (s,i) = .ok (.done s))
    (s : S) (i : Usize) (h : i.val ≤ bound) :
    loop body (s,i) ⦃ out => out = foldFrom step bound i.val s ⦄ := by
  let expected := foldFrom step bound i.val s
  let inv : S × Usize → Prop := fun (q,j) => j.val ≤ bound ∧ foldFrom step bound j.val q = expected
  let length : S × Usize → Nat := fun (_,j) => bound-j.val
  apply loop.spec_decr_nat length inv
  · rintro ⟨q,j⟩ ⟨hb,he⟩
    by_cases hj : j.val < bound
    · apply WP.spec_mono (advance q j hj)
      intro r hr
      cases r with
      | done v => exact False.elim hr
      | cont p =>
        obtain ⟨v,k⟩ := p
        obtain ⟨rfl, hk⟩ := hr
        exact ⟨⟨by omega, by rw [hk, ← fold_next step bound j.val q hj]; exact he⟩, by simp [length,hk]; omega⟩
    · rw [stop q j (by omega)]
      have z : bound-j.val = 0 := by omega
      simpa [expected,foldFrom,z] using he
  · exact ⟨h,rfl⟩

private theorem indexed_ops {S G : Type}
    (f : core.ops.function.FnMut S (Usize × Usize × G) Unit)
    (action : S → Nat → Nat → G → S)
    (apply : ∀ s (row col : Usize) g, f.call_mut s (row,col,g) = .ok ((),action s row.val col.val g))
    (ops : Slice G) (s : S) (r c : Usize) (i : Usize)
    (hi : i.val ≤ ops.val.length) :
    kraus_blocks_loop0_loop0_loop0 f ops s r c i ⦃ out =>
      out = (ops.val.drop i.val).foldl (fun state g => action state r.val c.val g) s ⦄ := by
  let step := fun (state : S) (i : Nat) =>
    match ops.val[i]? with
    | some g => action state r.val c.val g
    | none => state
  let rec fold_ops (states : S) (tail : Nat) (ht : tail ≤ ops.val.length) :
      foldFrom step ops.val.length tail states =
        (ops.val.drop tail).foldl (fun state g => action state r.val c.val g) states := by
    by_cases b : tail < ops.val.length
    · rw [fold_next _ _ _ _ b, List.drop_eq_getElem_cons b, List.foldl_cons, fold_ops]
      · simp [step, List.getElem?_eq_getElem b]
      · omega
    · have e : ops.val.length-tail = 0 := by omega
      simp [foldFrom,e,List.drop_eq_nil_of_le (by omega : ops.val.length ≤ tail)]
  termination_by ops.val.length - tail
  unfold kraus_blocks_loop0_loop0_loop0
  refine WP.spec_mono (indexed_loop ops.val.length step _ ?_ ?_ s i hi) ?_
  · intro state j hj
    unfold kraus_blocks_loop0_loop0_loop0.body
    have h : j < Slice.len ops := by scalar_tac
    simp only [h, ↓reduceIte]
    step
    rw [apply]
    step
    simp [step, *]
  · intro state j hj
    have h : ¬ j < Slice.len ops := by scalar_tac
    simp [kraus_blocks_loop0_loop0_loop0.body,h]
  · intro out hout
    exact hout.trans (fold_ops s i.val hi)


def columnStep {S G : Type} (action : S → Nat → Nat → G → S)
    (mask row : Nat) (ops : List G) (s : S) (col : Nat) : S :=
  if col &&& mask = 0 then ops.foldl (fun q g => action q row col g) s else s

def rowStep {S G : Type} (action : S → Nat → Nat → G → S)
    (mask len : Nat) (ops : List G) (s : S) (row : Nat) : S :=
  if row &&& mask = 0 then foldFrom (columnStep action mask row ops) len 0 s else s

private theorem mask_value (x y : Usize) :
    ((x &&& y) = 0#usize) = (x.val &&& y.val = 0) := by
  have z : (0#usize : Usize).val = 0 := by scalar_tac
  apply propext
  constructor
  · intro h
    have e := congrArg UScalar.val h
    simpa only [UScalar.val_and,z] using e
  · intro h
    apply UScalar.eq_of_val_eq
    simpa only [UScalar.val_and,z] using h

private theorem columns {S G : Type} (f : core.ops.function.FnMut S (Usize × Usize × G) Unit)
    (action : S → Nat → Nat → G → S)
    (apply : ∀ s (r c : Usize) g, f.call_mut s (r,c,g) = .ok ((),action s r.val c.val g))
    (len mask : Usize) (ops : Slice G) (s : S) (r c : Usize) (hc : c ≤ len) :
    kraus_blocks_loop0_loop0 f len mask ops s r c ⦃ out =>
      out = foldFrom (columnStep action mask.val r.val ops.val) len.val c.val s ⦄ := by
  unfold kraus_blocks_loop0_loop0
  refine indexed_loop len.val _ _ ?_ ?_ s c (by scalar_tac)
  · intro state j hj
    unfold kraus_blocks_loop0_loop0.body
    have h : j < len := by scalar_tac
    simp [h,lift,mask_value]
    by_cases hm : j.val &&& mask.val = 0
    · simp only [hm, ↓reduceIte]
      step with indexed_ops f action apply ops state r j 0#usize (by simp)
      step
      simp [columnStep, *]
    · simp only [hm, ↓reduceIte]
      step
      simp [columnStep, *]
  · intro state j hj
    have h : ¬j < len := by scalar_tac
    simp [kraus_blocks_loop0_loop0.body,h]

theorem actual_blocks {S G : Type} (f : core.ops.function.FnMut S (Usize × Usize × G) Unit)
    (action : S → Nat → Nat → G → S)
    (apply : ∀ s (r c : Usize) g, f.call_mut s (r,c,g) = .ok ((),action s r.val c.val g))
    (len mask : Usize) (ops : Slice G) (s : S) :
    kraus_blocks f len mask ops s ⦃ out =>
      out = foldFrom (rowStep action mask.val len.val ops.val) len.val 0 s ⦄ := by
  unfold kraus_blocks kraus_blocks_loop0
  refine indexed_loop len.val _ _ ?_ ?_ s 0#usize (by simp)
  · intro state j hj
    unfold kraus_blocks_loop0.body
    have h : j < len := by scalar_tac
    simp [h,lift,mask_value]
    by_cases hm : j.val &&& mask.val = 0
    · simp only [hm, ↓reduceIte]
      step with columns f action apply len mask ops state j 0#usize (by scalar_tac)
      step
      simp [rowStep, *]
    · simp only [hm, ↓reduceIte]
      step
      simp [rowStep, *]
  · intro state j hj
    have h : ¬j < len := by scalar_tac
    simp [kraus_blocks_loop0.body,h]


def square {S : Type} (action : S → Nat → Nat → S) (dim : Nat) (s : S) : S :=
  foldFrom (fun q r => foldFrom (fun v c => action v r c) dim 0 q) dim 0 s

private theorem square_columns {S : Type} (f : core.ops.function.FnMut S (Side × Usize × Usize) Unit)
    (action : S → Side → Nat → Nat → S)
    (apply : ∀ s side (r c : Usize), f.call_mut s (side,r,c) = .ok ((),action s side r.val c.val))
    (dim : Usize) (side : Side) (s : S) (row column : Usize) (hc : column ≤ dim) :
    square_cells_loop0_loop0 f dim side s row column ⦃ out =>
      out = foldFrom (fun q c => action q side row.val c) dim.val column.val s ⦄ := by
  unfold square_cells_loop0_loop0
  refine indexed_loop dim.val _ _ ?_ ?_ s column (by scalar_tac)
  · intro state j hj
    have h : j < dim := by scalar_tac
    simp [square_cells_loop0_loop0.body,h,apply]
    step
    simp [*]
  · intro state j hj
    have h : ¬ j < dim := by scalar_tac
    simp [square_cells_loop0_loop0.body,h]

private theorem square_rows {S : Type} (f : core.ops.function.FnMut S (Side × Usize × Usize) Unit)
    (action : S → Side → Nat → Nat → S)
    (apply : ∀ s side (r c : Usize), f.call_mut s (side,r,c) = .ok ((),action s side r.val c.val))
    (dim : Usize) (side : Side) (s : S) :
    square_cells f dim side s ⦃ out =>
      out = square (fun q r c => action q side r c) dim.val s ⦄ := by
  unfold square_cells square_cells_loop0 square
  refine indexed_loop dim.val _ _ ?_ ?_ s 0#usize (by simp)
  · intro state j hj
    have h : j < dim := by scalar_tac
    simp only [square_cells_loop0.body,h,↓reduceIte]
    step with square_columns f action apply dim side state j 0#usize (by scalar_tac)
    step
    simp [*]
  · intro state j hj
    have h : ¬j < dim := by scalar_tac
    simp [square_cells_loop0.body,h]

theorem actual_two_sides {S : Type} (f : core.ops.function.FnMut S (Side × Usize × Usize) Unit)
    (action : S → Side → Nat → Nat → S)
    (apply : ∀ s side (r c : Usize), f.call_mut s (side,r,c) = .ok ((),action s side r.val c.val))
    (dim : Usize) (s : S) :
    two_sided_cells f dim s ⦃ out =>
      out = square (fun q r c => action q .Right r c) dim.val
        (square (fun q r c => action q .Left r c) dim.val s) ⦄ := by
  unfold two_sided_cells
  step with square_rows f action apply dim .Left s
  step with square_rows f action apply dim .Right visit1
  simp [*]

/-- info: 'NoiseBlock.actual_two_sides' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_two_sides
/-- info: 'NoiseBlock.actual_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_blocks
end NoiseBlock
