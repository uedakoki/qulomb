import TrajectorySpec

/-! An exact ordered-field model of a complete binary probability heap.
It is derived from the independent basis order. It knows neither device
comparisons nor their fallback and does not allocate a real memory range. -/
namespace TrajectoryHeapSpec

inductive Complete (F : Type) : Nat → Type where
  | leaf (weight : F) : Complete F 0
  | fork {d : Nat} (left right : Complete F d) : Complete F (d+1)

variable {F : Type}

def weights {d : Nat} : Complete F d → List F
  | .leaf w => [w]
  | .fork l r => weights l ++ weights r

theorem weights_length {d : Nat} (tree : Complete F d) : (weights tree).length = 2^d := by
  induction tree with
  | leaf w => rfl
  | fork l r ihl ihr =>
    simp only [weights,List.length_append,ihl,ihr,pow_succ]
    omega

-- Completeness is a consequence of the dimension, not a condition
-- selecting special input states or a guessed leaf layout.
theorem from_weights (d : Nat) (xs : List F) (size : xs.length = 2^d) :
    ∃ tree : Complete F d, weights tree = xs := by
  induction d generalizing xs with
  | zero =>
    cases xs with
    | nil => simp at size
    | cons w rest =>
      have empty : rest = [] := List.length_eq_zero_iff.mp (by simpa using size)
      subst rest
      exact ⟨.leaf w,rfl⟩
  | succ d ih =>
    have split : xs.length = 2^d+2^d := by rw [size,pow_succ]; omega
    have leftLen : (xs.take (2^d)).length = 2^d := by
      rw [List.length_take,Nat.min_eq_left (by omega)]
    have rightLen : (xs.drop (2^d)).length = 2^d := by
      rw [List.length_drop,split]
      omega
    obtain ⟨left,hl⟩ := ih (xs.take (2^d)) leftLen
    obtain ⟨right,hr⟩ := ih (xs.drop (2^d)) rightLen
    exact ⟨.fork left right,by rw [weights,hl,hr,List.take_append_drop]⟩

def AtDepth (level node : Nat) : Prop := 2^level ≤ node ∧ node < 2^(level+1)

theorem root_depth : AtDepth 0 1 := by unfold AtDepth; decide

theorem children_next_depth {d node : Nat} (atHere : AtDepth d node) :
    AtDepth (d+1) (node*2) ∧ AtDepth (d+1) (node*2+1) := by
  have next : 2^(d+1+1) = (2^d*2)*2 := by rw [pow_succ,pow_succ]
  unfold AtDepth at *
  rw [pow_succ, next]
  rw [pow_succ] at atHere
  omega

-- The guard node < len with len = 2^depth follows from complete
-- geometry; it is not an assumed number of successful device steps.
theorem while_guard {level node depth : Nat} (atHere : AtDepth level node) :
    node < 2^depth ↔ level < depth := by
  constructor
  · intro active
    by_contra! notLess
    exact (not_lt_of_ge ((Nat.pow_le_pow_right (by decide : 0 < 2) notLess).trans atHere.1)) active
  · intro active
    exact atHere.2.trans_le (Nat.pow_le_pow_right (by decide : 0 < 2) active)

variable [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def mass {d : Nat} (tree : Complete F d) : F := (weights tree).sum

omit [LinearOrder F] [IsStrictOrderedRing F] in
@[simp] theorem mass_fork {d : Nat} (l r : Complete F d) :
    mass (.fork l r) = mass l+mass r := by
  simp [mass,weights,List.sum_append]

-- The pure chooser works on exact mass. No floating-point zero guard,
-- encoded draw, or saturated/end-point decision is copied from Rust here.
def rank {d : Nat} : Complete F d → F → Nat
  | .leaf _, _ => 0
  | .fork l r, t =>
    if t < mass l then rank l t else (weights l).length+rank r (t-mass l)

def address {d : Nat} : Complete F d → F → Nat → Nat
  | .leaf _, _, node => node
  | .fork l r, t, node =>
    if t < mass l then address l t (2*node) else address r (t-mass l) (2*node+1)

omit [IsStrictOrderedRing F] in
private theorem prefix_left (l r : List F) (j : Nat) (x : F)
    (picked : TrajectorySpec.interval l j x) : TrajectorySpec.interval (l ++ r) j x := by
  obtain ⟨size,a,b⟩ := picked
  rw [TrajectorySpec.interval,List.length_append,
    List.take_append_of_le_length (by omega : j ≤ l.length),
    List.take_append_of_le_length (by omega : j+1 ≤ l.length)]
  exact ⟨by omega,a,b⟩

private theorem prefix_right (l r : List F) (j : Nat) (x : F)
    (picked : TrajectorySpec.interval r j (x-l.sum)) :
    TrajectorySpec.interval (l ++ r) (l.length+j) x := by
  obtain ⟨size,a,b⟩ := picked
  rw [TrajectorySpec.interval,List.length_append,List.take_append,List.take_append,List.sum_append,
    List.sum_append]
  simp only [Nat.add_sub_cancel_left,Nat.add_assoc,List.take_of_length_le
    (by omega : l.length ≤ l.length+j),List.take_of_length_le
    (by omega : l.length ≤ l.length+(j+1))] at *
  exact ⟨by omega,by linarith,by linarith⟩

theorem rank_interval {d : Nat} (tree : Complete F d) (x : F)
    (nonnegative : ∀ w ∈ weights tree, 0 ≤ w) (lower : 0 ≤ x) (upper : x < mass tree) :
    TrajectorySpec.interval (weights tree) (rank tree x) x := by
  induction tree generalizing x with
  | leaf w => simpa [weights,rank,TrajectorySpec.interval,mass,lower] using upper
  | @fork d l r ihl ihr =>
    have hl : ∀ w ∈ weights l, 0 ≤ w := fun w hw => nonnegative w (by simp [weights,hw])
    have hr : ∀ w ∈ weights r, 0 ≤ w := fun w hw => nonnegative w (by simp [weights,hw])
    rw [mass_fork] at upper
    by_cases hit : x < mass l
    · simpa only [weights,rank,hit,ite_eq_left] using
        prefix_left (weights l) (weights r) (rank l x) x (ihl x hl lower hit)
    · have rightLower : 0 ≤ x-mass l := sub_nonneg.mpr (le_of_not_gt hit)
      have rightUpper : x-mass l < mass r := by linarith
      have picked := ihr (x-mass l) hr rightLower rightUpper
      simpa only [weights,rank,hit,ite_false] using
        prefix_right (weights l) (weights r) (rank r (x-mass l)) x picked

-- Left and right cover adjacent equal-size blocks in increasing basis
-- order, not a reordering chosen to match the implementation.
theorem child_blocks (depth node : Nat) :
    2^depth*(2*node) = 2^(depth+1)*node ∧
    2^depth*(2*node+1) = 2^(depth+1)*node+2^depth := by
  rw [pow_succ]
  constructor <;> ring

-- Descend from any heap node and prove its decoded ordinal, including
-- the right-child +1 in the address and the left-block offset in the rank.
omit [IsStrictOrderedRing F] in
theorem address_rank {d : Nat} (tree : Complete F d) (x : F) (node : Nat) :
    address tree x node = 2^d*node+rank tree x := by
  induction tree generalizing x node with
  | leaf w => simp [address,rank]
  | @fork d l r ihl ihr =>
    by_cases hit : x < mass l
    · simp only [address,rank,hit,ite_eq_left]
      rw [ihl,pow_succ]
      ring
    · simp only [address,rank,hit,ite_false]
      rw [ihr,weights_length,pow_succ]
      ring

-- Independent policy: on an admitted interior draw, each source-side
-- zero-child guard has the same decision as exact left-mass comparison.
theorem zero_guards_are_redundant {left right x : F}
    (lower : 0 ≤ x) (upper : x < left+right) :
    (if left ≤ 0 then false else decide (right ≤ 0 ∨ x < left)) = decide (x < left) := by
  by_cases zl : left ≤ 0
  · have no : ¬ x < left := by linarith
    simp [zl,no]
  · by_cases zr : right ≤ 0
    · have yes : x < left := by linarith
      simp [zl,yes]
    · simp [zl,zr]

-- End-to-end exact mathematical identity: the complete heap built from
-- ordered Born weights returns len+i, so decoding node-len returns the
-- independently selected basis key i. No terminal key premise is needed.
theorem addressed_born_key {n : Nat} (depth : Nat) (v : TrajectorySpec.State n F)
    (dimension : n = 2^depth) (draw : F)
    (nonzero : 0 < TrajectorySpec.mass v) (lo : 0 ≤ draw) (hi : draw < 1) :
    ∃ (tree : Complete F depth) (i : Fin n),
      weights tree = List.ofFn (TrajectorySpec.born v) ∧
      TrajectorySpec.terminal v draw i ∧
      address tree (draw*mass tree) 1 = n+i.val ∧
      address tree (draw*mass tree) 1-n = i.val ∧
      address tree (draw*mass tree) 1 < 2*n := by
  obtain ⟨tree,leafOrder⟩ := from_weights depth (List.ofFn (TrajectorySpec.born v)) (by simpa)
  have norm : mass tree = TrajectorySpec.mass v := congrArg List.sum leafOrder
  have monotone : ∀ w ∈ weights tree, 0 ≤ w := by
    intro w hw
    rw [leafOrder] at hw
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hw
    exact TrajectorySpec.born_nonnegative v i
  let t := draw*mass tree
  have lower : 0 ≤ t := mul_nonneg lo (norm ▸ nonzero).le
  have upper : t < mass tree := by simpa using mul_lt_mul_of_pos_right hi (norm ▸ nonzero)
  have cert := rank_interval tree t monotone lower upper
  have bound : rank tree t < n := by simpa [leafOrder] using cert.1
  have key : address tree t 1 = n+rank tree t := by
    simpa [← dimension] using address_rank tree t 1
  refine ⟨tree,⟨rank tree t,bound⟩,leafOrder,⟨lo,hi,?_⟩,key,?_,?_⟩
  · simpa [t,mass,leafOrder] using cert
  · change address tree t 1-n = rank tree t
    rw [key]
    omega
  · change address tree t 1 < 2*n
    rw [key]
    omega

#print axioms while_guard
#print axioms from_weights
#print axioms rank_interval
#print axioms child_blocks
#print axioms address_rank
#print axioms zero_guards_are_redundant
#print axioms addressed_born_key

end TrajectoryHeapSpec
