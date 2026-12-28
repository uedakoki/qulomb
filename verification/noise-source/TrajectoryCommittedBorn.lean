import TrajectoryHeapSource
import TrajectoryBranchLive

/-! Conditional refinement of the successful terminal path. The source
projection describes the pass with a positive finite root, not sentinel or
driver behavior. All reported arithmetic residuals are local. -/

namespace TrajectoryCommittedBorn

open TrajectoryHeapSpec TrajectoryHeapSource
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def walk {F : Type} (step : Nat × F → Nat × F) : Nat → Nat × F → Nat × F
  | 0, state => state
  | left+1, state => walk step left (step state)

-- Check the Rust while predicate, not a fixed observed termination count.
theorem native_stops {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (sub : F → F → F) (read : Nat → F) (depth node : Nat) (threshold : F)
    {level : Nat} (atHere : AtDepth level node) :
    AtDepth (level+depth) (walk (TrajectoryStatePath.nextNode sub read) depth (node,threshold)).1 := by
  induction depth generalizing node threshold level with
  | zero => simpa [walk] using atHere
  | succ depth ih =>
    obtain ⟨hl,hr⟩ := children_next_depth atHere
    simp only [walk,TrajectoryStatePath.nextNode,NativeTrajectory.terminalStep]
    rw [show level+(depth+1) = level+1+depth by omega]
    split
    · exact ih (node*2+1) threshold hr
    · split
      · exact ih (node*2) threshold hl
      · exact ih (node*2+1) (sub threshold (read (node*2))) hr

theorem native_while (sub : F → F → F) (read : Nat → F) (threshold : F) (depth k : Nat) :
    NativeTrajectory.terminalActive (walk (TrajectoryStatePath.nextNode sub read) k (1,threshold)).1
      (2^depth) = decide (k < depth) := by
  have index := native_stops sub read k 1 threshold root_depth
  simp only [Nat.zero_add] at index
  simp [NativeTrajectory.terminalActive,while_guard index]

-- Every arithmetic premise refers to the addressed producer read. The
-- leaf addresses for a subtree at node k are 2^d*k+i in left-to-right order.
def LocalAdds (read : Nat → F) (err : F) : {d : Nat} → Complete F d → Nat → Prop
  | _, .leaf _, _ => True
  | _, .fork l r, node =>
    |read node-(read (node*2)+read (node*2+1))| ≤ err ∧
    LocalAdds read err l (node*2) ∧ LocalAdds read err r (node*2+1)

def LeafReads (read : Nat → F) (err : F) {d : Nat} (tree : Complete F d) (node : Nat) : Prop :=
  ∀ i : Fin (weights tree).length, |read (2^d*node+i.val)-(weights tree)[i.val]| ≤ err

def heapBudget (leaf add : F) : Nat → F
  | 0 => leaf
  | d+1 => add + heapBudget leaf add d + heapBudget leaf add d

-- Root and all descendants, so a reached turn can use both weights with
-- their own derived arithmetic bound rather than taking read accuracy on faith.
def HeapBounds (read : Nat → F) (budget : Nat → F) :
    {d : Nat} → Complete F d → Nat → Prop
  | _, .leaf w, node => |read node-w| ≤ budget 0
  | _, @Complete.fork _ d l r, node =>
    |read node-mass (.fork l r)| ≤ budget (d+1) ∧
    HeapBounds read budget l (node*2) ∧ HeapBounds read budget r (node*2+1)

omit [IsStrictOrderedRing F] in
private theorem heap_root (read : Nat → F) (budget : Nat → F) {d : Nat}
    (tree : Complete F d) (node : Nat) (h : HeapBounds read budget tree node) :
    |read node-mass tree| ≤ budget d := by
  cases tree with
  | leaf _ => simpa [mass,weights,HeapBounds] using h
  | fork _ _ => exact h.1

theorem heap_from_local (read : Nat → F) (leafErr addErr : F) {d : Nat}
    (tree : Complete F d) (node : Nat) (leaves : LeafReads read leafErr tree node)
    (adds : LocalAdds read addErr tree node) : HeapBounds read (heapBudget leafErr addErr) tree node := by
  induction tree generalizing node with
  | leaf _ =>
    simpa [LeafReads,weights,HeapBounds,heapBudget] using leaves ⟨0,by simp [weights]⟩
  | @fork d l r ihl ihr =>
    obtain ⟨round,leftAdds,rightAdds⟩ := adds
    have leftLeaves : LeafReads read leafErr l (node*2) := by
      intro i
      have j : i.val < (weights (.fork l r)).length := by
        simp only [weights,List.length_append]
        omega
      have same : 2^d*(node*2)+i.val = 2^(d+1)*node+i.val := by rw [pow_succ]; ring
      simpa only [same,weights,List.getElem_append_left i.isLt] using leaves ⟨i.val,j⟩
    have rightLeaves : LeafReads read leafErr r (node*2+1) := by
      intro i
      have j : (weights l).length+i.val < (weights (.fork l r)).length := by
        simp only [weights,List.length_append]
        omega
      have same : 2^d*(node*2+1)+i.val = 2^(d+1)*node+((weights l).length+i.val) := by
        calc
          _ = 2^(d+1)*node+(2^d+i.val) := by rw [pow_succ]; ring
          _ = _ := congrArg (fun x => 2^(d+1)*node+(x+i.val)) (weights_length l).symm
      have offset : (weights l).length+i.val-(weights l).length = i.val := by omega
      have inside : ¬(weights l).length+i.val < (weights l).length := by omega
      simpa only [same,weights,List.getElem_append_right (Nat.le_of_not_lt inside),offset] using
        leaves ⟨(weights l).length+i.val,j⟩
    have left := ihl (node*2) leftLeaves leftAdds
    have right := ihr (node*2+1) rightLeaves rightAdds
    refine ⟨?_,left,right⟩
    rw [mass_fork]
    exact TrajectoryStatePath.terminal_node (heap_root _ _ _ _ left) (heap_root _ _ _ _ right) round

-- A certificate on the independently visited path. No field requires the
-- implementation's final node/leaf, or even that a single turn agrees.
-- The recursively used machine residual is computed by the projected
-- source step rather than supplied by the reference traversal.
def CheckedPath (sub : F → F → F) (read : Nat → F) (weightErr : Nat → F) (subErr : F) :
    {depth : Nat} → Complete F depth → Nat → F → F → F → Prop
  | _, .leaf _, _, _, _, _ => True
  | _, @Complete.fork _ d l r, node, t, a, e =>
    let left := read (node*2)
    let w := weightErr d
    let observed := TrajectoryStatePath.nextNode sub read (node,a)
    (mass l ≤ -w ∨ w < mass l) ∧ (mass r ≤ -w ∨ w < mass r) ∧
    (mass l-t ≤ -(w+e) ∨ w+e < mass l-t) ∧
    |sub a left-(a-left)| ≤ subErr ∧
    (if t < mass l then CheckedPath sub read weightErr subErr l (node*2) t observed.2 (subErr+e+w)
      else CheckedPath sub read weightErr subErr r (node*2+1) (t-mass l) observed.2 (subErr+e+w))

theorem address_from_reached (sub : F → F → F) (read : Nat → F) (weightErr : Nat → F) (subErr : F)
    {depth : Nat} (tree : Complete F depth) (node : Nat) (t a e : F)
    (nonneg : ∀ w ∈ weights tree, 0 ≤ w) (lower : 0 ≤ t) (upper : t < mass tree)
    (threshold : |a-t| ≤ e) (heap : HeapBounds read weightErr tree node) (checks : CheckedPath sub read weightErr subErr tree node t a e) :
    (walk (TrajectoryStatePath.nextNode sub read) depth (node,a)).1 = address tree t node := by
  induction tree generalizing node t a e with
  | leaf _ => rfl
  | @fork depth l r ihl ihr =>
    have hl : ∀ w ∈ weights l, 0 ≤ w := fun w hw => nonneg w (by simp [weights,hw])
    have hr : ∀ w ∈ weights r, 0 ≤ w := fun w hw => nonneg w (by simp [weights,hw])
    rw [mass_fork] at upper
    obtain ⟨_, heapLeft, heapRight⟩ := heap
    have cl := heap_root _ _ _ _ heapLeft
    have cr := heap_root _ _ _ _ heapRight
    obtain ⟨ml,mr,gap,round,rest⟩ := checks
    let observed := TrajectoryStatePath.nextNode sub read (node,a)
    have step : observed.1 = (exactChild node (mass l) t).1 ∧
        |observed.2 - (exactChild node (mass l) t).2| ≤ subErr+e+weightErr depth :=
      bounded_partition_child node sub (List.sum_nonneg hl) lower upper cl cr threshold ml mr gap round
    have idx : 2*node = node*2 := by omega
    by_cases go : t < mass l
    · have same : observed = (node*2,observed.2) := by
        apply Prod.ext
        · simpa [exactChild,go] using step.1
        · rfl
      have nextError : |observed.2-t| ≤ subErr+e+weightErr depth := by
        simpa [exactChild,go] using step.2
      change (walk (TrajectoryStatePath.nextNode sub read) depth observed).1 = _
      rw [same]
      simpa only [address,go,ite_true,idx] using
        ihl (node*2) t observed.2 _ hl lower go nextError heapLeft (by simpa [go] using rest)
    · have same : observed = (node*2+1,observed.2) := by
        apply Prod.ext
        · simpa [exactChild,go] using step.1
        · rfl
      have nextError : |observed.2-(t-mass l)| ≤ subErr+e+weightErr depth := by
        simpa [exactChild,go] using step.2
      change (walk (TrajectoryStatePath.nextNode sub read) depth observed).1 = _
      rw [same]
      simpa only [address,go,ite_false,idx] using
        ihr (node*2+1) (t-mass l) observed.2 _ hr (by linarith [le_of_not_gt go]) (by linarith)
          nextError heapRight (by simpa [go] using rest)

-- The u64 cast is identified only where the external width/transport
-- premise is available (the existing guard); here the natural key
-- is proved equal to the independently selected basis ordinal.
theorem source_key_from_reached {n : Nat} (depth : Nat) (dimension : n = 2^depth)
    (v : TrajectorySpec.State n F) (draw : F) (tree : Complete F depth)
    (leafOrder : weights tree = List.ofFn (TrajectorySpec.born v))
    (positive : 0 < TrajectorySpec.mass v) (lo : 0 ≤ draw) (hi : draw < 1)
    (mul sub : F → F → F) (read : Nat → F) (weightErr : Nat → F) (subErr storedDraw startErr : F)
    (start : |(NativeTrajectory.terminalStart mul storedDraw read).2-draw*mass tree| ≤ startErr)
    (heap : HeapBounds read weightErr tree 1)
    (checks : CheckedPath sub read weightErr subErr tree 1 (draw*mass tree)
      (NativeTrajectory.terminalStart mul storedDraw read).2 startErr) :
    let node := (walk (TrajectoryStatePath.nextNode sub read) depth
      (NativeTrajectory.terminalStart mul storedDraw read)).1
    ∃ i : Fin n, TrajectorySpec.terminal v draw i ∧
      node = n+i.val ∧ NativeTrajectory.terminalKey node n = i.val ∧ node < 2*n := by
  have norm : mass tree = TrajectorySpec.mass v := congrArg List.sum leafOrder
  have monotone : ∀ w ∈ weights tree, 0 ≤ w := by
    intro w hw
    rw [leafOrder] at hw
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hw
    exact TrajectorySpec.born_nonnegative v i
  let t := draw*mass tree
  have lower : 0 ≤ t := mul_nonneg lo (norm ▸ positive).le
  have upper : t < mass tree := by simpa using mul_lt_mul_of_pos_right hi (norm ▸ positive)
  have picked := rank_interval tree t monotone lower upper
  have bound : rank tree t < n := by simpa [leafOrder] using picked.1
  have eq := address_from_reached sub read weightErr subErr tree 1 t _ startErr monotone lower upper start heap checks
  have key : address tree t 1 = n+rank tree t := by simpa [← dimension] using address_rank tree t 1
  simp only [NativeTrajectory.terminalStart] at eq
  refine ⟨⟨rank tree t,bound⟩,⟨lo,hi,?_⟩,eq.trans key,?_,?_⟩
  · simpa [t,mass,leafOrder] using picked
  · change NativeTrajectory.terminalKey _ n = rank tree t
    rw [show NativeTrajectory.terminalStart mul storedDraw read = (1,mul storedDraw (read 1)) from rfl,
      eq, key, NativeTrajectory.terminalKey, Nat.add_sub_cancel_left]
  · have d := eq.trans key
    change (walk (TrajectoryStatePath.nextNode sub read) depth (1,mul storedDraw (read 1))).1 < 2*n
    rw [d]
    omega

-- The selected branch's committed lanes feed the actual source leaf slots.
-- Local writes give the leaf/root/threshold bounds, not an assumed key.
theorem source_key_from_commit {E : Type} {n : Nat}
    (depth : Nat) (dimension : n = 2^depth) (v : TrajectorySpec.State n F)
    {original output : GpuTrajectoryProtocol.State F}
    {transition : Except E (GpuTrajectoryProtocol.State F)} {e : F}
    (committed : GpuTrajectoryProtocol.commit original transition = (output,.ok ()) ∧
      ∀ i : Fin n, TrajectoryNormalizationBound.close e (output i) (v i))
    (draw storedDraw : F) (lo : 0 ≤ draw) (hi : draw < 1) (positive : 0 < TrajectorySpec.mass v)
    (tree : Complete F depth) (leafOrder : weights tree = List.ofFn (TrajectorySpec.born v))
    (read : Nat → F) (mul sub : F → F → F)
    (leafRound addRound subRound mag drawRound mulRound maxRoot : F)
    (fits : ∀ i : Fin n, |(v i).1| ≤ mag ∧ |(v i).2| ≤ mag)
    (leafWrites : ∀ i : Fin n,
      |read (NativeTrajectory.terminalLeafSlot n i.val)-((output i).1^2+(output i).2^2)| ≤ leafRound)
    (adds : LocalAdds read addRound tree 1)
    (castDraw : |storedDraw-draw| ≤ drawRound) (rootFits : |read 1| ≤ maxRoot)
    (launchPositive : 0 < read 1)
    (roundMul : |mul storedDraw (read 1)-storedDraw*read 1| ≤ mulRound)
    (checks :
      let budget := heapBudget (leafRound+2*(e*(2*mag+e))) addRound
      CheckedPath sub read budget subRound tree 1 (draw*mass tree)
        (NativeTrajectory.terminalStart mul storedDraw read).2
        (mulRound+drawRound*maxRoot+budget depth)) :
    let node := (walk (TrajectoryStatePath.nextNode sub read) depth
      (NativeTrajectory.terminalStart mul storedDraw read)).1
    GpuTrajectoryProtocol.commit original transition = (output,.ok ()) ∧
    0 < read 1 ∧ ∃ i : Fin n, TrajectorySpec.terminal v draw i ∧
      node = n+i.val ∧ NativeTrajectory.terminalKey node n = i.val ∧ node < 2*n := by
  have leaves : LeafReads read (leafRound+2*(e*(2*mag+e))) tree 1 := by
    intro i
    have hIndex : i.val < n := by simpa [leafOrder] using i.isLt
    let j : Fin n := ⟨i.val,hIndex⟩
    have h : (weights tree)[i.val] = TrajectorySpec.born v j := by
      simp only [leafOrder,List.getElem_ofFn]
      rfl
    rw [h,Nat.mul_one,← dimension]
    exact TrajectoryStatePath.terminal_leaf (committed.2 j) (fits j) (leafWrites j)
  have heap := heap_from_local read _ addRound tree 1 leaves adds
  have root := heap_root _ _ _ _ heap
  have unit : |draw| ≤ 1 := by simpa [abs_of_nonneg lo] using hi.le
  have threshold := TrajectoryStatePath.root_threshold unit rootFits castDraw root roundMul
  exact ⟨committed.1,launchPositive,source_key_from_reached depth dimension v draw tree leafOrder
    positive lo hi mul sub read _ subRound storedDraw _ threshold heap checks⟩

#print axioms heap_from_local
#print axioms source_key_from_commit

#print axioms native_while
#print axioms address_from_reached
#print axioms source_key_from_reached

end TrajectoryCommittedBorn
