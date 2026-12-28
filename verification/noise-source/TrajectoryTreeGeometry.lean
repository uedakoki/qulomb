import Geometry
import Lean.Elab.Command
import Lean.Util.CollectAxioms
import NativeTrajectoryGeometry
import TrajectoryCommittedBorn

namespace TrajectoryTreeGeometry

open NativeTrajectoryGeometry
open TrajectoryHeapSpec (AtDepth Complete)

inductive Backend where
  | metal
  | cuda

def first : Backend → Nat → Nat
  | .metal => metalFirst
  | .cuda => cudaFirst

def levels : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, count =>
    if count = 0 then [] else count :: levels fuel (next count)

def dependencyOrder : Nat → List Nat
  | 0 => []
  | depth + 1 => 2^depth :: dependencyOrder depth

private theorem half (d : Nat) : 2^(d+1) / 2 = 2^d := by
  rw [Nat.pow_succ]
  omega

private theorem halves (d : Nat) : levels (d+1) (2^d / 2) = dependencyOrder d := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [half, levels, ite_eq_right (Nat.ne_of_gt (Nat.two_pow_pos _)), next, ih, dependencyOrder]

-- This consumes the recognized live Rust start, not an input assumption
-- that every expected level has already been visited.
theorem source_levels (b : Backend) (depth : Nat) :
    levels (depth+1) (first b (2^depth)) = dependencyOrder depth := by
  cases b
  · exact halves depth
  · exact halves depth

inductive Stage where
  | leaves
  | parent (start : Nat)
  | outcome
  deriving DecidableEq

def sourceStages (b : Backend) (depth : Nat) : List Stage :=
  [.leaves] ++ (levels (depth+1) (first b (2^depth))).map .parent ++ [.outcome]

def work (len : Nat) : Stage → Nat
  | .leaves => len
  | .parent count => count
  | .outcome => sampleWork

theorem leaves_fit (len lane : Nat) (h : lane < len) :
    leaf len lane < treeElements len := by
  unfold leaf treeElements
  omega

theorem parent_uses_immediately_preceding_level (k lane : Nat) (h : lane < 2^k) :
    let p := parent (2^k) lane
    let (left, right) := children p
    2^(k+1) ≤ left ∧ left < 2^(k+2) ∧
    2^(k+1) ≤ right ∧ right < 2^(k+2) := by
  dsimp [children, parent]
  rw [Nat.pow_succ (2 : Nat) (k+1), Nat.pow_succ (2 : Nat) k]
  omega

theorem admitted_tree_bounds (depth raw adjusted page : Nat)
    (bytes : raw = treeBytes (2^depth)) (notShrunk : raw ≤ adjusted)
    (admitted : adjusted ≤ page) (reported : page < 2^40) :
    2^depth ≤ 2^36 := by
  by_cases small : depth ≤ 36
  · exact Nat.pow_le_pow_right (by decide) small
  · have big := Nat.pow_le_pow_right (by decide : 0 < (2 : Nat)) (show 37 ≤ depth by omega)
    simp only [treeBytes, treeElements] at bytes
    omega

theorem each_live_lane (len : Nat) (stage : Stage) {u x y z mx my mz bits j : Nat}
    (launch : RawGrid.admission (work len stage) u x y z mx my mz bits)
    (live : j < work len stage) :
    ∃ a < x, ∃ b < y, ∃ c < z, ∃ lane < u,
      NativeRawGrid.linear x y a b c u lane = j ∧
      ∀ a' < x, ∀ b' < y, ∀ c' < z, ∀ lane' < u,
        NativeRawGrid.linear x y a' b' c' u lane' = j →
        a' = a ∧ b' = b ∧ c' = c ∧ lane' = lane := by
  exact RawGrid.active_once .full (work len stage) x y z u j launch.1.2.1
    launch.1.2.2.1 launch.1.1 (RawGrid.checked_grid_has_enough launch) live

theorem lane_without_truncation (len : Nat) (stage : Stage)
    {x y z u bits a b c i : Nat} (ha : a < x) (hb : b < y) (hc : c < z) (hi : i < u)
    (fits : x*y*z*u ≤ 2^bits) :
    let observed := NativeRawGrid.linear x y a b c u i % 2^bits
    let logical := NativeRawGrid.linear x y a b c u i
    observed = logical ∧ (NativeRawGrid.guarded observed (work len stage) ↔ logical < work len stage) :=
  RawGrid.checked_lane_and_guard (stage := .full) (len := work len stage) ha hb hc hi fits

theorem unique_outcome_writer (len : Nat) {u x y z mx my mz bits : Nat}
    (valid : RawGrid.admission (work len .outcome) u x y z mx my mz bits) :
    ∃ a < x, ∃ b < y, ∃ c < z, ∃ i < u,
      NativeRawGrid.linear x y a b c u i = 0 ∧
      ∀ a' < x, ∀ b' < y, ∀ c' < z, ∀ i' < u,
        NativeRawGrid.linear x y a' b' c' u i' = 0 → a' = a ∧ b' = b ∧ c' = c ∧ i' = i :=
  each_live_lane len .outcome valid (show 0 < 1 by decide)

private theorem parent_work (depth count : Nat) (atLevel : count ∈ dependencyOrder depth) :
    0 < count ∧ count ≤ 2^depth := by
  induction depth with
  | zero => simp [dependencyOrder] at atLevel
  | succ d ih =>
    rw [dependencyOrder, List.mem_cons] at atLevel
    rw [Nat.pow_succ]
    rcases atLevel with rfl | h
    · exact ⟨Nat.two_pow_pos _, by omega⟩
    · obtain ⟨pos, hi⟩ := ih h
      exact ⟨pos, by omega⟩

theorem work_is_in_tree (b : Backend) (depth : Nat) (stage : Stage)
    (present : stage ∈ sourceStages b depth) :
    0 < work (2^depth) stage ∧ work (2^depth) stage ≤ 2^depth := by
  cases stage with
  | leaves => exact ⟨Nat.two_pow_pos _, Nat.le_refl _⟩
  | outcome => simpa only [work, sampleWork] using
      (show 0 < (1 : Nat) ∧ 1 ≤ 2^depth from ⟨by decide, Nat.two_pow_pos _⟩)
  | parent count =>
    have here : count ∈ dependencyOrder depth := by
      simpa [sourceStages, source_levels] using present
    exact parent_work depth count here

-- A pure same-handle shadow: update only the authorized interval, reading
-- both children from the *pre-launch* view, not from another handle or a
-- default "model says fresh" field. Physical ordering remains a premise.
def install {F : Type} (start count : Nat) (values old : Nat → F) (i : Nat) : F :=
  if start ≤ i ∧ i < start + count then values (i-start) else old i

def installLeaves {F : Type} (len : Nat) (values old : Nat → F) : Nat → F :=
  install len len values old

def installParents {F : Type} (add : F → F → F) (count : Nat) (old : Nat → F) : Nat → F :=
  install count count (fun lane =>
    let (left,right) := children (parent count lane)
    add (old left) (old right)) old

def build {F : Type} (add : F → F → F) (levels : List Nat) (old : Nat → F) : Nat → F :=
  levels.foldl (fun heap count => installParents add count heap) old

def treeView {F : Type} (b : Backend) (depth : Nat) (add : F → F → F)
    (leaves old : Nat → F) : Nat → F :=
  build add (levels (depth+1) (first b (2^depth))) (installLeaves (2^depth) leaves old)

private theorem high_preserved {F : Type} (add : F → F → F) (depth : Nat)
    (old : Nat → F) (i : Nat) (high : 2^depth ≤ i) :
    build add (dependencyOrder depth) old i = old i := by
  induction depth generalizing old with
  | zero => rfl
  | succ d ih =>
    rw [dependencyOrder, build, List.foldl_cons, ← build]
    have h : 2^d ≤ i := by rw [Nat.pow_succ] at high; omega
    rw [ih _ h]
    unfold installParents install
    rw [Nat.pow_succ] at high
    simp [show ¬ i < 2^d + 2^d by omega]

private theorem parent_from_fresh_children {F : Type} (add : F → F → F)
    (depth : Nat) (old : Nat → F) (i : Nat) (lo : 0 < i) (hi : i < 2^depth) :
    let completed := build add (dependencyOrder depth) old
    completed i = add (completed (2*i)) (completed (2*i+1)) := by
  induction depth generalizing old with
  | zero => simp at hi; omega
  | succ d ih =>
    simp only [dependencyOrder, build, List.foldl_cons]
    let previous := installParents add (2^d) old
    change build add (dependencyOrder d) previous i =
      add (build add (dependencyOrder d) previous (2*i))
          (build add (dependencyOrder d) previous (2*i+1))
    by_cases shallow : i < 2^d
    · exact ih previous shallow
    · have atHere : 2^d ≤ i := Nat.le_of_not_gt shallow
      rw [high_preserved add d previous i atHere,
        high_preserved add d previous _ (by omega),
        high_preserved add d previous _ (by omega)]
      have prevL : previous (2*i) = old (2*i) := by
        simp [previous, installParents, install, show ¬ 2*i < 2^d+2^d by omega]
      have prevR : previous (2*i+1) = old (2*i+1) := by
        simp [previous, installParents, install, show ¬ 2*i+1 < 2^d+2^d by omega]
      rw [prevL, prevR]
      have upper : i < 2^d + 2^d := by rw [Nat.pow_succ] at hi; omega
      simp [previous, installParents, install, parent, children, atHere, upper,
        show 2^d + (i-2^d) = i by omega, Nat.mul_comm]

theorem final_leaf {F : Type} (b : Backend) (depth : Nat) (add : F → F → F)
    (values old : Nat → F) (i : Nat) (inside : i < 2^depth) :
    treeView b depth add values old (leaf (2^depth) i) = values i := by
  unfold treeView
  rw [source_levels, high_preserved add depth _ _ (by unfold leaf; omega)]
  unfold installLeaves install leaf
  simp [show 2^depth ≤ 2^depth + i by omega,
    show 2^depth + i < 2^depth + 2^depth by omega]

theorem final_parent {F : Type} (b : Backend) (depth : Nat) (add : F → F → F)
    (values old : Nat → F) (i : Nat) (lo : 0 < i) (hi : i < 2^depth) :
    let read := treeView b depth add values old
    read i = add (read (2*i)) (read (2*i+1)) := by
  unfold treeView
  rw [source_levels]
  exact parent_from_fresh_children add depth _ i lo hi

theorem local_adds_from_fresh {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (b : Backend) (depth : Nat) (add : F → F → F) (values old : Nat → F) (addErr : F)
    (roundLocal : ∀ i, 0 < i → i < 2^depth →
      let read := treeView b depth add values old
      |add (read (i*2)) (read (i*2+1)) - (read (i*2) + read (i*2+1))| ≤ addErr)
    {h : Nat} (tree : Complete F h) (level node : Nat)
    (height : level+h = depth) (atNode : AtDepth level node) :
    TrajectoryCommittedBorn.LocalAdds (treeView b depth add values old) addErr tree node := by
  induction tree generalizing level node with
  | leaf _ => trivial
  | @fork h left right ihLeft ihRight =>
    obtain ⟨leftAt,rightAt⟩ := TrajectoryHeapSpec.children_next_depth atNode
    have nodePos : 0 < node := Nat.lt_of_lt_of_le (Nat.two_pow_pos _) atNode.1
    have nodeFits : node < 2^depth := by
      exact Nat.lt_of_lt_of_le atNode.2
        (Nat.pow_le_pow_right (by decide) (show level+1 ≤ depth by omega))
    refine ⟨?_, ihLeft (level+1) (node*2) (by omega) leftAt,
      ihRight (level+1) (node*2+1) (by omega) rightAt⟩
    rw [final_parent b depth add values old node nodePos nodeFits]
    simpa only [Nat.mul_comm] using roundLocal node nodePos nodeFits

def terminalKey {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (b : Backend) (depth : Nat) (add mul sub : F → F → F)
    (values old : Nat → F) (storedDraw : F) : Nat :=
  let read := treeView b depth add values old
  let node := (TrajectoryCommittedBorn.walk (TrajectoryStatePath.nextNode sub read)
      depth (NativeTrajectory.terminalStart mul storedDraw read)).1
  NativeTrajectory.terminalKey node (2^depth)

-- Reuse the independent Born theorem on the *constructed* same-tree view.
-- Leaf projection and per-cell addition residuals suffice; no assumed
-- correct heap/readback/key is provided to this composition.
theorem terminal_from_fresh_tree {E F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (b : Backend) (depth : Nat) (v : TrajectorySpec.State (2^depth) F)
    {original output : GpuTrajectoryProtocol.State F}
    {transition : Except E (GpuTrajectoryProtocol.State F)} {e : F}
    (committed : GpuTrajectoryProtocol.commit original transition = (output,.ok ()) ∧
      ∀ i : Fin (2^depth), TrajectoryNormalizationBound.close e (output i) (v i))
    (draw storedDraw : F) (lo : 0 ≤ draw) (hi : draw < 1) (positive : 0 < TrajectorySpec.mass v)
    (tree : Complete F depth) (leafOrder : TrajectoryHeapSpec.weights tree =
      List.ofFn (TrajectorySpec.born v))
    (leafValues old : Nat → F) (add mul sub : F → F → F)
    (leafErr addErr subErr mag drawErr mulErr maxRoot : F)
    (fits : ∀ i : Fin (2^depth), |(v i).1| ≤ mag ∧ |(v i).2| ≤ mag)
    (leafLocal : ∀ i : Fin (2^depth),
      |leafValues i.val - ((output i).1^2+(output i).2^2)| ≤ leafErr)
    (addLocal : ∀ i, 0 < i → i < 2^depth →
      let read := treeView b depth add leafValues old
      |add (read (i*2)) (read (i*2+1)) - (read (i*2) + read (i*2+1))| ≤ addErr)
    (castDraw : |storedDraw-draw| ≤ drawErr) :
    let read := treeView b depth add leafValues old
    |read 1| ≤ maxRoot → 0 < read 1 →
    |mul storedDraw (read 1)-storedDraw*read 1| ≤ mulErr →
    TrajectoryCommittedBorn.CheckedPath sub read
      (TrajectoryCommittedBorn.heapBudget (leafErr+2*(e*(2*mag+e))) addErr)
      subErr tree 1 (draw * TrajectoryHeapSpec.mass tree)
      (NativeTrajectory.terminalStart mul storedDraw read).2
      (mulErr+drawErr*maxRoot+
        TrajectoryCommittedBorn.heapBudget (leafErr+2*(e*(2*mag+e))) addErr depth) →
    let node := (TrajectoryCommittedBorn.walk (TrajectoryStatePath.nextNode sub read)
      depth (NativeTrajectory.terminalStart mul storedDraw read)).1
    ∃ i : Fin (2^depth), TrajectorySpec.terminal v draw i ∧

      node = 2^depth + i.val ∧ terminalKey b depth add mul sub leafValues old storedDraw = i.val := by
  dsimp only
  intro rootFits rootPositive roundMul checks
  let read := treeView b depth add leafValues old
  have leaves (i : Fin (2^depth)) :
      |read (NativeTrajectory.terminalLeafSlot (2^depth) i.val) -
        ((output i).1^2+(output i).2^2)| ≤ leafErr := by
    change |read (leaf (2^depth) i.val) - ((output i).1^2+(output i).2^2)| ≤ leafErr
    rw [show read (leaf (2^depth) i.val) = leafValues i.val from
      final_leaf b depth add leafValues old i.val i.isLt]
    exact leafLocal i
  have adds := local_adds_from_fresh b depth add leafValues old addErr addLocal tree 0 1
    (Nat.zero_add depth) TrajectoryHeapSpec.root_depth
  obtain ⟨_, _, i, membership, address, key, _⟩ :=
    TrajectoryCommittedBorn.source_key_from_commit depth rfl v committed
      draw storedDraw lo hi positive tree leafOrder read mul sub
      leafErr addErr subErr mag drawErr mulErr maxRoot fits leaves adds castDraw
      rootFits rootPositive roundMul checks
  exact ⟨i, membership, address, key⟩

def sourceSetup : Backend → List Phase
  | .metal => metalSetup
  | .cuda => cudaSetup

def sourceTail : Backend → List Phase
  | .metal => metalTail
  | .cuda => cudaTail

theorem source_transaction (b : Backend) :
    sourceSetup b = [.admit, .reserve, .allocation, .outcome, .initialize] ∧
    sourceTail b = [.draw, .launch, .fence, .read, .validate, .insert] := by
  cases b <;> exact ⟨rfl, rfl⟩

-- Once a request has obtained its tree and outcome handles, every reached
-- terminal stage uses that same owner. Earlier in-shot work includes reset,
-- ordered schedule and the final draw; it may fail before the terminal.
structure TerminalPort (E Owner : Type) where
  admit : Except E Unit
  reserve : Except E Unit
  allocate : Except E Owner
  initializeOwner : Owner → Except E Unit
  beforeTerminal : Owner → Nat → Except E Unit
  launch : Owner → Nat → Stage → Except E Unit
  fence : Owner → Nat → Except E Unit
  readCheckedU64 : Owner → Nat → Except E Nat
  invalidOutcome : E
  countOverflow : E

def runLaunches {E : Type} (run : Stage → Except E Unit) : List Stage → Except E Unit
  | [] => .ok ()
  | stage :: tail => (run stage).bind fun _ => runLaunches run tail

def terminalRead {E Owner : Type} (p : TerminalPort E Owner) (owner : Owner)
    (len shot : Nat) : Except E Nat :=
  (p.fence owner shot).bind fun _ =>
    (p.readCheckedU64 owner shot).bind fun raw =>
      if raw < len then .ok raw else .error p.invalidOutcome

def observedShot {E Owner : Type} (b : Backend) (d : Nat) (p : TerminalPort E Owner)
    (owner : Owner) (shot : Nat) : Except E Nat :=
  (p.beforeTerminal owner shot).bind fun _ =>
    (runLaunches (p.launch owner shot) (sourceStages b d)).bind fun _ =>
      terminalRead p owner (2^d) shot

def checkedRow {E : Type} (overflow : E) (key : Nat)
    (rows : TrajectoryTerminal.Rows) : Except E TrajectoryTerminal.Rows :=
  if rows.any (fun p => p.1 == key && decide (2^64 ≤ p.2 + 1)) then .error overflow
  else .ok (TrajectoryTerminal.addRow key rows)

def collectChecked {E : Type} (observe : Nat → Except E Nat) (overflow : E)
    (rows : TrajectoryTerminal.Rows) : List Nat → Except E TrajectoryTerminal.Rows
  | [] => .ok rows
  | shot :: tail => (observe shot).bind fun key =>
      (checkedRow overflow key rows).bind fun next => collectChecked observe overflow next tail

def prepare {E Owner : Type} (p : TerminalPort E Owner) : Except E Owner :=
  p.admit.bind fun _ => p.reserve.bind fun _ => p.allocate.bind fun owner =>
    (p.initializeOwner owner).bind fun _ => .ok owner

def publicCounts {E Owner : Type} (b : Backend) (d : Nat) (p : TerminalPort E Owner) :
    List Nat → Except E TrajectoryTerminal.Rows
  | [] => .ok []
  | s :: ss => (prepare p).bind fun owner =>
      collectChecked (observedShot b d p owner) p.countOverflow [] (s :: ss)

theorem source_execution {E Owner : Type} (b : Backend) (d : Nat) (p : TerminalPort E Owner)
    (s : Nat) (ss : List Nat) :
    sourceSetup b = [.admit, .reserve, .allocation, .outcome, .initialize] ∧
    sourceTail b = [.draw, .launch, .fence, .read, .validate, .insert] ∧
    publicCounts b d p (s :: ss) =
      (p.admit.bind fun _ => p.reserve.bind fun _ => p.allocate.bind fun owner =>
        (p.initializeOwner owner).bind fun _ =>
          collectChecked (observedShot b d p owner) p.countOverflow [] (s :: ss)) := by
  refine ⟨(source_transaction b).1, (source_transaction b).2, ?_⟩
  have lifted {A B : Type} (x : Except E A) (f : A → Except E Owner) (g : Owner → Except E B) :
      (x.bind f).bind g = x.bind (fun a => (f a).bind g) := by
    cases x <;> rfl
  simp only [publicCounts, prepare, lifted]
  rfl

theorem fence_rejection {E Owner : Type} (p : TerminalPort E Owner)
    (owner : Owner) (len shot : Nat) (err : E) (h : p.fence owner shot = .error err) :
    terminalRead p owner len shot = .error err := by
  simp [terminalRead, h, Except.bind]

theorem read_rejection {E Owner : Type} (p : TerminalPort E Owner)
    (owner : Owner) (len shot : Nat) (err : E)
    (f : p.fence owner shot = .ok ()) (r : p.readCheckedU64 owner shot = .error err) :
    terminalRead p owner len shot = .error err := by
  simp [terminalRead, f, r, Except.bind]

theorem sentinel_rejection {E Owner : Type} (p : TerminalPort E Owner)
    (owner : Owner) (len shot raw : Nat)
    (f : p.fence owner shot = .ok ()) (r : p.readCheckedU64 owner shot = .ok raw) (bad : len ≤ raw) :
    terminalRead p owner len shot = .error p.invalidOutcome := by
  simp [terminalRead, f, r, Except.bind, Nat.not_lt.mpr bad]

theorem first_launch_rejection {E : Type} (run : Stage → Except E Unit)
    (before after : List Stage) (stage : Stage) (err : E)
    (prior : ∀ t ∈ before, run t = .ok ()) (failed : run stage = .error err) :
    runLaunches run (before ++ stage :: after) = .error err := by
  induction before with
  | nil => simp [runLaunches, failed, Except.bind]
  | cons t before ih =>
    simp only [List.cons_append, runLaunches, prior t List.mem_cons_self, Except.bind]
    exact ih (fun v hv => prior v (List.mem_cons_of_mem _ hv))

theorem first_error_no_partial {E : Type} (observe : Nat → Except E Nat) (overflow err : E)
    (rows committed : TrajectoryTerminal.Rows) (prior pending : List Nat) (shot : Nat)
    (done : collectChecked observe overflow rows prior = .ok committed)
    (failed : (observe shot).bind (fun k => checkedRow overflow k committed) = .error err) :
    collectChecked observe overflow rows (prior ++ shot :: pending) = .error err := by
  induction prior generalizing rows with
  | nil =>
    have same : rows = committed := Except.ok.inj done
    subst committed
    cases h : observe shot with
    | error e => simpa [collectChecked, h, Except.bind] using failed
    | ok k =>
      cases c : checkedRow overflow k rows with
      | error e => simpa [collectChecked, h, c, Except.bind] using failed
      | ok next => simp [h, c, Except.bind] at failed
  | cons s prior ih =>
    cases h : observe s with
    | error e => simp [collectChecked, h, Except.bind] at done
    | ok k =>
      cases c : checkedRow overflow k rows with
      | error e => simp [collectChecked, h, c, Except.bind] at done
      | ok next =>
        simp only [collectChecked, h, c, Except.bind] at done
        simpa [collectChecked, h, c, Except.bind] using ih next done

theorem request_first_error {E Owner : Type} (b : Backend) (d : Nat) (p : TerminalPort E Owner)
    (owner : Owner) (prior pending : List Nat) (shot : Nat)
    (committed : TrajectoryTerminal.Rows) (err : E)
    (setup : prepare p = .ok owner)
    (done : collectChecked (observedShot b d p owner) p.countOverflow [] prior = .ok committed)
    (failed : (observedShot b d p owner shot).bind
      (fun k => checkedRow p.countOverflow k committed) = .error err) :
    publicCounts b d p (prior ++ shot :: pending) = .error err := by
  have h := first_error_no_partial _ _ _ _ _ prior pending shot done failed
  cases prior <;> simpa [publicCounts, setup, Except.bind] using h

-- A checked insertion can only add the observed key with multiplicity one.
-- This is pointwise row agreement, not just total count or sortedness.
theorem exact_rows_on_success {E : Type} (observe : Nat → Except E Nat) (overflow : E)
    (shots : List Nat) (rows output : TrajectoryTerminal.Rows)
    (done : collectChecked observe overflow rows shots = .ok output) :
    TrajectoryTerminal.collect observe rows shots = .ok output := by
  induction shots generalizing rows with
  | nil => exact done
  | cons s tail ih =>
    cases h : observe s with
    | error e => simp [collectChecked, h, Except.bind] at done
    | ok k =>
      by_cases cap : rows.any (fun p => p.1 == k && decide (2^64 ≤ p.2 + 1))
      · simp only [collectChecked, h, Except.bind, checkedRow, ite_eq_left cap, reduceCtorEq] at done
      · simpa [TrajectoryTerminal.collect, h] using
          ih (TrajectoryTerminal.addRow k rows)
            (by simpa only [collectChecked, h, Except.bind, checkedRow, ite_eq_right cap] using done)

theorem checked_insert_rejection {E : Type} (overflow : E) (key count : Nat)
    (rows : TrajectoryTerminal.Rows) (atKey : (key, count) ∈ rows)
    (full : 2^64 ≤ count+1) : checkedRow overflow key rows = .error overflow := by
  have hit : rows.any (fun p => p.1 == key && decide (2^64 ≤ p.2+1)) := by
    apply List.any_eq_true.mpr
    refine ⟨(key,count), atKey, ?_⟩
    change (key == key && decide (2^64 ≤ count+1)) = true
    rw [decide_eq_true full]
    simp
  rw [checkedRow, ite_eq_left hit]

theorem request_setup_error {E Owner : Type} (b : Backend) (d : Nat) (p : TerminalPort E Owner)
    (s : Nat) (ss : List Nat) (err : E) (failed : prepare p = .error err) :
    publicCounts b d p (s :: ss) = .error err := by
  simp [publicCounts, failed, Except.bind]

theorem request_success {E Owner : Type} (b : Backend) (d : Nat) (p : TerminalPort E Owner)
    (owner : Owner) (s : Nat) (ss : List Nat) (rows : TrajectoryTerminal.Rows)
    (setup : prepare p = .ok owner) (done : publicCounts b d p (s :: ss) = .ok rows) :
    TrajectoryTerminal.collect (observedShot b d p owner) [] (s :: ss) = .ok rows ∧
      TrajectoryTerminal.totalRows rows = (s :: ss).length ∧
      rows.Pairwise (fun x y => x.1 < y.1) := by
  have h : collectChecked (observedShot b d p owner) p.countOverflow [] (s :: ss) = .ok rows := by
    simpa [publicCounts, setup, Except.bind] using done
  have exactRows := exact_rows_on_success _ _ _ _ _ h
  refine ⟨exactRows, ?_, TrajectoryTerminal.complete_sorted _ _ _ _ (by simp) exactRows⟩
  simpa [TrajectoryTerminal.totalRows] using TrajectoryTerminal.complete_count _ _ _ _ exactRows

-- A checked read of the same written handle is the device/ABI boundary.
-- Its value is not postulated to be an ideal winner. A caller with the
-- independent comparison-margin certificate may instantiate this with the
-- modeled fresh terminal key; success ABI and all fine FP remain separate.
theorem observed_tree_key {E Owner F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (b : Backend) (d : Nat) (p : TerminalPort E Owner) (owner : Owner) (s : Nat)
    (add mul sub : F → F → F) (values old : Nat → F) (draw : F)
    (beforeOK : p.beforeTerminal owner s = .ok ())
    (launches : runLaunches (p.launch owner s) (sourceStages b d) = .ok ())
    (fence : p.fence owner s = .ok ())
    (represented : p.readCheckedU64 owner s = .ok (terminalKey b d add mul sub values old draw))
    (inRange : terminalKey b d add mul sub values old draw < 2^d) :
    observedShot b d p owner s = .ok (terminalKey b d add mul sub values old draw) := by
  simp [observedShot, terminalRead, beforeOK, launches, fence, represented, inRange, Except.bind]

-- Independent finite witness, with initialized host-shadow storage only:
-- |101> has a unit leaf at basis 5. Skipping the deepest parent leaves
-- root zero. No uninitialised GPU allocation is inspected.
example (b : Backend) :
    treeView b 3 (·+·) (fun k => if k = 5 then (1 : Nat) else 0) (fun _ => 0) 1 = 1 := by
  cases b <;> decide

-- Consume the degree-generic stage sequence in the ordinary gate. This
-- fails on the actual len/4 source negative without dropping into a hash.
example (b : Backend) (d : Nat) :
    sourceStages b d = [.leaves] ++ (dependencyOrder d).map .parent ++ [.outcome] := by
  simp [sourceStages, source_levels]

-- The reference fold takes raw reads, not the return value of observedShot.
private theorem collect_raw_keys {E : Type} (observe : Nat → Except E Nat)
    (read : Nat → Nat) (shots : List Nat) (rows : TrajectoryTerminal.Rows)
    (same : ∀ j ∈ shots, observe j = .ok (read j)) :
    TrajectoryTerminal.collect observe rows shots =
      .ok (shots.foldl (fun r j => TrajectoryTerminal.addRow (read j) r) rows) := by
  induction shots generalizing rows with
  | nil => rfl
  | cons j tail ih =>
    simp only [TrajectoryTerminal.collect, same j List.mem_cons_self, List.foldl_cons]
    exact ih _ (fun k hk => same k (List.mem_cons_of_mem _ hk))

theorem request_counts_exact_read_keys {E Owner : Type}
    (b : Backend) (d : Nat) (p : TerminalPort E Owner) (owner : Owner)
    (s : Nat) (ss : List Nat) (raw : Nat → Nat) (rows : TrajectoryTerminal.Rows)
    (setup : prepare p = .ok owner)
    (prior : ∀ j ∈ s :: ss, p.beforeTerminal owner j = .ok ())
    (launches : ∀ j ∈ s :: ss,
      runLaunches (p.launch owner j) (sourceStages b d) = .ok ())
    (fences : ∀ j ∈ s :: ss, p.fence owner j = .ok ())
    (reads : ∀ j ∈ s :: ss, p.readCheckedU64 owner j = .ok (raw j))
    (valid : ∀ j ∈ s :: ss, raw j < 2^d)
    (done : publicCounts b d p (s :: ss) = .ok rows) :
    rows = (s :: ss).foldl (fun r j => TrajectoryTerminal.addRow (raw j) r) [] := by
  have expected : ∀ j ∈ s :: ss, observedShot b d p owner j = .ok (raw j) := by
    intro j hj
    simp [observedShot, terminalRead, prior j hj, launches j hj, fences j hj,
      reads j hj, valid j hj, Except.bind]
  have actual := (request_success b d p owner s ss rows setup done).1
  have reference := collect_raw_keys (observedShot b d p owner) raw (s :: ss) [] expected
  exact Except.ok.inj (actual.symm.trans reference)

run_cmd do
  let allowed : Array Lean.Name := #[`propext, `Classical.choice, `Quot.sound]
  for endpoint in #[``admitted_tree_bounds, ``work_is_in_tree, ``each_live_lane, ``source_levels,
      ``lane_without_truncation, ``unique_outcome_writer,
      ``final_leaf, ``final_parent, ``terminal_from_fresh_tree, ``source_execution,
      ``fence_rejection, ``read_rejection, ``sentinel_rejection, ``first_launch_rejection,
      ``observed_tree_key, ``request_setup_error, ``request_first_error,
      ``checked_insert_rejection, ``request_success, ``request_counts_exact_read_keys] do
    let extra := (← Lean.collectAxioms endpoint).filter fun a => !allowed.contains a
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in trajectory tree endpoint {endpoint}: {extra.toList}"
  Lean.logInfo "Trajectory tree geometry and fresh publication endpoints checked"

end TrajectoryTreeGeometry
