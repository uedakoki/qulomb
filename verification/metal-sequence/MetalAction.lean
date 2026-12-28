import MetalInterval
import NativeFusionAssembly
import FusedWide
import MetalControl
import PauliRotation
import UnitaryProof

namespace MetalAction
open FusedMetal FusedMetal.Wide MetalInterval MetalPauliRotation

-- Exact arithmetic on represented inputs. Index i names one complex pair,
-- read from the two snapshots before either output is made visible.
structure Slot where
  kind : Nat
  a : BitVec 32
  b : BitVec 32
  c : BitVec 32
  d : BitVec 32
  p : BitVec 32
  q : BitVec 32
  phase : Nat → FusedMetal.C

def factor (s : Slot) (i : Nat) : FusedMetal.C :=
  let lo := BitVec.ofNat 32 i
  let hi := BitVec.ofNat 32 (i >>> 32)
  ((NativeDiagonal.lookup s.kind lo hi s.a s.b s.c s.d s.p s.q).map s.phase).getD one

def selected (s : Slot) (i : Nat) : FusedMetal.C :=
  let lo := BitVec.ofNat 32 i
  let hi := BitVec.ofNat 32 (i >>> 32)
  if (((hi ++ lo) &&& (s.q ++ s.p)) == (s.q ++ s.p)) then
    s.phase (if s.kind = 1 then (DiagonalProof.popxor (lo &&& s.a) (hi &&& s.b)).toNat
      else ((hi ++ lo &&& s.b ++ s.a) != (0 : BitVec 64)).toNat +
        2 * ((hi ++ lo &&& s.d ++ s.c) != (0 : BitVec 64)).toNat)
  else one

theorem slot_value (s : Slot) (i : Nat) : factor s i = selected s i := by
  simp only [factor, selected]
  rw [DiagonalProof.lookup_exact]
  split <;> rfl

-- Masks are already validated and offset by the host. The first selector
-- is the low bit of the local row. Controls do not change that order.
abbrev Mask := BitVec 64
inductive Diag where
  | single (q : Nat) (m : Matrix)
  | two (a b : Nat) (m : State)
  | global (z : FusedMetal.C)
  | cz (a b : Nat)
  | word (mask : Mask)
  | rotation (mask : Mask) (c s : Rat)
  | controlled (controls : Mask) (q : Nat) (m : Matrix)

def low (x : Mask) := x.extractLsb' 0 32
def high (x : Mask) := x.extractLsb' 32 32

theorem joined (x : Mask) : high x ++ low x = x := by
  unfold high low
  bv_decide

def descriptor (kind : Nat) (a b p : Mask) (f : Nat → FusedMetal.C) : Slot :=
  ⟨kind,low a,high a,low b,high b,low p,high p,f⟩

def twoPhases (z w : FusedMetal.C) : Nat → FusedMetal.C
  | 0 => z
  | 1 => w
  | _ => one

def lower : Diag → Slot
  | .single q m => descriptor 0 (1 <<< q) 0 0 (twoPhases (m false false) (m true true))
  | .two a b m => descriptor 0 (1 <<< a) (1 <<< b) 0 (fun k => m (5*k))
  | .global z => descriptor 0 0 0 0 (fun _ => z)
  | .cz a b => descriptor 0 (1 <<< a) (1 <<< b) 0 (fun k => if k = 3 then (-1,0) else one)
  | .word mask => descriptor 1 mask 0 0 (twoPhases one (-1,0))
  | .rotation mask c s => descriptor 1 mask 0 0 (twoPhases (c,-s) (c,s))
  | .controlled cs q m => descriptor 0 (1 <<< q) 0 cs (twoPhases (m false false) (m true true))

def phaseValue (d : Diag) (i : Nat) : FusedMetal.C :=
  let lo := BitVec.ofNat 32 i
  let hi := BitVec.ofNat 32 (i >>> 32)
  let idx := hi ++ lo
  let hit := fun q : Nat => (idx &&& (1 <<< q)) != 0
  let odd := fun mask => DiagonalProof.popxor (lo &&& low mask) (hi &&& high mask)
  match d with
  | .single q m => m (hit q) (hit q)
  | .two a b m => m (5*((hit a).toNat + 2*(hit b).toNat))
  | .global z => z
  | .cz a b => if hit a && hit b then (-1,0) else one
  | .word mask => if odd mask then (-1,0) else one
  | .rotation mask c s => if odd mask then (c,s) else (c,-s)
  | .controlled cs q m => if (idx &&& cs) == cs then m (hit q) (hit q) else one

theorem descriptor_value (d : Diag) (i : Nat) : selected (lower d) i = phaseValue d i := by
  let lo := BitVec.ofNat 32 i
  let hi := BitVec.ofNat 32 (i >>> 32)
  let odd := fun mask => DiagonalProof.popxor (lo &&& low mask) (hi &&& high mask)
  have test (x y : BitVec 64) : (x != y) = decide (x ≠ y) := by apply Bool.eq_iff_iff.mpr; simp
  cases d <;> simp [selected, lower, descriptor, joined, phaseValue, test]
  case single q m | controlled _ q m =>
    by_cases h : (hi ++ lo) &&& (BitVec.ofNat 64 (1 <<< q)) = 0 <;>
      simp [hi,lo] at h <;> simp [h, twoPhases]
  case cz a b =>
    by_cases h : (hi ++ lo) &&& (BitVec.ofNat 64 (1 <<< a)) = 0 <;>
      by_cases k : (hi ++ lo) &&& (BitVec.ofNat 64 (1 <<< b)) = 0 <;>
      simp [hi,lo] at h k <;> simp [h,k]
  case word mask | rotation mask _ _ =>
    cases h : odd mask <;> simp only [odd,hi,lo] at h <;> simp [h,twoPhases]

def diagonal (ss : List Slot) (x : State) : State := fun i =>
  NativeDiagonal.multiply (·+·) (·-·) (·*·)
    (ss.foldl (fun p s => NativeDiagonal.multiply (·+·) (·-·) (·*·) p (factor s i)) one) (x i)

theorem diagonal_serial (ss : List Slot) (x : State) :
    diagonal ss x = ss.foldl (fun v s i => mul (selected s i) (v i)) x := by
  have loop (i : Nat) (p : FusedMetal.C) (v : State) :
      mul (ss.foldl (fun z s => mul z (factor s i)) p) (v i) =
        (ss.foldl (fun w s j => mul (selected s j) (w j)) (fun j => mul p (v j))) i := by
    induction ss generalizing p v with
    | nil => rfl
    | cons s ss ih =>
      have point (u w : State) (eq : u i = w i) :
          (ss.foldl (fun y a j => mul (selected a j) (y j)) u) i =
          (ss.foldl (fun y a j => mul (selected a j) (y j)) w) i := by
        clear ih
        induction ss generalizing u w with
        | nil => exact eq
        | cons a tl h => exact h _ _ (congrArg (mul (selected a i)) eq)
      rw [List.foldl_cons, ih, List.foldl_cons]
      apply point
      rw [slot_value]
      apply Prod.ext <;> simp [mul] <;> grind
  have unit : (fun j => mul one (x j)) = x := by funext i; apply Prod.ext <;> simp [mul, one] <;> grind
  funext i
  have h := loop i one x
  rw [unit] at h
  exact h

def power (k : BitVec 2) : FusedMetal.C :=
  if k = 0 then one else if k = 1 then (0,1) else if k = 2 then (-1,0) else (0,-1)

abbrev Sites := List (Nat × Axis)

def bits (sites : Sites) (i : Nat) := sites.map fun (q, a) => (a, i.testBit q)

def flip (sites : Sites) := sites.foldl (fun mask (q,a) =>
  if (sourceMaskFlags a).1 then mask ||| 2^q else mask) (0 : Nat)

def rotation (sites : Sites) (c s : Rat) (x : State) (i : Nat) : FusedMetal.C :=
  let peer := i ^^^ flip sites
  let z := power (sourcePower (sourceCounts (bits sites peer)))
  if flip sites = 0 then product (c+s*z.2, -s*z.1) (x i)
  else sourceWrite c s (x i) (x peer) z

theorem rotation_value (sites : Sites) (c s : Rat) (x : State) (i : Nat) :
    rotation sites c s x i =
      ideal c s (x i) (x (i ^^^ flip sites)) (power (phasePower (bits sites (i ^^^ flip sites)))) := by
  simp only [rotation, mask_phase]
  split
  · rename_i h
    simp only [h, Nat.xor_zero]
    exact zero_mask_write _ _ _ _ _ _
  · exact congrArg Prod.fst (both_complex_writes c s (x i) (x (i ^^^ flip sites)) (0,0) _)

def dense (qs : List Nat) (m x : State) (i : Nat) : FusedMetal.C :=
  (List.range (2^qs.length)).foldl (fun acc col =>
    let (entry, src) := NativeUnitary.locations i (2^qs.length) col (qs.map (1 <<< ·))
    NativeUnitary.update (·+·) (·-·) (·*·) acc (m entry) (x src)) zero

theorem dense_value (qs : List Nat) (m x : State) (i : Nat) :
    dense qs m x i = (List.range (2^qs.length)).foldl (fun acc col =>
      add acc (mul (m (NativeDensityCell.extractBits i qs * 2^qs.length + col))
        (x (NativeDensityCell.replaceBits i col qs)))) zero := by
  simp only [dense, NativeUnitary.locations, UnitaryProof.packed, UnitaryProof.column_replacement]
  rfl

open ControlledMatrix in
theorem controlled_rows (m : ControlledMatrix.Matrix) (a b : Number) :
    stored m a b = (rowValue m 0 a b, rowValue m 1 a b) := by
  simp [stored, rowValue, ControlledMatrix.add, times]
  grind

-- Construct the upload, including both halves of each coefficient.
def entries (m : Matrix) : List Rat :=
  [(m false false).1, (m false false).2, (m false true).1, (m false true).2,
   (m true false).1, (m true false).2, (m true true).1, (m true true).2]

def scalars (gs : List Stage) (k : Nat) := ((gs.flatMap fun g => entries g.2)[k]?).getD 0

theorem uploaded (gs : List Stage) : Uploaded (scalars gs) 0 gs := by
  suffices aux : ∀ (rest : List Stage) (base : Nat) (data : Nat → Rat),
      (∀ k, data (8*base+k) = scalars rest k) → Uploaded data base rest from
    aux gs 0 _ (by simp)
  intro rest
  induction rest with
  | nil => intros; exact True.intro
  | cons g tail ih =>
    intro base data h
    constructor
    · intro r c
      unfold pairScalars abiSlot
      dsimp only
      rw [h, Nat.add_assoc, h]
      cases r <;> cases c <;> rfl
    · apply ih
      intro k
      rw [show 8*(base+1)+k = 8*base+(k+8) by omega, h]
      simp [scalars, entries]

def bound (gs : List Stage) := bindAtlas (abiAtlas gs.length) (scalars gs) 0 gs

theorem bound_eq (gs : List Stage) : bound gs = gs :=
  bind_abi_atlas _ _ (by simp) (uploaded gs)

def compose (later earlier : Matrix) : Matrix := fun r c =>
  add (mul (later r false) (earlier false c)) (mul (later r true) (earlier true c))

private theorem overwrite (i q : Nat) (a b : Bool) : set (set i q a) q b = set i q b := by
  apply Nat.eq_of_testBit_eq
  intro j
  by_cases e : q = j
  · subst j; simp [set_selection]
  · simp [set_other e]

theorem compose_action (q : Nat) (later earlier : Matrix) (x : State) :
    applyAt (compose later earlier) q x = applyAt later q (applyAt earlier q x) := by
  funext i
  simp only [applyAt, compose, set_selection, overwrite]
  apply Prod.ext <;> simp [add, mul] <;> grind

-- The matrix argument order differs from the chronological fold.
def assemble : List Stage → Stage
  | [] => (0, fun _ _ => zero)
  | (q,m) :: tail => (q, tail.foldl (fun prev g => compose g.2 prev) m)

theorem assembled (gs : List Stage) (q : Nat) (same : ∀ g ∈ gs, g.1 = q)
    (nonempty : gs ≠ []) (x : State) :
    (assemble gs).1 = q ∧ applyAt (assemble gs).2 q x = forward gs x := by
  cases gs with
  | nil => contradiction
  | cons g gs =>
    obtain ⟨p,m⟩ := g
    have eq : p = q := same (p,m) (by simp)
    subst p
    refine ⟨rfl, ?_⟩
    have tail : ∀ g ∈ gs, g.1 = q := fun g h => same g (by simp [h])
    clear nonempty same
    change applyAt (gs.foldl (fun prev g => compose g.2 prev) m) q x =
      forward gs (applyAt m q x)
    induction gs generalizing m with
    | nil => rfl
    | cons h gs ih =>
      rw [List.foldl_cons, ih _ (fun g hg => tail g (by simp [hg])), compose_action]
      simp only [forward, List.foldl_cons, tail h (by simp)]

-- Gates after Qulomb's host classification. A diagonal slot denotes a
-- planned run only. Direct gates use their individual matrix/leaf view.
def axisMatrix : Axis → Matrix
  | .x => fun r c => if r == c then zero else one
  | .y => fun r c => if r == c then zero else if r then (0,1) else (0,-1)
  | .z => fun r c => if r != c then zero else if r then (-1,0) else one

theorem axis_value (a : Axis) (q i : Nat) (x : State) :
    let peer := x (i ^^^ 2^q)
    applyAt (axisMatrix a) q x i =
      match a with
      | .x => peer
      | .y => if i.testBit q then (-peer.2,peer.1) else (peer.2,-peer.1)
      | .z => if i.testBit q then (-(x i).1,-(x i).2) else x i := by
  cases a <;> cases h : i.testBit q <;>
    simp [applyAt, axisMatrix, FusedMetal.set, h, Nat.one_shiftLeft, add, mul, zero, one, Prod.ext_iff] <;> grind

inductive Atom where
  | pair (g : Stage)
  | phase (d : Diag)
  | control (cs : List Nat) (q : Nat) (apart : q ∉ cs) (m : ControlledMatrix.Matrix)
  | toggle (cs : List Nat) (q : Nat) (apart : q ∉ cs) (arity : cs.length = 1 ∨ cs.length = 2)
  | cz (a b : Nat)
  | swap (a b : Nat) (distinct : a ≠ b)
  | rotation (sites : Sites) (cosine sine : Rat)
  | two (a b : Nat) (apart : a ≠ b) (m : State)
  | unitary (qs : List Nat) (m : State)

inductive Gate where
  | pair (g : Stage)
  | phase (d : Diag)
  | barrier (a : Atom)
  | word (factors : Sites)

def view : Gate → View Atom
  | .pair g => .single (.pair g)
  | .phase d => .single (.phase d)
  | .barrier (.unitary qs m) => .unitary (.unitary qs m)
  | .barrier a => .single a
  | .word gs => .pauli (gs.map fun (q,a) => Atom.pair (q,axisMatrix a))

def policy : Gate → PlanModel.Family
  | .pair _ => .notDiagonal true
  | .phase _ => .eligible true
  | _ => .notDiagonal false

def entry : Gate → Stage
  | .pair g => g
  | _ => (0, fun _ _ => zero)

def slot : Gate → Slot
  | .phase d => lower d
  | _ => ⟨0,0,0,0,0,0,0,fun _ => one⟩

def target (g : Gate) := (entry g).1
def pack (gs : List Gate) := assemble (gs.map entry)

-- Total rounding represents a finite trace. The source projection fixes
-- the operand order, both intermediate roundings and both accumulations.
def cell (m : Matrix) (k : Nat) := m (k / 2 == 1) (k % 2 == 1)

def storedProduct (rnd : Rat → Rat) (l r : Matrix) : Matrix := fun a b =>
  let get := NativeFusionAssembly.entry (some ∘ rnd) (fun k => (cell l k).1)
    (fun k => (cell l k).2) (fun k => (cell r k).1) (fun k => (cell r k).2) a.toNat b.toNat
  ((get false).getD 0, (get true).getD 0)

theorem exact_product (l r : Matrix) : storedProduct id l r = compose l r := by
  funext a b
  cases a <;> cases b <;> apply Prod.ext <;>
    simp [storedProduct, NativeFusionAssembly.entry, NativeFusionAssembly.entryStep,
      NativeFusionAssembly.lhsIndex, NativeFusionAssembly.rhsIndex, cell, compose, add, mul] <;> grind

def packed (rnd : Rat → Rat) (gs : List Gate) : Stage :=
  match gs.map entry with
  | [] => (0, fun _ _ => zero)
  | (q,m) :: tail => (q, tail.foldl (fun prev g => storedProduct rnd g.2 prev) m)

theorem packed_id : packed id = pack := by
  funext gs
  unfold packed pack
  cases gs.map entry <;> simp [assemble, exact_product]

theorem packed_target (rnd : Rat → Rat) (gs : List Gate) : (packed rnd gs).1 = (pack gs).1 := by
  unfold packed pack
  cases gs.map entry <;> rfl

def rows (qs : List Nat) (m x : State) (i : Nat) : FusedMetal.C :=
  (List.range (2^qs.length)).foldl (fun acc col =>
    add acc (mul (m (NativeDensityCell.extractBits i qs * 2^qs.length + col))
      (x (NativeDensityCell.replaceBits i col qs)))) zero

open GpuDensityLayout NativeDensityCell in
theorem coordinates (qs : List Nat) (n i col : Nat)
    (valid : ∀ q ∈ qs, q < n) (distinct : qs.Nodup) (inside : i < 2^n) :
    let src := replaceBits i col qs
    src < 2^n ∧ extractBits i qs < 2^qs.length ∧
    (∀ j : Fin qs.length, (extractBits i qs).testBit j = i.testBit qs[j.val] ∧
      src.testBit qs[j.val] = col.testBit j) ∧
    ∀ k ∉ qs, src.testBit k = i.testBit k :=
  ⟨source_replace_in_register _ _ _ _ valid inside, source_pack_in_range _ _,
    fun j => ⟨source_pack_selected _ _ j, source_replace_selected _ _ _ distinct j⟩,
    fun k hk => source_replace_other _ _ k _ hk⟩

def quartetIndex (i k a b : Nat) :=
  let base := NativeDensityCell.replaceBits i 0 [a,b]
  base ||| (if k.testBit 0 then 2^a else 0) ||| (if k.testBit 1 then 2^b else 0)

open GpuDensityLayout in
theorem quartet_index (i k a b : Nat) (ne : a ≠ b) :
    quartetIndex i k a b = NativeDensityCell.replaceBits i k [a,b] := by
  have distinct : [a,b].Nodup := by simp [ne]
  have lo (c : Nat) := source_replace_selected i c [a,b] distinct ⟨0,by simp⟩
  have hi (c : Nat) := source_replace_selected i c [a,b] distinct ⟨1,by simp⟩
  simp only [List.getElem_cons_zero, List.getElem_cons_succ] at lo hi
  apply Nat.eq_of_testBit_eq
  intro t
  unfold quartetIndex
  by_cases l : t = a
  · subst t
    cases h0 : k.testBit 0 <;> cases h1 : k.testBit 1 <;>
      simp_all [Nat.testBit_or, Ne.symm ne]
  by_cases r : t = b
  · subst t
    cases h0 : k.testBit 0 <;> cases h1 : k.testBit 1 <;>
      simp_all [Nat.testBit_or]
  have other (c : Nat) := source_replace_other i c t [a,b] (by simp [l,r])
  cases k.testBit 0 <;> cases k.testBit 1 <;>
    simp [Nat.testBit_or, other, Ne.symm l, Ne.symm r]

def four (a b : Nat) (m x : State) (i : Nat) :=
  ControlledMatrix.quartet m (fun k => x (quartetIndex i k a b))
    (NativeDensityCell.extractBits i [a,b])

theorem four_value (a b : Nat) (ne : a ≠ b) (m x : State) : four a b m x = rows [a,b] m x := by
  funext i
  have h : NativeDensityCell.extractBits i [a,b] < 4 := GpuDensityLayout.source_pack_in_range _ _
  unfold four rows
  simp only [quartet_index _ _ _ _ ne]
  have r : List.range (2^[a,b].length) = [0,1,2,3] := rfl
  rw [r]
  generalize NativeDensityCell.extractBits i [a,b] = k at h ⊢
  have alts : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
  rcases alts with rfl|rfl|rfl|rfl <;> apply Prod.ext <;>
    simp [ControlledMatrix.quartet, add, mul, zero] <;> grind

open GpuPairReceipt in
theorem pair_coordinate (n q i : Nat) (valid : q < n) (inside : i < 2^n) :
    ∃ j < 2^n / 2, offset q j 0 = set i q false ∧ offset q j 1 = set i q true := by
  obtain ⟨j,hj,m,rfl⟩ := coverage n q i valid inside
  obtain ⟨_,_,flipEq⟩ := guarded_pair n q j valid hj
  have low : (offset q j 0).testBit q = false := by
    have h := congrArg (fun c : PairIndex.Coord q => c.2.1.val)
      (PairIndex.decode_encode q (GpuPairReceipt.slot q j 0))
    rw [offset_is_encode, Nat.testBit_eq_decide_div_mod_eq]
    simp only [PairIndex.decode, GpuPairReceipt.slot] at h
    simp only [GpuPairReceipt.slot, h]
    rfl
  refine ⟨j, ?_, ?_⟩
  · cases n with
    | zero => omega
    | succ n => simpa [Nat.pow_succ] using hj
  have bit : m = 0 ∨ m = 1 := by omega
  rcases bit with rfl|rfl <;>
    simp [FusedMetal.set, ← flipEq, Nat.testBit_xor, low, Nat.one_shiftLeft, Nat.xor_assoc]

open BasisPermutation in
def act (x : State) : Atom → State
  | .pair (q,m) => applyAt m q x
  | .phase s => fun i => mul (phaseValue s i) (x i)
  | .control cs q _ m => ControlledMatrix.blockResult m cs q x
  | .toggle cs q _ _ => fun i => x (controlled cs q i)
  | .cz a b => fun i => if i.testBit a && i.testBit b then (-(x i).1, -(x i).2) else x i
  | .swap a b _ => fun i => x (swap a b i)
  | .rotation sites c s => fun i =>
    let peer := i ^^^ flip sites
    ideal c s (x i) (x peer) (power (phasePower (bits sites peer)))
  | .two a b _ m => rows [a,b] m x
  | .unitary qs m => rows qs m x

def scalar (g : Stage) (x : State) (i : Nat) : FusedMetal.C :=
  let m : ControlledMatrix.Matrix := fun r c => g.2 (r == 1) (c == 1)
  let z := ControlledMatrix.stored m (x (set i g.1 false)) (x (set i g.1 true))
  if i.testBit g.1 then z.2 else z.1

theorem scalar_value (g : Stage) (x : State) : scalar g x = applyAt g.2 g.1 x := by
  funext i
  simp only [scalar, controlled_rows, applyAt]
  cases i.testBit g.1 <;> rfl

open BasisPermutation in
def kernel (x : State) : Atom → State
  | .pair g => scalar g x
  | .phase s => diagonal [lower s] x
  | .control cs q _ m => ControlledMatrix.fromOwner (fun r a b =>
      let pair := ControlledMatrix.stored m a b
      if r = 0 then pair.1 else pair.2) cs q x
  | .toggle cs q _ _ => scheduledValue (controlled cs q) (owner cs q) x
  | .cz a b => fun i => if i.testBit a then
      (if i.testBit b then (-(x i).1, -(x i).2) else x i) else x i
  | .swap a b _ => scheduledValue (swap a b) (swapOwner a b) x
  | .rotation sites c s => rotation sites c s x
  | .two a b _ m => four a b m x
  | .unitary qs m => dense qs m x

open BasisPermutation in
theorem leaf (x : State) (a : Atom) : kernel x a = act x a := by
  cases a with
  | pair g => exact scalar_value g x
  | phase d => simp only [kernel, diagonal_serial, List.foldl_cons, List.foldl_nil, descriptor_value, act]
  | control cs q apart m =>
    funext i
    simp only [kernel, controlled_rows, act]
    simpa [ControlledMatrix.fromOwner] using ControlledMatrix.actual_writes apart m x i
  | toggle cs q apart _ => exact schedule_observable _ _ _ fun _ => controlled_cover apart
  | cz a b => funext i; cases h : i.testBit a <;> simp [kernel, act, h]
  | swap a b ne => exact schedule_observable _ _ _ fun _ => swap_cover ne
  | rotation sites c s => exact funext (rotation_value sites c s x)
  | two a b ne m => exact four_value a b ne m x
  | unitary qs m => exact funext (dense_value qs m x)

abbrev Req := Request Atom Slot Stage
def action (x : State) : Req → State
  | .single a | .unitary a => kernel x a
  | .diagonal ss => diagonal ss x
  | .matrix g => scalar g x
  | .fused gs => modeledLoop (bound gs) x

open PlanModel MetalFusedOrder

private theorem classified (gs : List Gate) (b : Block Gate)
    (member : b ∈ plan policy gs) :
    ∀ g ∈ b.payload, contract (policy g) = b.kind := by
  have taken (k : Kind) (xs : List Gate) : ∀ g ∈ xs.takeWhile (membership policy k),
      contract (policy g) = k := by
    induction xs with
    | nil => simp
    | cons a xs ih =>
      rw [List.takeWhile_cons]
      split
      · rename_i h
        intro g mem
        rcases List.mem_cons.mp mem with rfl | tail
        · simpa [membership] using h
        · exact ih g tail
      · simp
  induction gs using plan.induct policy with
  | case1 => simp [plan] at member
  | case2 a gs ih =>
    rw [plan] at member
    rcases List.mem_cons.mp member with rfl | tail
    · intro g h
      cases k : contract (policy a) <;> simp only [next, k] at h ⊢
      all_goals
        rcases List.mem_cons.mp h with rfl | mem
        · exact k
        · first | exact taken _ _ g mem | contradiction
    · exact ih tail

private theorem local_pair {g : Gate} (h : contract (policy g) = .fused) (x : State) :
    gate act view x g = applyAt (entry g).2 (target g) x := by
  cases g <;> first | rfl | contradiction

theorem independent (gs : List Gate) (b : Block Gate) (hb : b ∈ Refinement.collect policy gs) :
    Independent act view target b := by
  rw [Refinement.collected] at hb
  intro fused a ha c hc ne x
  simp only [local_pair ((classified gs b hb a ha).trans fused),
    local_pair ((classified gs b hb c hc).trans fused)]
  exact commute_at _ _ ne _ _ _

private theorem group_value (gs : List Gate) (t : Nat) (ht : t ∈ gs.map target)
    (pairs : ∀ g ∈ gs, contract (policy g) = .fused) :
    let ds := gs.filter fun g => target g == t
    (pack ds).1 = t ∧ ∀ x, applyAt (pack ds).2 t x = ds.foldl (gate act view) x := by
  intro ds
  have members (g : Gate) (hg : g ∈ ds) : g ∈ gs ∧ target g = t := by simpa [ds] using hg
  have same : ∀ m ∈ ds.map entry, m.1 = t := by
    intro m hm
    obtain ⟨g,h,rfl⟩ := List.mem_map.mp hm
    exact (members g h).2
  have someGate : ds.map entry ≠ [] := by
    obtain ⟨g,h,rfl⟩ := List.mem_map.mp ht
    exact List.ne_nil_of_mem (List.mem_map_of_mem (f := entry)
      (show g ∈ ds by simp [ds, h]))
  refine ⟨(assembled _ t same someGate (fun _ => zero)).1, fun x => ?_⟩
  rw [pack, (assembled _ t same someGate x).2]
  suffices serial : ∀ ys : List Gate, (∀ g ∈ ys, g ∈ gs) → ∀ v,
      forward (ys.map entry) v = ys.foldl (gate act view) v from
    serial ds (fun g h => (members g h).1) x
  intro ys
  induction ys with
  | nil => intros; rfl
  | cons g ys ih =>
    intro sub v
    rw [List.foldl_cons, local_pair (pairs g (sub g (by simp)))]
    exact ih (fun g h => sub g (by simp [h])) _

theorem chunk_forward (ms : List Stage) (distinct : (ms.map Prod.fst).Nodup)
    (x : State) : action x (requestChunk ms) = forward ms x := by
  rcases ms with _ | ⟨a, _ | ⟨b, tail⟩⟩
  · exact funext (modeled_loop_matches_sequence [] distinct x)
  · exact scalar_value _ _
  · simp only [requestChunk, action, bound_eq]
    exact funext (modeled_loop_matches_sequence _ distinct x)

private theorem chunk_value (gs : List Gate)
    (pairs : ∀ g ∈ gs, contract (policy g) = .fused)
    (ds : List (List Gate))
    (member : ds ∈ borrowedChunks (groupsOf target gs ((gs.map target).foldl remember [])))
    (x : State) :
    ((ds.map pack).map Prod.fst).Nodup ∧
    action x (requestChunk (ds.map pack)) = ds.flatten.foldl (gate act view) x := by
  let ts := (gs.map target).foldl remember []
  obtain ⟨unique, cover⟩ := inventory [] (gs.map target) (by simp)
  have sub : ds.Sublist (groupsOf target gs ts) := by
    have h := List.sublist_flatten_of_mem member
    rwa [borrowedChunks, groups_flatten] at h
  have group (q : Nat) (hq : q ∈ ts) :=
    group_value gs q (by simpa using (cover q).mp hq) pairs
  have sorted : ((groupsOf target gs ts).map pack).map Prod.fst = ts := by
    simp only [groupsOf, List.map_map]
    exact (List.map_congr_left (fun q h => (group q h).1)).trans (List.map_id _)
  have distinct : ((ds.map pack).map Prod.fst).Nodup :=
    List.Nodup.sublist ((sub.map pack).map Prod.fst) (by rwa [sorted])
  refine ⟨distinct, ?_⟩
  rw [chunk_forward _ distinct]
  clear distinct member
  induction ds generalizing x with
  | nil => rfl
  | cons d ds ih =>
    obtain ⟨q,hq,eq⟩ := List.mem_map.mp (sub.subset List.mem_cons_self)
    have hd := group q hq
    dsimp only at hd
    rw [eq] at hd
    rw [List.flatten_cons, List.foldl_append, ← ih _ (List.sublist_of_cons_sublist sub)]
    change forward (ds.map pack) (applyAt (pack d).2 (pack d).1 x) = _
    rw [hd.1, hd.2]

def blocks (gs : List Gate) (fused : Bool) : List (Block Gate) :=
  if fused then Refinement.collect policy gs else gs.map fun g => ⟨.otherBarrier, [g]⟩

def validTargets : Job Gate Atom → Prop
  | .chunk ds => ((ds.map pack).map Prod.fst).Nodup
  | _ => True

theorem job_checked (gs : List Gate) (fused : Bool) (j : Job Gate Atom)
    (member : j ∈ jobs view target (blocks gs fused)) (x : State) :
    validTargets j ∧ action x (encode slot pack j) = meaning act view x j := by
  unfold jobs at member
  rw [MetalOrigin.selected_origin] at member
  obtain ⟨cmd, hc, hj⟩ := List.mem_flatMap.mp member
  obtain ⟨b,hb,rfl⟩ := List.mem_map.mp hc
  have typed (special : b.kind = .fused ∨ b.kind = .diagonal) :
      ∀ g ∈ b.payload, contract (policy g) = b.kind := by
    cases fused with
    | true => exact classified gs b (by simpa [blocks, Refinement.collected] using hb)
    | false =>
      simp only [blocks, Bool.false_eq_true, ↓reduceIte] at hb
      obtain ⟨g,_,rfl⟩ := List.mem_map.mp hb
      simp at special
  unfold MetalOrigin.command at hj
  split at hj
  · rename_i diag
    simp only [dispatch, List.map_id, List.mem_singleton] at hj
    subst j
    refine ⟨trivial, ?_⟩
    simp only [encode, action, diagonal_serial, meaning, List.foldl_map]
    have phases := typed (.inr diag)
    generalize b.payload = ds at phases ⊢
    induction ds generalizing x with
    | nil => rfl
    | cons g ds ih =>
      have hg := (phases g (by simp)).trans diag
      rw [List.foldl_cons, List.foldl_cons, ih _ (fun a ha => phases a (by simp [ha]))]
      cases g <;> first | contradiction | simp only [slot, descriptor_value, gate, view, act]
  · rw [dispatch] at hj
    split at hj
    · rename_i run
      obtain ⟨ds,mem,rfl⟩ := List.mem_map.mp hj
      exact chunk_value _ (fun g h => (typed (.inl run) g h).trans run) ds mem x
    · obtain ⟨g,_,hg⟩ := List.mem_flatMap.mp hj
      generalize view g = v at hg
      cases v with
      | single a | unitary a =>
        simp only [direct, List.mem_singleton] at hg
        subst j
        exact ⟨trivial, leaf x a⟩
      | pauli as =>
        obtain ⟨a,_,rfl⟩ := List.mem_map.mp hg
        exact ⟨trivial, leaf x a⟩

theorem job_value (gs : List Gate) (fused : Bool) (j : Job Gate Atom)
    (member : j ∈ jobs view target (blocks gs fused)) (x : State) :
    action x (encode slot pack j) = meaning act view x j :=
  (job_checked gs fused j member x).2

theorem stored_targets (gs : List Gate) (fused : Bool) (ds : List (List Gate))
    (member : Job.chunk ds ∈ jobs view target (blocks gs fused)) (rnd : Rat → Rat) (x : State) :
    ((ds.map (packed rnd)).map Prod.fst).Nodup ∧
    action x (encode slot (packed rnd) (.chunk ds)) = forward (ds.map (packed rnd)) x := by
  have h := (job_checked _ _ _ member x).1
  change ((ds.map pack).map Prod.fst).Nodup at h
  have distinct : ((ds.map (packed rnd)).map Prod.fst).Nodup := by
    simpa only [List.map_map, Function.comp_def, packed_target] using h
  exact ⟨distinct, chunk_forward _ distinct x⟩

#print axioms coordinates
#print axioms descriptor_value
#print axioms axis_value
#print axioms pair_coordinate
#print axioms packed_id
#print axioms job_value
end MetalAction
