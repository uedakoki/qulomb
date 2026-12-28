import CpuKrausComposition
import SelectedStore

namespace CpuKrausStoreJoin

open Accumulation CpuKrausOrderedCommit
open SelectedScale (Positive64 Nearest64)
open SelectedStore (mulError castError)
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
local notation "P₂" => SelectedScale.p2
local notation "u" => P₂ (-53)
local notation "η" => P₂ (-1075)

/-- The source-ordered local certificate has three rounding stages per row and
    one final addition. `cap` is a supplied absolute error allowance for those
    reached operations in the decoded units, independent of the returned p.
    This does not give a binary64 relative error bound on arbitrary field points. -/
theorem half_mass_of_local_caps (rows : List Contribution) (last : Int) {unit cap : F}
    (unitPos : 0 < unit)
    (localCaps : ∀ c ∈ rows, unit*(c.radius : F) ≤ 3*cap)
    (finalCap : unit*(last : F) ≤ cap)
    (room : (6*(rows.length : F)+2)*cap ≤ unit*(exactTotal rows : F)) :
    2*(errorTotal rows+last) ≤ exactTotal rows := by
  have sumCap : unit*(errorTotal rows : F) ≤ (rows.length : F)*(3*cap) := by
    clear finalCap room
    induction rows with
    | nil => simp [errorTotal]
    | cons c cs ih =>
      have h := localCaps c (by simp)
      have hs := ih (fun v hv => localCaps v (List.mem_cons_of_mem c hv))
      simp only [errorTotal,List.map_cons,List.sum_cons,Int.cast_add,List.length_cons,
        Nat.cast_add,Nat.cast_one] at hs ⊢
      linarith only [h,hs]
  have near : unit*((2*(errorTotal rows+last) : Int) : F) ≤ unit*(exactTotal rows : F) := by
    push_cast
    linarith only [sumCap,finalCap,room]
  exact_mod_cast (le_of_mul_le_mul_left near unitPos)

private theorem nonneg_total (rows : List Contribution)
    (h : ∀ r ∈ rows, 0 ≤ r.exact) : 0 ≤ exactTotal rows := by
  induction rows with
  | nil => simp [exactTotal]
  | cons c cs ih =>
    have cGood := h c (List.mem_cons_self)
    have csGood := ih (fun r hr => h r (List.mem_cons_of_mem _ hr))
    exact add_nonneg cGood csGood

-- Reuse the actual compensated trace without charging error relative to Born.
-- This changes a proof-only reference, not one value fed into the reducer.
def represented (c : Contribution) : Contribution :=
  { c with exact := c.stored, weightRadius := 0 }

theorem represented_trace (round : Int → Int) (rows : List Contribution) (before : Sum)
    (old : traceBound round rows before) :
    traceBound round (rows.map represented) before ∧
      (rows.map represented).foldl (sourceStep round) before = rows.foldl (sourceStep round) before := by
  induction rows generalizing before with
  | nil => exact ⟨trivial,rfl⟩
  | cons c cs ih =>
    obtain ⟨hc,hs⟩ := old
    obtain ⟨rest,fold⟩ := ih (step round before c) hs
    have same : step round before (represented c) = step round before c := rfl
    have sameSource : sourceStep round before (represented c) = sourceStep round before c := rfl
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · exact ⟨by simp [MeasurementRoundoff.within,represented],hc.2⟩
    · exact same ▸ rest
    · simp only [List.map_cons,List.foldl_cons,sameSource]
      simpa only [sourceStep_eq] using fold

-- Both leaves consume the same decoded payload; exact f32 widening is id in F.
def leafValue (as32 : Bool) (square : F → F) (add : F → F → F) (a b : F) : F :=
  if as32 then NativeCpuKrausWeight.leaf32 (fun x _ => square x) add id a b
  else NativeCpuKrausWeight.leaf64 (fun x _ => square x) add a b

-- The value read by the actual per-plane stores after the ordered producer.
def published (as32 : Bool) (wide narrow : F → F) (s : F) (lane : Cell F) : Cell F :=
  NativeCpuTrajectory.lanes (fun x t => if as32 then narrow (wide (x*t)) else wide (x*t)) s lane

theorem producer_store (as32 : Bool) (len dim : Nat) (targets : List Nat)
    (place : Nat → Nat → Nat) (eval : Nat → Nat → Cell F) (initial : Frame F)
    (leaf : Cell F → Int) (budget : Nat → Contribution) (round : Int → Int) (last : Int)
    (cover : (NativeCpuKrausWeight.addresses len dim targets place).Perm (List.range len))
    (unit : F) (unitPos : 0 < unit) (square : F → F) (add : F → F → F)
    (q root scale : F) (qNonneg : 0 ≤ q) (sqrt : Nearest64 q root) (recip : Nearest64 (1/root) scale)
    (wide narrow : F → F)
    (wideError : ∀ z, |z| ≤ 3 → |wide z-z| ≤ u*|z|+η)
    (narrowError : as32 → ∀ z, |z| ≤ 4 → |narrow z-z| ≤ P₂ (-24)*|z|+P₂ (-150))
    (numeric : let run := staged round leaf budget (values (coordinates len dim targets) place eval) initial
      let rows := NativeCpuKrausWeight.terms len dim targets place
        (NativeCpuKrausWeight.fromLeaf (fun i => leaf (run.1 i)) budget)
      let terms := rows.map represented
      (∀ c ∈ rows, 0 ≤ c.stored) ∧
      traceBound round rows ⟨0,0⟩ ∧
      (let a := rows.foldl (sourceStep round) ⟨0,0⟩;
        MeasurementRoundoff.within (sourceFinish round a) (a.main+a.correction) last) ∧
      (∀ c ∈ terms, unit*(c.radius : F) ≤ 3*(8*u*(unit*(exactTotal terms : F)))) ∧
      unit*(last : F) ≤ 8*u*(unit*(exactTotal terms : F)) ∧
      Positive64 (unit*(run.2 : F)) ∧ q^2 = unit*(run.2 : F))
    (widthBudget : (48*((len : F)+1))*u ≤ 1)
    (localRows : let run := staged round leaf budget (values (coordinates len dim targets) place eval) initial
      ∀ i < len,
        let (a,b) := run.1 i
        unit*(leaf (a,b) : F) = leafValue as32 square add a b ∧
        0 ≤ square a ∧ 0 ≤ square b ∧
        |square a-a^2| ≤ u*a^2+η ∧ |square b-b^2| ≤ u*b^2+η ∧
        let raw := square a+square b
        |add (square a) (square b)-raw| ≤ |square a-raw| ∧
        |add (square a) (square b)-raw| ≤ |square b-raw|) :
    let run := staged round leaf budget (values (coordinates len dim targets) place eval) initial
    ∀ i < len,
      let after := published as32 wide narrow scale (run.1 i)
      let radius := if as32 then castError else mulError
      |after.1-(run.1 i).1*scale| ≤ radius ∧ |after.2-(run.1 i).2*scale| ≤ radius := by
  let run := staged round leaf budget (values (coordinates len dim targets) place eval) initial
  let sourceRows := NativeCpuKrausWeight.terms len dim targets place
    (NativeCpuKrausWeight.fromLeaf (fun i => leaf (run.1 i)) budget)
  let rows := sourceRows.map represented
  obtain ⟨nonnegative,sourceTrace,sourceFinishBound,radiusCaps,finishCap,pPositive,qSq⟩ := numeric
  obtain ⟨trace,retained⟩ := represented_trace round sourceRows ⟨0,0⟩ sourceTrace
  have finish : let p := rows.foldl (sourceStep round) ⟨0,0⟩
      MeasurementRoundoff.within (sourceFinish round p) (p.main+p.correction) last := by
    dsimp only
    rw [show rows.foldl (sourceStep round) ⟨0,0⟩ = sourceRows.foldl (sourceStep round) ⟨0,0⟩ from retained]
    exact sourceFinishBound
  have measured : run.2 = sourceFinish round (rows.foldl (sourceStep round) ⟨0,0⟩) := by
    rw [show rows.foldl (sourceStep round) ⟨0,0⟩ = sourceRows.foldl (sourceStep round) ⟨0,0⟩ from retained]
    exact (staged_same_lanes_weight round leaf budget len dim targets place eval initial cover).2
  have rowsLen : rows.length = len := by
    simpa [rows,sourceRows,NativeCpuKrausWeight.terms] using cover.length_eq
  have sameRow (c) (hc : c ∈ rows) : c.exact = c.stored ∧ 0 ≤ c.stored := by
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hc
    exact ⟨rfl,nonnegative v hv⟩
  have tNonneg : 0 ≤ exactTotal rows := nonneg_total rows (fun c hc => by
    obtain ⟨same,nonneg⟩ := sameRow c hc
    rwa [same])
  have tReal : (0 : F) ≤ unit*(exactTotal rows : F) :=
    mul_nonneg unitPos.le (by exact_mod_cast tNonneg)
  have uNonneg : (0 : F) ≤ u := (zpow_pos (by norm_num : (0:F)<2) _).le
  have room : (6*(rows.length : F)+2)*(8*u*(unit*(exactTotal rows : F))) ≤
      unit*(exactTotal rows : F) := by
    rw [rowsLen]
    have coeff : (6*(len : F)+2)*(8*u) ≤ 1 := by
      linarith only [widthBudget,uNonneg]
    calc
      _ = ((6*(len : F)+2)*(8*u))*(unit*(exactTotal rows : F)) := by ring
      _ ≤ unit*(exactTotal rows : F) := by simpa using mul_le_mul_of_nonneg_right coeff tReal
  have half := half_mass_of_local_caps rows last unitPos radiusCaps finishCap room
  change ∀ i < len, _
  intro i hi
  let a := (run.1 i).1
  let b := (run.1 i).2
  have lb := localRows i hi
  change unit*(leaf (a,b) : F) = leafValue as32 square add a b ∧
    0 ≤ square a ∧ 0 ≤ square b ∧
    |square a-a^2| ≤ u*a^2+η ∧ |square b-b^2| ≤ u*b^2+η ∧
    |add (square a) (square b)-(square a+square b)| ≤ |square a-(square a+square b)| ∧
    |add (square a) (square b)-(square a+square b)| ≤ |square b-(square a+square b)| at lb
  obtain ⟨eqLeaf,aPos,bPos,sqA,sqB,rowA,rowB⟩ := lb
  have decode : unit*(leaf (run.1 i) : F) = add (square a) (square b) := by
    change unit*(leaf (a,b) : F) = _
    cases as32 <;> exact eqLeaf
  let original := NativeCpuKrausWeight.fromLeaf (fun j => leaf (run.1 j)) budget i
  let c := represented original
  have occurs : c ∈ rows := by
    apply List.mem_map_of_mem
    apply List.mem_map_of_mem
    exact cover.mem_iff.mpr (List.mem_range.mpr hi)
  have mass : let p := unit*(sourceFinish round (rows.foldl (sourceStep round) ⟨0,0⟩) : F)
      Positive64 p ∧ q^2 = p := by
    dsimp
    rw [← measured]
    exact ⟨pPositive,qSq⟩
  have single {x sq other : F} (otherPos : 0 ≤ other)
      (row : |unit*(c.stored : F)-(sq+other)| ≤ |sq-(sq+other)|)
      (sqError : |sq-x^2| ≤ u*x^2+η) :
      |(if as32 then narrow (wide (x*scale)) else wide (x*scale))-x*scale|
         ≤ if as32 then castError else mulError := by
    obtain ⟨w,stored,werr,head,narrowStep⟩ := SelectedStore.selected_reducer_to_store
      (fun v hv => (sameRow v hv).1) (fun v hv => (sameRow v hv).2)
      trace finish half occurs unitPos otherPos row sqError mass qNonneg sqrt recip
      (fun z => some (wide z)) (fun z hz => ⟨wide z,rfl,wideError z hz⟩)
    cases as32 with
    | false => simpa [Option.some.inj stored] using werr
    | true =>
      obtain ⟨v,vstored,verr⟩ := narrowStep (fun z => some (narrow z))
        (fun h => ⟨narrow w,rfl,narrowError rfl w h⟩)
      simpa [← Option.some.inj stored, ← Option.some.inj vstored] using verr
  have row₁ : |unit*(c.stored : F)-(square a+square b)| ≤ |square a-(square a+square b)| := by
    simpa only [c,original,represented,NativeCpuKrausWeight.fromLeaf,decode] using rowA
  have row₂ : |unit*(c.stored : F)-(square b+square a)| ≤ |square b-(square b+square a)| := by
    rw [add_comm (square b) (square a)]
    simpa only [c,original,represented,NativeCpuKrausWeight.fromLeaf,decode] using rowB
  exact ⟨single bPos row₁ sqA,single aPos row₂ sqB⟩

open TrajectorySpec CpuKrausSelect CpuKrausComposition

/-- Total view used only to address an admitted finite buffer; the inactive
    branch is never read because all placed lanes lie in the admitted domain. -/
def scratchFrame {n : Nat} (state : State n F) : Frame F :=
  fun i => if h : i < n then state ⟨i,h⟩ else (0,0)

/-- One selected CPU Kraus callback consumes the given live and scratch roles,
    re-applies the checked row evaluator for the same index, and publishes the
    same normalized pair into both modeled owners. Specialized closure/ABI
    and the arithmetic's finite RNE agreement are not hidden in this theorem. -/
theorem selected_commit {E : Type} {n dim : Nat} {targets : List Nat} {place : Nat → Nat → Nat}
    (ks : List (Matrix n F)) (before : OwnedKrausCallback.Frame (State n F)) (chosen : Fin ks.length)
    (preview : ∀ j : Fin ks.length, Preview F (act ks[j] before.live) dim targets place)
    (rowAt : State n F → Fin ks.length → Nat → Nat → CpuKrausOrderedCommit.Cell F)
    (sameLive : rowAt before.live chosen = (preview chosen).eval)
    (cover : (NativeCpuKrausWeight.addresses n dim targets place).Perm (List.range n))
    (realFinite : F → Bool) (bad : E) (valid : realFinite (preview chosen).stored = true)
    (as32 : Bool) (rootAt recipAt wide narrow : F → F)
    (square : F → F) (add : F → F → F) (q : F) (qNonneg : 0 ≤ q)
    (wideError : ∀ z, |z| ≤ 3 → |wide z-z| ≤ u*|z|+η)
    (narrowError : as32 → ∀ z, |z| ≤ 4 → |narrow z-z| ≤ P₂ (-24)*|z|+P₂ (-150))
    (widthBudget : (48*((n : F)+1))*u ≤ 1)
    (numeric : let p := preview chosen
      let rows := NativeCpuKrausWeight.terms n dim targets place
        (NativeCpuKrausWeight.fromLeaf (fun i => p.leaf (p.stage.1 i)) p.budget)
      let terms := rows.map represented
      (∀ c ∈ rows, 0 ≤ c.stored) ∧
      (∀ c ∈ terms, p.unit*(c.radius : F) ≤ 3*(8*u*(p.unit*(exactTotal terms : F)))) ∧
      p.unit*(p.last : F) ≤ 8*u*(p.unit*(exactTotal terms : F)) ∧
      Positive64 p.stored ∧ q^2 = p.stored ∧
      Nearest64 q (rootAt p.stored) ∧ Nearest64 (1/rootAt p.stored) (recipAt (rootAt p.stored)))
    (localRows : let p := preview chosen
      ∀ i < n,
        let (a,b) := p.stage.1 i
        p.unit*(p.leaf (a,b) : F) = leafValue as32 square add a b ∧
        0 ≤ square a ∧ 0 ≤ square b ∧
        |square a-a^2| ≤ u*a^2+η ∧ |square b-b^2| ≤ u*b^2+η ∧
        let raw := square a+square b
        |add (square a) (square b)-raw| ≤ |square a-raw| ∧
        |add (square a) (square b)-raw| ≤ |square b-raw|) :
    let p := preview chosen
    let s := recipAt (rootAt p.stored)
    let apply := ownApply fun live scratch =>
      reapplyAt ks before.live preview rowAt id bad (scratchFrame scratch) live
    let norm := ownNormalize (normGuard (n := n) realFinite bad rootAt recipAt
      (fun x s => if as32 then narrow (wide (x*s)) else wide (x*s)))
    let after : State n F := fun i => published as32 wide narrow s (p.stage.1 i.val)
    let output := OwnedKrausCallback.visit apply norm true before chosen.val
    output = (.Ok p.stored,⟨after,after⟩) ∧
      ∀ i : Fin n,
        let r := if as32 then castError else mulError
        |(output.2.live i).1-(p.stage.1 i.val).1*s| ≤ r ∧
          |(output.2.live i).2-(p.stage.1 i.val).2*s| ≤ r := by
  let p := preview chosen
  let s := recipAt (rootAt p.stored)
  let apply := ownApply fun live scratch =>
    reapplyAt ks before.live preview rowAt id bad (scratchFrame scratch) live
  let norm := ownNormalize (normGuard (n := n) realFinite bad rootAt recipAt
    (fun x s => if as32 then narrow (wide (x*s)) else wide (x*s)))
  let after : State n F := fun i => published as32 wide narrow s (p.stage.1 i.val)
  obtain ⟨nonneg,radius,finishRadius,pRepr,pSq,rootNear,recipNear⟩ := numeric
  have positive : 0 < p.stored :=
    (zpow_pos (by norm_num : (0:F)<2) _).trans_le (SelectedScale.represented_bounds pRepr).1
  have ran := reapply_same_preview p (scratchFrame before.scratch) id bad cover positive.le
  have same : reapplyAt ks before.live preview rowAt id bad (scratchFrame before.scratch) before.live chosen.val =
      .ok ((fun i : Fin n => p.stage.1 i.val),p.stored) := by
    simp only [reapplyAt,dite_eq_left chosen.isLt,sameLive]
    exact ran
  have returned : OwnedKrausCallback.visit apply norm true before chosen.val
      = (.Ok p.stored,⟨after,after⟩) := by
    apply OwnedKrausCallback.selected_returns_both (fresh := fun i : Fin n => p.stage.1 i.val)
    · simp only [apply,ownApply,same]
    · have isValid : realFinite p.stored = true := valid
      simp [norm,ownNormalize,normGuard,isValid,positive,after,published,s]
  refine ⟨returned,?_⟩
  intro i
  rw [returned]
  have pp := producer_store as32 n dim targets place p.eval p.before p.leaf p.budget p.round p.last cover
    p.unit p.posUnit square add q (rootAt p.stored) s qNonneg rootNear recipNear
    wide narrow wideError narrowError
    ⟨nonneg,p.localTrace.1,p.localTrace.2,radius,finishRadius,pRepr,pSq⟩ widthBudget localRows i.val i.isLt
  exact pp

#print axioms represented_trace
#print axioms half_mass_of_local_caps
#print axioms producer_store
#print axioms selected_commit
end CpuKrausStoreJoin
