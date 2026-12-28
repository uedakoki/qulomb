import CpuMeasurementCallback
import CpuCollapseSurvivor
import FloatSourceLink
import CpuMultiTarget

namespace CpuCollapseSurvivor
section SelectedProjection
open CpuMeasurementCallback
variable {F : Type} [Field F] [LinearOrder F]
local notation "P₂" => SelectedScale.p2 (F := F)
local notation "RNE" => Close (P₂ (-53)) (P₂ (-1075))

-- Only the reached operations need finite decoded receipts. In particular,
-- never require a finite 1/p when the checked emitter takes the tiny arm.
theorem actual_source_scale (f : Binary64) (decode : Word → F) (wide : Bool) (norm : Word)
    (guard : f.le norm tiny = decide (decode norm ≤ P₂ (-1024)))
    (ordinary : tinyRoute wide (decode norm) = false →
      let inv := f.div one norm
      RNE (1/decode norm) (decode inv) ∧
        ∃ root, 0 ≤ root ∧ root^2 = decode inv ∧ RNE root (decode (f.sqrt inv)))
    (tinyBranch : tinyRoute wide (decode norm) = true →
      let root := f.sqrt norm
      (∃ exactRoot, 0 ≤ exactRoot ∧ exactRoot^2 = decode norm ∧ RNE exactRoot (decode root)) ∧
        RNE (1/decode root) (decode (f.div one root))) :
    ScaleTrace wide (decode norm) (decode (sourceScale f wide norm)) := by
  unfold sourceScale
  rw [guard]
  change ScaleTrace wide (decode norm)
    (decode (if tinyRoute wide (decode norm) then f.div one (f.sqrt norm) else f.sqrt (f.div one norm)))
  cases route : tinyRoute wide (decode norm) with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      obtain ⟨inv, root, rootNonneg, rootSq, last⟩ := ordinary route
      exact .normal (decode (f.div one norm)) root route inv rootNonneg rootSq last
  | true =>
      simp only [↓reduceIte]
      obtain ⟨⟨root, rootNonneg, rootSq, first⟩, last⟩ := tinyBranch route
      exact .tiny root (decode (f.sqrt norm)) route rootNonneg rootSq first last


end SelectedProjection

section StoreAndRead
open CpuMeasurementCallback CpuShotTrace
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
local notation "P₂" => SelectedScale.p2 (F := F)
local notation "R64" => Close (P₂ (-53)) (P₂ (-1075))
local notation "R32" => Close (P₂ (-24)) (P₂ (-150))

private def selected (state : State A) (targets : List Nat) (i : Nat) : State A :=
  state.filter (fun q => Measurement.pack q.1 targets == i)

private def realRow (f : Binary64) (plane : Plane A) (read : Word → F)
    (a : Cell A) : Row F :=
  ⟨read (plane.promote a.1),read (plane.promote a.2),read (contribution f plane a)⟩

private def postCell (f : Binary64) (plane : Plane A) (scale : Word) (a : Cell A) : Cell A :=
  let oneLane := fun val => plane.store (f.mul (plane.promote val) scale)
  (oneLane a.1,oneLane a.2)

private def scaleAt (f : Binary64) (wide : Bool) (state : State A) (plane : Plane A)
    (targets : List Nat) (i : Nat) : Word :=
  sourceScale f wide (selectedNorm f plane state targets i)

private theorem actual_collapse_map (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (targets : List Nat) (i : Nat)
    (accepted : normRejected f (selectedNorm f plane state targets i) = false) :
    CpuMeasurementCallback.collapse f plane wide state targets i =
      .ok (CpuMultiTarget.collapse (plane.zero,plane.zero)
        (postCell f plane (sourceScale f wide (selectedNorm f plane state targets i))) targets i state) := by
  unfold CpuMeasurementCallback.collapse
  rw [norm_is_ordered_fold] at accepted ⊢
  simp only [accepted, Bool.false_eq_true, ↓reduceIte, CpuMultiTarget.collapse, postCell]
  simp only [beq_iff_eq]

-- Same original pair produces the actual stored pair, not a ghost or
-- separately reinitialized state. More only asserts the local reached FP
-- agreements, never the final positive weight or key.
theorem accepted_project (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (error : Fault → E)
    (state : State A) (targets : List Nat) (i : Nat) (read : Word → F)
    (q unit : F) (weight : Cell A → Int)
    (mul64 narrow32 square : F → F) (plus : F → F → F)
    (accepted : normRejected f (selectedNorm f plane state targets i) = false)
    (rootPositive : 0 < q) (rootSquare : q^2 = read (selectedNorm f plane state targets i))
    (rawFinite : SelectedScale.Positive64 (read (selectedNorm f plane state targets i)))
    (bound : ((selected state targets i).length : F) ≤ P₂ 64)
    (mass : read (selectedNorm f plane state targets i) ≤
      (3/2)*(((selected state targets i).map (fun r => (realRow f plane read r.2).weight)).sum))
    (scaleProof : ScaleTrace wide (read (selectedNorm f plane state targets i)) (read (scaleAt f wide state plane targets i)))
    (normRows : ∀ row ∈ selected state targets i, RoundedRow (realRow f plane read row.2))
    (roundLane : ∀ row ∈ selected state targets i, ∀ a ∈ [row.2.1,row.2.2],
      let x := read (plane.promote a)
      let mult := f.mul (plane.promote a) (scaleAt f wide state plane targets i)
      let back := plane.promote (plane.store mult)
      let storedSquare := f.mul back back
      read mult = mul64 x ∧ R64 (x*read (scaleAt f wide state plane targets i)) (read mult) ∧
        (wide = false → R32 (read mult) (narrow32 (read mult))) ∧
        read back = stored wide narrow32 (read mult) ∧
        read storedSquare = square (read back) ∧
        R64 ((read back)^2) (read storedSquare) ∧ ZeroCompetitor ((read back)^2) (read storedSquare))
    (roundAndDecodeWeight : ∀ row ∈ selected state targets i,
      let after := postCell f plane (scaleAt f wide state plane targets i) row.2
      let a := plane.promote after.1
      let b := plane.promote after.2
      let u := read (f.mul a a)
      let v := read (f.mul b b)
      let total := read (contribution f plane after)
      total = plus u v ∧ R64 (u+v) total ∧ total = unit*(weight after : F))
    (unitPos : 0 < unit)
    (round : Int → Int) (binAdd : CpuMultiTarget.Addition round)
    (weightsNonnegative : ∀ a, 0 ≤ weight a) (zeroWeight : weight (plane.zero,plane.zero) = 0)
    (replay : List Nat) (sameTargets : ∀ t, t ∈ targets ↔ t ∈ replay) :
    (represented base f plane wide scratch error).collapse state targets i =
      .ok (CpuMultiTarget.collapse (plane.zero,plane.zero) (postCell f plane (scaleAt f wide state plane targets i)) targets i state) ∧
    (∃ b ∈ state, Measurement.pack b.1 targets = i ∧
      0 < weight (postCell f plane (scaleAt f wide state plane targets i) b.2)) ∧
    (∀ j, 0 < CpuMultiTarget.binWeight round weight replay j
      (CpuMultiTarget.collapse (plane.zero,plane.zero)
        (postCell f plane (scaleAt f wide state plane targets i)) targets i state) ↔
      j = CpuMultiTarget.reorder targets i replay) := by
  let keep := selected state targets i
  let rows := keep.map (fun r => realRow f plane read r.2)
  let norm := selectedNorm f plane state targets i
  let s := scaleAt f wide state plane targets i
  let ret := fun x => stored wide narrow32 (mul64 x)
  have origin (x : F)
      (inRows : x ∈ rows.flatMap (fun r => [r.re,r.im])) :
      ∃ r ∈ keep, ∃ a ∈ [r.2.1,r.2.2], read (plane.promote a) = x := by
    obtain ⟨row,hrow,planeMember⟩ := List.mem_flatMap.mp inRows
    obtain ⟨r,hr,rfl⟩ := List.mem_map.mp hrow
    simp only [realRow,List.mem_cons,List.not_mem_nil,or_false] at planeMember
    rcases planeMember with rfl | rfl
    · exact ⟨r,hr,r.2.1,by simp,rfl⟩
    · exact ⟨r,hr,r.2.2,by simp,rfl⟩
  have localLane (r : Nat × Cell A) (member : r ∈ keep) (a : A)
      (fromRow : a ∈ [r.2.1,r.2.2]) :
      let x := read (plane.promote a)
      R64 (x*read s) (mul64 x) ∧ (wide = false → R32 (mul64 x) (narrow32 (mul64 x))) ∧
        R64 ((ret x)^2) (square (ret x)) ∧ ZeroCompetitor ((ret x)^2) (square (ret x)) := by
    obtain ⟨m,mr,nr,b,sq,sqr,sqz⟩ := roundLane r member a fromRow
    rw [m] at mr nr b
    rw [sq,b] at sqr sqz
    exact ⟨mr,nr,sqr,sqz⟩
  have rowOutputs (r : Nat × Cell A) (hr : r ∈ keep) :
      let rr := realRow f plane read r.2
      let result := read (contribution f plane (postCell f plane s r.2))
      result = plus (square (ret rr.re)) (square (ret rr.im)) ∧
      R64 (square (ret rr.re) + square (ret rr.im)) result ∧
      result = unit*(weight (postCell f plane s r.2) : F) := by
    obtain ⟨lm,_,_,lb,ls,_,_⟩ := roundLane r hr r.2.1 (by simp)
    obtain ⟨rm,_,_,rb,rs,_,_⟩ := roundLane r hr r.2.2 (by simp)
    obtain ⟨sumEq,sumRNE,unitEq⟩ := roundAndDecodeWeight r hr
    dsimp only [postCell] at sumEq sumRNE
    rw [ls,lb,lm,rs,rb,rm] at sumEq sumRNE
    exact ⟨sumEq,sumRNE,unitEq⟩
  have hasPositive := selected_row_has_positive_replay rows wide (read norm) q (read s)
    mul64 narrow32 square plus (by simpa [rows] using bound)
    (by dsimp only [rows]; rw [List.map_map]; exact mass)
    rawFinite rootPositive rootSquare scaleProof
    (fun row h => by obtain ⟨r,hr,rfl⟩ := List.mem_map.mp h; exact normRows r hr)
    (fun x h => by
      obtain ⟨r,hr,a,ha,rfl⟩ := origin x h
      exact (localLane r hr a ha).1)
    (fun b x h => by
      obtain ⟨r,hr,a,ha,rfl⟩ := origin x h
      exact (localLane r hr a ha).2.1 b)
    (fun x h => by
      obtain ⟨r,hr,a,ha,rfl⟩ := origin x h
      exact (localLane r hr a ha).2.2)
    (fun row h => by
      obtain ⟨r,hr,rfl⟩ := List.mem_map.mp h
      obtain ⟨eq,near,_⟩ := rowOutputs r hr
      exact eq ▸ near)
  obtain ⟨row,hrow,positive⟩ := hasPositive
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp hrow
  have decoded := rowOutputs r hr
  have hw : 0 < (weight (postCell f plane s r.2) : F) := by
    apply (mul_pos_iff_of_pos_left unitPos).mp
    exact decoded.2.2 ▸ (decoded.1.symm ▸ positive)
  obtain ⟨present,matching⟩ := List.mem_filter.mp hr
  have matchOutcome : Measurement.pack r.1 targets = i := beq_iff_eq.mp matching
  have positiveWeight : 0 < weight (postCell f plane s r.2) := by exact_mod_cast hw
  refine ⟨?_, ⟨r,present,matchOutcome,positiveWeight⟩, ?_⟩
  · unfold represented
    change (match CpuMeasurementCallback.collapse f plane wide state targets i with
      | .ok result => Except.ok result
      | .error why => Except.error (error why)) = _
    rw [actual_collapse_map f plane wide state targets i accepted]
    rfl
  · intro j
    let sameScale := postCell f plane s
    have replayBins := CpuMultiTarget.replay_bin_positive round binAdd weight weightsNonnegative
      (plane.zero,plane.zero) zeroWeight sameScale targets replay sameTargets state
      r.1 r.2 present positiveWeight j
    have reordered := CpuMultiTarget.reorder_pack targets replay (fun t ht => (sameTargets t).mpr ht) r.1
    rw [matchOutcome] at replayBins reordered
    exact replayBins.trans (by rw [reordered])

end StoreAndRead

open CpuMeasurementCallback CpuShotTrace

-- Only local IEEE identities on the actually reached zero and positive
-- bin. No value of the threshold or selector result is assumed.
structure SingleBinPrimitives (f : Binary64) (p : Word) : Prop where
  zeroValue : f.decode (0#64) = some 0
  value : ∃ x, f.decode p = some x ∧ 0 < x
  zz : f.add (0#64) (0#64) = 0#64
  zp : f.add (0#64) p = p
  pz : f.add p (0#64) = p
  subzz : f.sub (0#64) (0#64) = 0#64
  subpp : f.sub p p = 0#64
  magCheck : f.le (mag (0#64)) (mag p) = true
  revMagCheck : f.le (mag p) (mag (0#64)) = false
  zzLt : f.lt (0#64) (0#64) = false
  zpLt : f.lt (0#64) p = true

private theorem update_zeros (f : Binary64) (p : Word) (localFP : SingleBinPrimitives f p) :
    update f (0#64,0#64) (0#64) = (0#64,0#64) ∧ update f (0#64,0#64) p = (p,0#64) ∧ update f (p,0#64) (0#64) = (p,0#64) := by
  constructor
  · by_cases h : f.le (mag (0#64)) (mag (0#64)) = true <;> simp [update,h,localFP.zz,localFP.subzz]
  · constructor
    · simp [update,localFP.revMagCheck,localFP.zp,localFP.subpp,localFP.zz]
    · simp [update,localFP.magCheck,localFP.pz,localFP.subpp,localFP.zz]

private theorem no_contribution (f : Binary64) (old : Word × Word)
    (unchanged : update f old (0#64) = old) (n : Nat) :
    (List.replicate n (0#64)).foldl (update f) old = old := by
  induction n with
  | zero => rfl
  | succ n ih => simpa only [List.replicate_succ,List.foldl_cons,unchanged] using ih

private theorem visit_zeros (f : Binary64) (zero : f.lt (0#64) (0#64) = false)
    (n : Nat) (threshold : Word) (start : Nat) (previous : Option Nat) :
    (SourceScan.visit (event f) threshold start previous (List.replicate n (0#64))).1 = previous := by
  induction n generalizing threshold start with
  | zero => rfl
  | succ n ih => simpa [List.replicate_succ,SourceScan.visit,event,zero] using ih (f.sub threshold (0#64)) (start+1)

private theorem visit_single_bin (f : Binary64) (p : Word) (localFP : SingleBinPrimitives f p)
    (before after : Nat) (threshold : Word) (start : Nat) (previous : Option Nat) :
    (SourceScan.visit (event f) threshold start previous
      (List.replicate before (0#64) ++ p :: List.replicate after (0#64))).1 = some (start+before) := by
  induction before generalizing threshold start with
  | zero =>
    by_cases h : f.lt threshold p = true
    · simp [SourceScan.visit,event,localFP.zpLt,h]
    · simp [SourceScan.visit,event,localFP.zpLt,h,visit_zeros f localFP.zzLt]
  | succ n ih =>
    simp only [List.replicate_succ,List.cons_append,SourceScan.visit,event,localFP.zzLt,
      Bool.false_and,Bool.false_eq_true,↓reduceIte]
    simpa only [Nat.add_assoc,Nat.add_comm 1 n] using ih (f.sub threshold (0#64)) (start+1)

-- The old compiled-bodies selector handles all thresholds here, including
-- the fallback when the single supported word is not a strict crossing.
theorem selector_single_bin (f : Binary64) (p : Word) (localFP : SingleBinPrimitives f p)
    (before after : Nat) (seed : Cursor) :
    selector f (List.replicate before (0#64) ++ p :: List.replicate after (0#64)) seed =
      (.ok before, sourceAdvance seed) := by
  obtain ⟨v,decoded,pos⟩ := localFP.value
  obtain ⟨zero,insert,padded⟩ := update_zeros f p localFP
  have allValid :
      (List.replicate before (0#64) ++ p :: List.replicate after (0#64)).any (binRejected f) = false := by
    apply List.any_eq_false.mpr
    intro w member
    have membership : w = (0#64) ∨ w = p := by
      rcases List.mem_append.mp member with pre | rest
      · exact Or.inl (List.eq_of_mem_replicate pre)
      · rcases List.mem_cons.mp rest with matching | tail
        · exact Or.inr matching
        · exact Or.inl (List.eq_of_mem_replicate tail)
    rcases membership with rfl | rfl
    · simp [binRejected,localFP.zeroValue]
    · simp [binRejected,decoded,not_lt.mpr pos.le]
  have total : weightedTotal f (List.replicate before (0#64) ++ p :: List.replicate after (0#64)) = p := by
    change finish f
      ((List.replicate before (0#64) ++ p :: List.replicate after (0#64)).foldl (update f)
        (0#64,0#64)) = _
    rw [List.foldl_append,no_contribution f _ zero,List.foldl_cons,insert,no_contribution f _ padded]
    exact localFP.pz
  have accepted : totalRejected f p = false := by simp [totalRejected,decoded,not_le.mpr pos]
  rw [selector_checked,allValid,total]
  dsimp only
  rw [accepted]
  simp only [Bool.false_eq_true,↓reduceIte,visit_single_bin f p localFP,Nat.zero_add,Option.elim_some]


private theorem single_words (ws : List Word) (p : Word) (index : Nat)
    (fits : index < ws.length) (seen : ws[index]? = some p)
    (off : ∀ j q, j ≠ index → ws[j]? = some q → q = (0#64)) :
    ws = List.replicate index (0#64) ++ p :: List.replicate (ws.length-(index+1)) (0#64) := by
  have pre : ws.take index = List.replicate index (0#64) := by
    have len : (ws.take index).length = index := by simp [Nat.min_eq_left fits.le]
    conv_rhs => rw [← len]
    apply List.eq_replicate_length.mpr
    intro q h
    obtain ⟨j,hj,rfl⟩ := List.mem_iff_getElem.mp h
    have jLt : j < index := by simp at hj; omega
    exact off j _ jLt.ne (by rw [← List.getElem?_take_of_lt jLt, List.getElem?_eq_getElem hj])
  have post : ws.drop (index+1) =
      List.replicate (ws.length-(index+1)) (0#64) := by
    rw [← List.length_drop]
    apply List.eq_replicate_length.mpr
    intro q h
    obtain ⟨j,hj,rfl⟩ := List.mem_iff_getElem.mp h
    apply off (index+1+j) _ (by omega)
    rw [← List.getElem?_drop,List.getElem?_eq_getElem hj]
  have mid : ws[index] = p := by simpa only [List.getElem?_eq_getElem fits, Option.some.injEq] using seen
  calc
    ws = ws.take index ++ ws.drop index := (List.take_append_drop index ws).symm
    _ = _ := by rw [pre,List.drop_eq_getElem_cons fits,mid,post]

private theorem nonnegative_bin (round : Int → Int) (add : CpuMultiTarget.Addition round)
    (weight : A → Int) (nonneg : ∀ a, 0 ≤ weight a) (targets : List Nat) (i : Nat)
    (state : List (Nat × A)) : 0 ≤ CpuMultiTarget.binWeight round weight targets i state := by
  unfold CpuMultiTarget.binWeight
  generalize state.filter (fun p => Measurement.pack p.1 targets == i) = rows
  suffices ∀ acc, 0 ≤ acc → 0 ≤ rows.foldl (fun s p => round (s+weight p.2)) acc by exact this 0 (by decide)
  induction rows with
  | nil => exact fun _ good => good
  | cons p rest ih =>
    intro a ha
    exact ih _ (add a (weight p.2) ha (nonneg p.2)).1

-- Reached bin decoding is still a primitive trace certificate. The
-- selector's finite total, selected outcome, crossing/fallback and cursor
-- are consequences, not certificates supplied by this caller.
theorem actual_sample_from_unique_weight (f : Binary64) (plane : Plane A) (state : State A)
    (targets : List Nat) (scratch index : Nat) (seed : Cursor)
    (round : Int → Int) (add : CpuMultiTarget.Addition round)
    (weight : Cell A → Int) (nonneg : ∀ x, 0 ≤ weight x)
    (unit : Rat) (unitPos : 0 < unit)
    (width : targets.length < 64) (room : 2^targets.length ≤ scratch)
    (inRange : index < 2^targets.length)
    (support : ∀ j, 0 < CpuMultiTarget.binWeight round weight targets j state ↔ j = index)
    (decoded : ∀ (j : Nat) (w : Word), (bins f plane state targets (2^targets.length))[j]? = some w →
      f.decode w = some (unit * (CpuMultiTarget.binWeight round weight targets j state : Rat)))
    (zeroBits : ∀ (j : Nat) (w : Word), (bins f plane state targets (2^targets.length))[j]? = some w →
      f.decode w = some 0 → w = (0#64))
    (primitive : ∀ p, (∃ v, f.decode p = some v ∧ 0 < v) → SingleBinPrimitives f p) :
    sample f plane state targets scratch seed = (.ok index, sourceAdvance seed) := by
  let ws := bins f plane state targets (2^targets.length)
  have length : ws.length = 2^targets.length := by simp [ws, bins]
  have fit : index < ws.length := by rwa [length]
  let p := ws[index]
  have chosen : ws[index]? = some p := List.getElem?_eq_getElem fit
  have pos : 0 < CpuMultiTarget.binWeight round weight targets index state := (support index).mpr rfl
  have finite : ∃ v, f.decode p = some v ∧ 0 < v :=
    ⟨_, decoded _ _ chosen, mul_pos unitPos (by exact_mod_cast pos)⟩
  have off (j q) (neq : j ≠ index) (seen : ws[j]? = some q) : q = (0#64) := by
    have h := nonnegative_bin round add weight nonneg targets j state
    have no : ¬ 0 < CpuMultiTarget.binWeight round weight targets j state := fun hp => neq ((support j).mp hp)
    have z : CpuMultiTarget.binWeight round weight targets j state = 0 := by omega
    apply zeroBits _ _ seen
    simpa [z] using decoded _ _ seen
  have shape := single_words ws p index fit chosen off
  unfold sample
  simp only [width.not_ge,room.not_gt,↓reduceIte]
  change selector f ws seed = _
  rw [shape]
  exact selector_single_bin f p (primitive _ finite) index _ seed


-- This is exactly the replay selector expected by the existing public
-- batch theorem, not a separate abstract sampler or seed reset.
theorem replay_selector_from_accepted_weight (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (err : Fault → E)
    (state : State A) (targets : List Nat) (index : Nat)
    (round : Int → Int) (roundProduct : Rat → Int) (add : CpuMultiTarget.Addition round)
    (weight : Cell A → Int) (nonneg : ∀ x, 0 ≤ weight x)
    (unit : Rat) (unitPos : 0 < unit)
    (width : targets.length < 64) (room : 2^targets.length ≤ scratch)
    (inRange : index < 2^targets.length)
    (support : ∀ j, 0 < CpuMultiTarget.binWeight round weight targets j state ↔ j = index)
    (decoded : ∀ (j : Nat) (w : Word), (bins f plane state targets (2^targets.length))[j]? = some w →
      f.decode w = some (unit * (CpuMultiTarget.binWeight round weight targets j state : Rat)))
    (zeroBits : ∀ (j : Nat) (w : Word), (bins f plane state targets (2^targets.length))[j]? = some w →
      f.decode w = some 0 → w = (0#64))
    (primitive : ∀ p, (∃ v, f.decode p = some v ∧ 0 < v) → SingleBinPrimitives f p) :
    CpuMultiTarget.Selects (represented base f plane wide scratch err) round weight roundProduct state targets := by
  intro seed i picked
  obtain ⟨b,hb,pos⟩ := CpuMultiTarget.pick_support round roundProduct seed _ i picked
  rw [CpuMultiTarget.bins_get] at hb
  split at hb
  · cases hb
    have matchIndex := (support i).mp pos
    subst i
    have replay := actual_sample_from_unique_weight f plane state targets scratch index seed
      round add weight nonneg unit unitPos width room inRange support decoded zeroBits primitive
    simp [represented,replay]
  · contradiction



open CpuMeasurementCallback CpuShotTrace

def visits (targets : List Nat) (i : Nat) (state : State A) : State A :=
  state.filter (fun row => Measurement.pack row.1 targets == i)

-- Exact source order: filter out unrelated loop iterations, without
-- reassociating any rounded addition in the addressed bin.
theorem source_bin_rows (f : Binary64) (plane : Plane A) (targets : List Nat)
    (state : State A) (count i : Nat) (inRange : i < count) :
    (bins f plane state targets count)[i]? =
      some ((visits targets i state).foldl (fun acc row => f.add acc (contribution f plane row.2)) 0) := by
  have fold (init : Nat → Word) :
      state.foldl (fun table row k => if Measurement.pack row.1 targets = k then
        f.add (table k) (contribution f plane row.2) else table k) init i =
      (visits targets i state).foldl (fun acc row => f.add acc (contribution f plane row.2)) (init i) := by
    induction state generalizing init with
    | nil => rfl
    | cons row rest ih =>
      rw [List.foldl_cons, ih]
      by_cases selected : Measurement.pack row.1 targets = i <;> simp [visits,selected]
  unfold bins
  simp only [List.getElem?_map,List.getElem?_range,inRange,Option.map_some]
  exact congrArg some (fold (fun _ => 0))


-- The source prefix determines the two reached operands. Previous decoder
-- agreement is a premise of one local FP step, not an assumed final bin.
private def binStep (f : Binary64) (plane : Plane A) (round : Int → Int)
    (weight : Cell A → Int) (unit : Rat) (done : State A) : Prop :=
  let w := done.foldl (fun acc r => f.add acc (contribution f plane r.2)) 0
  let n := done.foldl (fun acc r => round (acc+weight r.2)) 0
  f.decode w = some (unit * (n : Rat)) ∧ (n = 0 → w = (0#64))

def LocalBinSteps (f : Binary64) (plane : Plane A) (round : Int → Int)
    (weight : Cell A → Int) (unit : Rat) (rows : State A) : Prop :=
  ∀ pre row rest, rows = pre ++ row :: rest →
    let w := pre.foldl (fun acc r => f.add acc (contribution f plane r.2)) 0
    let n := pre.foldl (fun acc r => round (acc+weight r.2)) 0
    let next := f.add w (contribution f plane row.2)
    let n' := round (n+weight row.2)
    f.decode w = some (unit * (n : Rat)) →
      f.decode next = some (unit * (n' : Rat)) ∧ (n' = 0 → next = (0#64))

private theorem finish_steps (f : Binary64) (plane : Plane A) (round : Int → Int)
    (weight : Cell A → Int) (unit : Rat) (rows : State A)
    (zero : f.decode (0#64) = some 0) (each : LocalBinSteps f plane round weight unit rows) :
    binStep f plane round weight unit rows := by
  have eachPrefix (left right : State A) (joined : rows = left ++ right)
      (known : binStep f plane round weight unit left) :
      binStep f plane round weight unit rows := by
    induction right generalizing left with
    | nil => simpa [joined] using known
    | cons row tail ih =>
      refine ih (left ++ [row]) (by simpa [List.append_assoc] using joined) ?_
      simpa only [binStep,List.foldl_append,List.foldl_cons,List.foldl_nil] using
        each left row tail joined known.1
  apply eachPrefix [] rows (by simp)
  exact ⟨by simpa [binStep] using zero, fun _ => rfl⟩

theorem actual_bin_decode_from_steps (f : Binary64) (plane : Plane A)
    (state : State A) (targets : List Nat) (count i : Nat) (round : Int → Int)
    (weight : Cell A → Int) (unit : Rat) (zero : f.decode (0#64) = some 0)
    (each : LocalBinSteps f plane round weight unit (visits targets i state))
    (w : Word) (found : (bins f plane state targets count)[i]? = some w) :
    let n := CpuMultiTarget.binWeight round weight targets i state
    f.decode w = some (unit * (n : Rat)) ∧ (n = 0 → w = (0#64)) := by
  have countFit : i < count := by
    have valid : i < (bins f plane state targets count).length := (List.getElem?_eq_some_iff.mp found).choose
    simpa [bins] using valid
  rw [source_bin_rows f plane targets state count i countFit, Option.some.injEq] at found
  subst w
  exact finish_steps f plane round weight unit (visits targets i state) zero each

-- Same integer computed bins feed the hardware-independent accepted replay
-- selector; no supplied whole decoded bin, chosen word, or success flag.
theorem replay_selector_from_local_bins (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (err : Fault → E)
    (state : State A) (targets : List Nat) (index : Nat)
    (round : Int → Int) (roundProduct : Rat → Int) (add : CpuMultiTarget.Addition round)
    (weight : Cell A → Int) (nonneg : ∀ x, 0 ≤ weight x)
    (unit : Rat) (unitPos : 0 < unit)
    (width : targets.length < 64) (room : 2^targets.length ≤ scratch)
    (inRange : index < 2^targets.length)
    (support : ∀ j, 0 < CpuMultiTarget.binWeight round weight targets j state ↔ j = index)
    (zero : f.decode (0#64) = some 0)
    (certificate : ∀ j, j < 2^targets.length →
      LocalBinSteps f plane round weight unit (visits targets j state))
    (primitive : ∀ p, (∃ v, f.decode p = some v ∧ 0 < v) → SingleBinPrimitives f p) :
    CpuMultiTarget.Selects (represented base f plane wide scratch err) round weight roundProduct state targets := by
  have trace (j : Nat) (w : Word) (hit : (bins f plane state targets (2^targets.length))[j]? = some w) :=
    actual_bin_decode_from_steps f plane state targets _ j round weight unit zero
      (certificate j (by simpa [bins] using (List.getElem?_eq_some_iff.mp hit).choose)) w hit
  apply replay_selector_from_accepted_weight base f plane wide scratch err state targets index
    round roundProduct add weight nonneg unit unitPos width room inRange support
  · exact fun j w hit => (trace j w hit).1
  · intro j w hit hz
    obtain ⟨equal,canonical⟩ := trace j w hit
    rw [hz,Option.some.injEq] at equal
    apply canonical
    have intZero := (mul_eq_zero.mp equal.symm).resolve_left unitPos.ne'
    exact_mod_cast intZero
  · exact primitive


open Accumulation

private def decoded (f : Binary64) (unit : Rat) (w : Word) (n : Int) : Prop :=
  f.decode w = some (unit * (n : Rat))

private def addAt (f : Binary64) (round : Int → Int) (unit : Rat)
    (a b : Word) (x y : Int) : Prop :=
  decoded f unit a x → decoded f unit b y → decoded f unit (f.add a b) (round (x+y))

private def subAt (f : Binary64) (round : Int → Int) (unit : Rat)
    (a b : Word) (x y : Int) : Prop :=
  decoded f unit a x → decoded f unit b y → decoded f unit (f.sub a b) (round (x-y))

/-- One reached Finite Neumaier step from the pinned CPU Word projection.
    Each binary64 operation is certified on its actual operands only. -/
def ReachedNormStep (f : Binary64) (round : Int → Int) (unit : Rat)
    (s : Word × Word) (v : Sum) (p : Word) (n : Int) : Prop :=
  let next := f.add s.1 p
  let nNext := round (v.main + n)
  let large := f.le (mag p) (mag s.1)
  let big := if large then s.1 else p
  let small := if large then p else s.1
  let nBig := if large then v.main else n
  let nSmall := if large then n else v.main
  let delta := f.sub big next
  let nDelta := round (nBig-nNext)
  let residue := f.add delta small
  let nResidue := round (nDelta+nSmall)
  decoded f unit p n ∧
    large = decide (v.main.natAbs ≥ n.natAbs) ∧
    addAt f round unit s.1 p v.main n ∧
    subAt f round unit big next nBig nNext ∧
    addAt f round unit delta small nDelta nSmall ∧
    addAt f round unit s.2 residue v.correction nResidue

private theorem decoded_step (f : Binary64) (round : Int → Int) (unit : Rat)
    (s : Word × Word) (v : Sum) (p : Word) (c : Contribution)
    (main : decoded f unit s.1 v.main) (corr : decoded f unit s.2 v.correction)
    (step : ReachedNormStep f round unit s v p c.stored) :
    decoded f unit (update f s p).1 (sourceStep round v c).main ∧
      decoded f unit (update f s p).2 (sourceStep round v c).correction := by
  rcases step with ⟨pd,branch,sum,sub,residue,adjust⟩
  have dNext := sum main pd
  by_cases br : v.main.natAbs ≥ c.stored.natAbs
  · have key : f.le (mag p) (mag s.1) = true := by simpa [br] using branch
    simp only [key,ite_true] at sub residue adjust
    have dRes := residue (sub main dNext) pd
    simpa [update,sourceStep,key,br] using And.intro dNext (adjust corr dRes)
  · have key : f.le (mag p) (mag s.1) = false := by simpa [br] using branch
    simp only [key,Bool.false_eq_true,ite_false] at sub residue adjust
    have dRes := residue (sub pd dNext) main
    simpa [update,sourceStep,key,br] using And.intro dNext (adjust corr dRes)

def ReplayNormRows (f : Binary64) (plane : Plane A) (state : State A)
    (targets : List Nat) (chosen : Nat) (input : Cell A → Contribution) :
    List (Word × Contribution) :=
  (state.filter fun row => Measurement.pack row.1 targets == chosen).map
    (fun row => (contribution f plane row.2, input row.2))

private def foldWords (f : Binary64) (rows : List (Word × Contribution)) : Word × Word :=
  rows.foldl (fun old row => update f old row.1) (0, 0)

private def foldReference (round : Int → Int) (rows : List (Word × Contribution)) : Sum :=
  (rows.map Prod.snd).foldl (sourceStep round) ⟨0,0⟩

def LocalNormSteps (f : Binary64) (round : Int → Int) (unit : Rat)
    (rows : List (Word × Contribution)) : Prop :=
  ∀ pre term tail, rows = pre ++ term :: tail →
    ReachedNormStep f round unit (foldWords f pre) (foldReference round pre) term.1 term.2.stored

private theorem decode_folds (f : Binary64) (round : Int → Int) (unit : Rat)
    (rows : List (Word × Contribution)) (zero : f.decode (0#64) = some 0)
    (steps : LocalNormSteps f round unit rows) :
    decoded f unit (foldWords f rows).1 (foldReference round rows).main ∧
      decoded f unit (foldWords f rows).2 (foldReference round rows).correction := by
  have finish (pre tail : List (Word × Contribution)) (joined : rows = pre ++ tail)
      (oldMain : decoded f unit (foldWords f pre).1 (foldReference round pre).main)
      (oldCorrection : decoded f unit (foldWords f pre).2 (foldReference round pre).correction) :
      decoded f unit (foldWords f rows).1 (foldReference round rows).main ∧
        decoded f unit (foldWords f rows).2 (foldReference round rows).correction := by
    induction tail generalizing pre with
    | nil => simpa [joined] using And.intro oldMain oldCorrection
    | cons row rest ih =>
      have step := decoded_step f round unit _ _ _ row.2 oldMain oldCorrection (steps pre row rest joined)
      have next := ih (pre ++ [row]) (by simpa [List.append_assoc] using joined)
      simp only [foldWords, foldReference, List.map_append, List.map_cons, List.map_nil,
        List.foldl_append, List.foldl_cons, List.foldl_nil] at next
      exact next step.1 step.2
  apply finish [] rows (by simp)
  · simpa [foldWords,foldReference,decoded] using zero
  · simpa [foldWords,foldReference,decoded] using zero

def ReplayNormMargin (f : Binary64) (round : Int → Int) (unit : Rat)
    (rows : List (Word × Contribution)) (last : Int) : Prop :=
  let terms := rows.map Prod.snd
  let s := foldWords f rows
  let v := foldReference round rows
  LocalNormSteps f round unit rows ∧
    addAt f round unit s.1 s.2 v.main v.correction ∧
    traceBound round terms ⟨0,0⟩ ∧
    MeasurementRoundoff.within (sourceFinish round v) (v.main + v.correction) last ∧
    errorTotal terms + last < exactTotal terms

-- This branch does not reuse the ordinary += bin or its positivity.  It
-- re-decodes the actual compensated fold on the very same projected rows.
theorem replay_norm_accepted (f : Binary64) (plane : Plane A) (round : Int → Int)
    (unit : Rat) (unitPos : 0 < unit) (zero : f.decode (0#64) = some 0)
    (state : State A) (targets : List Nat) (chosen : Nat) (input : Cell A → Contribution) (last : Int)
    (certified : ReplayNormMargin f round unit (ReplayNormRows f plane state targets chosen input) last) :
    normRejected f (selectedNorm f plane state targets chosen) = false := by
  let rows := ReplayNormRows f plane state targets chosen input
  let terms := rows.map Prod.snd
  let s := foldWords f rows
  let v := foldReference round rows
  obtain ⟨steps,lastOp,trace,finalError,margin⟩ := certified
  obtain ⟨main,corr⟩ := decode_folds f round unit rows zero steps
  have final : f.decode (finish f s) = some (unit*(sourceFinish round v : Rat)) :=
    lastOp main corr
  have bound := generated_finish_error round terms trace last finalError
  have positive : 0 < sourceFinish round v := by
    change MeasurementRoundoff.within (sourceFinish round v) (exactTotal terms)
      (errorTotal terms + last) at bound
    exact (Int.sub_pos_of_lt margin).trans_le bound.1
  have productPos : 0 < unit*(sourceFinish round v : Rat) :=
    mul_pos unitPos (by exact_mod_cast positive)
  have actual : selectedNorm f plane state targets chosen = finish f s := by
    rw [norm_is_ordered_fold]
    simp only [s, rows, ReplayNormRows, foldWords, List.foldl_map]
  simp [normRejected,actual,final,not_le.mpr productPos]

/-- Interpretation of a finite machine word in the ordered field used for roots.
    It does not extend the decoder to NaN, infinity or arbitrary machine states. -/
private def finiteValue [RatCast F] (f : Binary64) (read : Word → F) (w : Word) : Prop :=
  ∃ v : Rat, f.decode w = some v ∧ read w = (v : F)

private def projectCell (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (first : List Nat) (i : Nat) : Cell A → Cell A :=
  postCell f plane (scaleAt f wide state plane first i)

private def projected (f : Binary64) (plane : Plane A) (wide : Bool)
    (state : State A) (first : List Nat) (i : Nat) : State A :=
  CpuMultiTarget.collapse (plane.zero,plane.zero) (projectCell f plane wide state first i) first i state

section FirstProjection
variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
local notation "P₂" => SelectedScale.p2 (F := F)
local notation "R64" => Close (P₂ (-53)) (P₂ (-1075))
local notation "R32" => Close (P₂ (-24)) (P₂ (-150))

/-- Reached numeric facts, not a successful collapse or its resulting rows.
    The represented norm is related to the rational decoder, and the first scale
    comes from the actual two guarded schedules, not from a supplied function. -/
structure FirstProjectionTrace (f : Binary64) (plane : Plane A) (wide : Bool) (state : State A)
    (targets : List Nat) (i : Nat) (read : Word → F) (unit : Rat) (weight : Cell A → Int)
    (mul64 narrow32 square : F → F) (plus : F → F → F) : Prop where
  normFinite : finiteValue f read (selectedNorm f plane state targets i)
  root : ∃ q : F, 0 < q ∧ q^2 = read (selectedNorm f plane state targets i)
  rawFinite : SelectedScale.Positive64 (read (selectedNorm f plane state targets i))
  bound : ((selected state targets i).length : F) ≤ P₂ 64
  mass : read (selectedNorm f plane state targets i) ≤
    (3/2)*(((selected state targets i).map (fun r => (realRow f plane read r.2).weight)).sum)
  guard : f.le (selectedNorm f plane state targets i) tiny =
    decide (read (selectedNorm f plane state targets i) ≤ P₂ (-1024))
  normalScale : let norm := selectedNorm f plane state targets i
    tinyRoute wide (read norm) = false →
      let inv := f.div one norm
      R64 (1/read norm) (read inv) ∧
        ∃ r, 0 ≤ r ∧ r^2 = read inv ∧ R64 r (read (f.sqrt inv))
  tinyScale : let norm := selectedNorm f plane state targets i
    tinyRoute wide (read norm) = true →
      let r := f.sqrt norm
      (∃ q, 0 ≤ q ∧ q^2 = read norm ∧ R64 q (read r)) ∧
        R64 (1/read r) (read (f.div one r))
  normRows : ∀ row ∈ selected state targets i, RoundedRow (realRow f plane read row.2)
  roundLane : ∀ row ∈ selected state targets i, ∀ a ∈ [row.2.1,row.2.2],
    let x := read (plane.promote a)
    let mult := f.mul (plane.promote a) (scaleAt f wide state plane targets i)
    let back := plane.promote (plane.store mult)
    let storedSquare := f.mul back back
    read mult = mul64 x ∧ R64 (x*read (scaleAt f wide state plane targets i)) (read mult) ∧
      (wide = false → R32 (read mult) (narrow32 (read mult))) ∧
      read back = stored wide narrow32 (read mult) ∧
      read storedSquare = square (read back) ∧
      R64 ((read back)^2) (read storedSquare) ∧ ZeroCompetitor ((read back)^2) (read storedSquare)
  roundAndDecodeWeight : ∀ row ∈ selected state targets i,
    let after := projectCell f plane wide state targets i row.2
    let a := plane.promote after.1
    let b := plane.promote after.2
    let u := read (f.mul a a)
    let v := read (f.mul b b)
    let total := read (contribution f plane after)
    total = plus u v ∧ R64 (u+v) total ∧
      finiteValue f read (contribution f plane after) ∧
      decoded f unit (contribution f plane after) (weight after)

-- Downstream only sees the state actually produced by this checked first
-- projection, and support is obtained from a member of the original input.
private theorem project_with_survivor (base : Ops G (State A) E)
    (f : Binary64) (plane : Plane A) (wide : Bool) (scratch : Nat) (err : Fault → E)
    (state : State A) (first replay : List Nat) (i : Nat)
    (read : Word → F) (unit : Rat) (weight : Cell A → Int)
    (mul64 narrow32 square : F → F) (plus : F → F → F)
    (trace : FirstProjectionTrace f plane wide state first i read unit weight mul64 narrow32 square plus)
    (unitPos : 0 < unit) (round : Int → Int) (add : CpuMultiTarget.Addition round)
    (nonneg : ∀ a, 0 ≤ weight a) (zeroWeight : weight (plane.zero,plane.zero) = 0)
    (same : ∀ t, t ∈ first ↔ t ∈ replay) :
    (represented base f plane wide scratch err).collapse state first i = .ok (projected f plane wide state first i) ∧
      ∃ p ∈ state, Measurement.pack p.1 first = i ∧ 0 < weight (projectCell f plane wide state first i p.2) := by
  obtain ⟨q,qPos,squareEq⟩ := trace.root
  obtain ⟨v,inWord,representedNorm⟩ := trace.normFinite
  have valuePos : 0 < v := by
    have h : 0 < (v : F) := by rw [← representedNorm,← squareEq]; positivity
    exact_mod_cast h
  have accepted : normRejected f (selectedNorm f plane state first i) = false := by
    simp [normRejected,inWord,not_le.mpr valuePos]
  have schedule := actual_source_scale f read wide (selectedNorm f plane state first i)
    trace.guard trace.normalScale trace.tinyScale
  have sameWeight row (hr : row ∈ selected state first i) :
      let after := projectCell f plane wide state first i row.2
      let a := plane.promote after.1
      let b := plane.promote after.2
      let u := read (f.mul a a)
      let z := read (f.mul b b)
      let total := read (contribution f plane after)
      total = plus u z ∧ R64 (u+z) total ∧ total = (unit : F)*(weight after : F) := by
    obtain ⟨eq,near,⟨r,value,readValue⟩,weightValue⟩ := trace.roundAndDecodeWeight row hr
    rw [decoded, value, Option.some.injEq] at weightValue
    refine ⟨eq,near,?_⟩
    rw [readValue,weightValue,Rat.cast_mul,Rat.cast_intCast]
  have positiveUnit : (0 : F) < (unit : F) := by exact_mod_cast unitPos
  obtain ⟨returned,survivor,_⟩ := accepted_project base f plane wide scratch err state first i read q
    (unit : F) weight mul64 narrow32 square plus accepted qPos squareEq trace.rawFinite trace.bound trace.mass
    schedule trace.normRows trace.roundLane sameWeight positiveUnit round add nonneg zeroWeight replay same
  exact ⟨returned,survivor⟩

def PlaneStorage (wide : Bool) : Type := if wide then Word else BitVec 32

/-- These are the two active CPU routes: f64 writes the same words,
    f32 promotes to f64 for arithmetic and narrows only at store. -/
def measuredPlane (wide : Bool) (widen : BitVec 32 → Word) (narrow : Word → BitVec 32) :
    Plane (PlaneStorage wide) :=
  match wide with
  | false => plane32 widen narrow
  | true => plane64

/-- Independent expected public sparse count law: count each pair of
    corresponding outcomes in request order, with the caller's first-draw
    picker. It does not mention stored output words or the second norm. -/
def RemeasuredCounts (ops : Ops G (State A) E) (prepare : List G) (first replay dest again : List Nat)
    (limbs shots : Nat) (seed : Cursor) (firstPick : Cursor → Nat) : Prop :=
  (run ops (CpuMultiTarget.circuit prepare first replay dest again) shots [] seed).map
      (List.map ActualHistogram.encodeRow) =
    .ok (ShotHistogram.aggregate
      (List.map (sourceKey 0 0)
        (CpuMultiTarget.keys (fun s => CpuMultiTarget.predictKey limbs dest again first replay (firstPick s)) shots seed)))

-- Source specific inputs keep the predictor and runtime observations
-- distinct. In particular no field gives the first-return state, a
-- survivor, the second outcome or collapse success as a complete result.
structure ReplayInput (base : Ops G (State A) E) (f : Binary64) (plane : Plane A)
    (wide : Bool) (scratch : Nat) (err : Fault → E)
    (round : Int → Int) (roundProduct : Rat → Int) (weight : Cell A → Int)
    (unitQ : Rat) (read : Word → F)
    (mul64 narrow32 square : F → F) (plus : F → F → F)
    (prepare : List G) (initial state : State A)
    (first replay firstDest replayDest : List Nat) (limbs shots : Nat) (seed : Cursor) : Prop where
  add : CpuMultiTarget.Addition round
  weightNonnegative : ∀ x, 0 ≤ weight x
  zeroWeight : weight (plane.zero,plane.zero) = 0
  unitPositive : 0 < unitQ
  same : ∀ t, t ∈ first ↔ t ∈ replay
  firstSupport : ∃ p ∈ state, 0 < weight p.2
  words : base.newWords = .ok (List.replicate limbs 0)
  allocate : base.newState = .ok initial
  gated : prepare.foldlM base.gate initial = .ok state
  selectFirst : CpuMultiTarget.Selects (represented base f plane wide scratch err)
    round weight roundProduct state first
  firstFP : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
    FirstProjectionTrace f plane wide state first i read unitQ weight mul64 narrow32 square plus
  width : replay.length < 64
  room : 2^replay.length ≤ scratch
  zero : f.decode (0#64) = some 0
  primitive : ∀ p, (∃ v, f.decode p = some v ∧ 0 < v) → SingleBinPrimitives f p
  replayBins : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
    ∀ j, j < 2^replay.length → LocalBinSteps f plane round weight unitQ
      (visits replay j (projected f plane wide state first i))
  writer : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
    let before := CpuMultiTarget.keyAfter (List.replicate limbs 0) firstDest i
    base.write (List.replicate limbs 0) firstDest i = .ok before ∧
      base.write before replayDest (CpuMultiTarget.reorder first i replay) =
        .ok (CpuMultiTarget.keyAfter before replayDest (CpuMultiTarget.reorder first i replay))
  publish :
    let firstPick := fun s =>
      (CpuMultiTarget.pick round roundProduct s (CpuMultiTarget.bins round weight first state)).getD 0
    let key := fun s => CpuMultiTarget.predictKey limbs firstDest replayDest first replay (firstPick s)
    (∀ prior s, prior.length < shots → (∀ k ∈ prior, ∃ old, k = key old) →
      base.commit (ShotHistogram.aggregate prior) (key s) = .ok ()) ∧
    base.validate (ShotHistogram.aggregate (CpuMultiTarget.keys key shots seed)) = .ok ()

theorem accepted_cpu_batch_from_decoded_projection (wide : Bool)
    (widen : BitVec 32 → Word) (narrow : Word → BitVec 32)
    (base : Ops G (State (PlaneStorage wide)) E) (f : Binary64) (scratch : Nat) (err : Fault → E)
    (round : Int → Int) (roundProduct : Rat → Int) (weight : Cell (PlaneStorage wide) → Int)
    (unit : Rat) (read : Word → F) (mul64 narrow32 square : F → F) (plus : F → F → F)
    (prepare : List G) (initial state : State (PlaneStorage wide))
    (first replay dest again : List Nat) (limbs shots : Nat) (seed : Cursor)
    (input : ReplayInput base f (measuredPlane wide widen narrow) wide scratch err round roundProduct
      weight unit read mul64 narrow32 square plus prepare initial state first replay dest again limbs shots seed)
    (replayMargin : ∀ i, 0 < CpuMultiTarget.binWeight round weight first i state →
      let plane := measuredPlane wide widen narrow
      ∃ terms last, ReplayNormMargin f round unit
        (ReplayNormRows f plane (projected f plane wide state first i) replay
          (CpuMultiTarget.reorder first i replay) terms) last) :
    RemeasuredCounts (represented base f (measuredPlane wide widen narrow) wide scratch err)
      prepare first replay dest again limbs shots seed
      (fun s => (CpuMultiTarget.pick round roundProduct s (CpuMultiTarget.bins round weight first state)).getD 0) := by
  let plane := measuredPlane wide widen narrow
  have firstProject (i : Nat) (good : 0 < CpuMultiTarget.binWeight round weight first i state) :=
    project_with_survivor base f plane wide scratch err state first replay i read unit weight
      mul64 narrow32 square plus (input.firstFP i good) input.unitPositive round input.add input.weightNonnegative
      input.zeroWeight input.same
  have secondSelection (i : Nat) (good : 0 < CpuMultiTarget.binWeight round weight first i state) :
      CpuMultiTarget.Selects (represented base f plane wide scratch err) round weight roundProduct
        (projected f plane wide state first i) replay := by
    obtain ⟨_,⟨p,member,matching,pos⟩⟩ := firstProject i good
    have lookup := CpuMultiTarget.replay_bin_positive round input.add weight input.weightNonnegative
      (plane.zero,plane.zero) input.zeroWeight (projectCell f plane wide state first i)
      first replay input.same state p.1 p.2 member pos
    rw [matching] at lookup
    exact replay_selector_from_local_bins base f plane wide scratch err
      (projected f plane wide state first i) replay (Measurement.pack p.1 replay)
      round roundProduct input.add weight input.weightNonnegative unit input.unitPositive
      input.width input.room (CpuMultiTarget.pack_fits p.1 replay) lookup input.zero
      (input.replayBins i good) input.primitive
  have secondCollapse (i : Nat) (good : 0 < CpuMultiTarget.binWeight round weight first i state) :
      ∃ result, (represented base f plane wide scratch err).collapse
        (projected f plane wide state first i) replay (CpuMultiTarget.reorder first i replay) = .ok result := by
    obtain ⟨coeffs,last,margin⟩ := replayMargin i good
    have accepted := replay_norm_accepted f plane round unit input.unitPositive input.zero
      _ replay _ coeffs last margin
    let kept := projected f plane wide state first i
    let chosen := CpuMultiTarget.reorder first i replay
    have bound := actual_collapse_map f plane wide kept replay chosen accepted
    refine ⟨CpuMultiTarget.collapse (plane.zero,plane.zero)
      (postCell f plane (sourceScale f wide (selectedNorm f plane kept replay chosen)))
      replay chosen kept,?_⟩
    simp only [kept,chosen] at bound
    simp [represented,bound,kept,chosen]
  exact CpuMultiTarget.public_from_bins (represented base f plane wide scratch err)
    round roundProduct weight input.add input.weightNonnegative (plane.zero,plane.zero)
    input.zeroWeight (projectCell f plane wide state first) prepare initial state
    first replay dest again input.same shots limbs seed input.firstSupport input.words input.allocate
    input.gated input.selectFirst firstProject secondSelection secondCollapse input.writer
    input.publish.1 input.publish.2

end FirstProjection
end CpuCollapseSurvivor
