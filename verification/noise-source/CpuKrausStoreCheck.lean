import CpuKrausStoreJoin

open Aeneas Aeneas.Std Block.simulator.trajectory
open TrajectorySpec CpuKrausSelect CpuKrausComposition CpuKrausStoreJoin
open SelectedScale (Positive64 Nearest64)

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
local notation "P₂" => SelectedScale.p2
local notation "u" => P₂ (-53)
local notation "η" => P₂ (-1075)

-- Require the generated selected callback's typed result, not just the
-- presence of a lemma about an isolated fold or a multiplication.
example {E : Type} {qubits : Nat} (targets : Slice Usize)
    (targetIn : ∀ q ∈ targets.val, q.val < qubits)
    (targetUnique : targets.val.Nodup) (wordRoom : qubits < NoiseActualSplit.WordWidth)
    (ks : List (Matrix (2^qubits) F)) (before : OwnedKrausCallback.Frame (State (2^qubits) F))
    (j : Fin ks.length) (slot : Usize) (chosenSlot : slot.val = j.val)
    (preview : ∀ i : Fin ks.length, Preview F (act ks[i] before.live) (2^targets.val.length)
      (KrausAdmissionLayout.targetIndices targets) (KrausAdmissionLayout.place targets targetIn))
    (zero : F) (encode : F → F) (rowAdd : F → F → F) (rowProduct : Cell F → Cell F → Cell F)
    (coefficients : Fin ks.length → CpuKrausOrderedCommit.Frame F)
    (sameLive : liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
      zero encode rowAdd rowProduct (coefficients j) before.live = (preview j).eval)
    (finite : F → Bool) (bad : E) (valid : finite (preview j).stored = true)
    (as32 : Bool) (rootAt recipAt wide narrow : F → F)
    (square : F → F) (add : F → F → F) (q : F) (qNonneg : 0 ≤ q)
    (wideError : ∀ z, |z| ≤ 3 → |wide z-z| ≤ u*|z|+η)
    (narrowError : as32 → ∀ z, |z| ≤ 4 → |narrow z-z| ≤ P₂ (-24)*|z|+P₂ (-150))
    (widthBudget : (48*(((2^qubits : Nat) : F)+1))*u ≤ 1)
    (numeric : let p := preview j
      let rows := NativeCpuKrausWeight.terms (2^qubits) (2^targets.val.length)
        (KrausAdmissionLayout.targetIndices targets) (KrausAdmissionLayout.place targets targetIn)
        (NativeCpuKrausWeight.fromLeaf (fun i => p.leaf (p.stage.1 i)) p.budget)
      let terms := rows.map represented
      (∀ c ∈ rows, 0 ≤ c.stored) ∧
      (∀ c ∈ terms, p.unit*(c.radius : F) ≤ 3*(8*u*(p.unit*(Accumulation.exactTotal terms : F)))) ∧
      p.unit*(p.last : F) ≤ 8*u*(p.unit*(Accumulation.exactTotal terms : F)) ∧
      Positive64 p.stored ∧ q^2 = p.stored ∧
      Nearest64 q (rootAt p.stored) ∧ Nearest64 (1/rootAt p.stored) (recipAt (rootAt p.stored)))
    (localRows : let p := preview j
      ∀ i < 2^qubits,
        let (a,b) := p.stage.1 i
        p.unit*(p.leaf (a,b) : F) = leafValue as32 square add a b ∧
        0 ≤ square a ∧ 0 ≤ square b ∧
        |square a-a^2| ≤ u*a^2+η ∧ |square b-b^2| ≤ u*b^2+η ∧
        let raw := square a+square b
        |add (square a) (square b)-raw| ≤ |square a-raw| ∧
        |add (square a) (square b)-raw| ≤ |square b-raw|)
    (perform : core.ops.function.FnMut (OwnedKrausCallback.Frame (State (2^qubits) F))
      BranchVisit (core.result.Result F E))
    -- This equality is the still-open specialized native callback seam.
    (specialized :
      let rowAt := fun (live : State (2^qubits) F) (i : Fin ks.length) =>
        liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
          zero encode rowAdd rowProduct (coefficients i) live
      let apply := ownApply fun live scratch =>
        reapplyAt ks before.live preview rowAt id bad (scratchFrame scratch) live
      let norm := ownNormalize (normGuard (n := 2^qubits) finite bad rootAt recipAt
        (fun x s => if as32 then narrow (wide (x*s)) else wide (x*s)))
      perform.call_mut before (.Collapse slot) =
        .ok (OwnedKrausCallback.visit apply norm true before slot.val)) :
    let p := preview j
    let s := recipAt (rootAt p.stored)
    ∃ after : State (2^qubits) F,
      perform.call_mut before (.Collapse slot) = .ok (.Ok p.stored,⟨after,after⟩) ∧
      ∀ i,
        -- Independent local precision contract: binary64 product, then a
        -- binary32 conversion only on the f32 path.
        let wideRadius := 3*(2 : F)^(-53 : ℤ)+(2 : F)^(-1075 : ℤ)
        let r := if as32 then wideRadius + (2 : F)^(-24 : ℤ)*(3+wideRadius)+(2 : F)^(-150 : ℤ)
                 else wideRadius
        |(after i).1-(p.stage.1 i.val).1*s| ≤ r ∧
          |(after i).2-(p.stage.1 i.val).2*s| ≤ r := by
  have targetCount : targets.val.length ≤ qubits := by
    simpa using Fintype.card_le_of_injective (NoiseMachineReindex.orderedTargets targets targetIn)
      (NoiseMachineReindex.unique_orderedTargets targets targetIn targetUnique)
  have cover := KrausAdmissionLayout.admitted_visit_permutation targets targetIn wordRoom.le
    (targetCount.trans wordRoom.le) targetUnique
  let rowAt := fun (live : State (2^qubits) F) (i : Fin ks.length) =>
    liveRow (KrausAdmissionLayout.place targets targetIn) (2^targets.val.length)
      zero encode rowAdd rowProduct (coefficients i) live
  let p := preview j
  let after : State (2^qubits) F := fun i =>
    published as32 wide narrow (recipAt (rootAt p.stored)) (p.stage.1 i.val)
  obtain ⟨returned,bound⟩ := selected_commit ks before j preview rowAt sameLive cover
    finite bad valid as32 rootAt recipAt wide narrow square add q qNonneg wideError narrowError
    widthBudget numeric localRows
  refine ⟨after,?_,?_⟩
  · rw [specialized, chosenSlot, returned]
  · simpa only [returned,after,SelectedStore.castError,SelectedStore.mulError,SelectedScale.p2] using bound
