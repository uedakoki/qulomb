namespace MetalRawResource

inductive Role where
  | stateReal | stateImaginary | fusedScratchReal | fusedScratchImaginary
  | unitaryScratchReal | unitaryScratchImaginary | unitaryMatrixReal | unitaryMatrixImaginary
  | unitaryTargetMasksLow | unitaryTargetMasksHigh
  | diagonalDescriptors | diagonalPhaseReal | diagonalPhaseImaginary
  deriving DecidableEq, Repr

abbrev Member := Role × Nat

structure Sizes where
  plane : Nat
  fused : Bool
  unitary : Bool
  matrix : Nat
  target : Nat
  diagonal : Bool
  descriptor : Nat
  phase : Nat

-- Independent logical buffer requirements for explicit raw Metal.
def required (s : Sizes) : List Member :=
  [(.stateReal, s.plane), (.stateImaginary, s.plane)] ++
  (if s.fused then [(.fusedScratchReal, s.plane), (.fusedScratchImaginary, s.plane)] else []) ++
  (if s.unitary then [(.unitaryScratchReal, s.plane), (.unitaryScratchImaginary, s.plane),
    (.unitaryMatrixReal, s.matrix), (.unitaryMatrixImaginary, s.matrix),
    (.unitaryTargetMasksLow, s.target), (.unitaryTargetMasksHigh, s.target)] else []) ++
  (if s.diagonal then [(.diagonalDescriptors, s.descriptor), (.diagonalPhaseReal, s.phase),
    (.diagonalPhaseImaginary, s.phase)] else [])

inductive Reject where
  | invalidAlignment
  | alignmentOverflow
  | page (requested limit : Nat)
  deriving DecidableEq, Repr
end MetalRawResource

-- NATIVE_RESOURCE

namespace MetalRawResource
open NativeMetalRawResource

def check (maxWord alignment limit bytes : Nat) : Except Reject Unit :=
  if alignment = 0 then .error .invalidAlignment
  else
    let remainder := bytes % alignment
    let aligned := if remainder = 0 then bytes else bytes + (alignment - remainder)
    if aligned > maxWord then .error .alignmentOverflow
    else if exceedsPage aligned limit then .error (.page aligned limit)
    else .ok ()

def scan (visit : Member → Except Reject Unit) : List Member → Except Reject Unit
  | [] => .ok ()
  | head :: tail => (visit head).bind fun _ => scan visit tail

private theorem scan_first (visit : Member → Except Reject Unit) (before after : List Member)
    (bad : Member) (err : Reject) (prior : ∀ m ∈ before, visit m = .ok ())
    (failed : visit bad = .error err) :
    scan visit (before ++ bad :: after) = .error err := by
  induction before with
  | nil => simp [scan, failed, Except.bind]
  | cons head rest ih =>
    have ready := prior head (List.mem_cons_self ..)
    simp [scan, ready, Except.bind, ih (fun m hm => prior m (List.mem_cons_of_mem _ hm))]

private theorem scan_ok (visit : Member → Except Reject Unit) (members : List Member)
    (good : ∀ m ∈ members, visit m = .ok ()) : scan visit members = .ok () := by
  induction members with
  | nil => rfl
  | cons head rest ih =>
    simp [scan, good head (List.mem_cons_self ..), Except.bind,
      ih (fun m hm => good m (List.mem_cons_of_mem _ hm))]

def admit (s : Sizes) (maxWord alignment limit : Nat) : Except Reject Unit :=
  scan (fun m => check maxWord alignment limit m.2) (walk (members s))

theorem checked_member_order (s : Sizes) : walk (members s) = required s := by
  rfl

theorem first_bad_member (s : Sizes) (maxWord alignment limit : Nat)
    (before after : List Member) (bad : Member) (err : Reject)
    (order : required s = before ++ bad :: after)
    (prior : ∀ m ∈ before, check maxWord alignment limit m.2 = .ok ())
    (failed : check maxWord alignment limit bad.2 = .error err) :
    admit s maxWord alignment limit = .error err := by
  unfold admit
  rw [checked_member_order, order]
  exact scan_first _ _ _ _ _ prior failed

-- No premise comparing the simultaneous total or estimate to max_page_size.
theorem each_buffer_admitted (s : Sizes) (maxWord alignment limit : Nat)
    (fit : ∀ m ∈ required s, check maxWord alignment limit m.2 = .ok ()) :
    admit s maxWord alignment limit = .ok () := by
  unfold admit
  rw [checked_member_order]
  exact scan_ok _ _ fit

abbrev Planes (A : Type) := List A × List A

def publicRaw {A E F : Type} (before : Except E Sizes) (maxWord alignment limit : Nat)
    (resourceError : Reject → E) (sameMetal : Sizes → Except E (Planes A))
    (reserve : Nat → Except E Unit) (translate : E → F) : Except F (List (A × A)) :=
  RawPublication.sourcePublish
    (before.bind fun s => (Except.mapError resourceError (admit s maxWord alignment limit)).map
      (fun _ => s))
    sameMetal reserve complexWidth translate

-- A rejected member cannot enter materialization/dispatch or host reserve.
theorem no_publication_after_reject {A E F : Type} (s : Sizes) (maxWord alignment limit : Nat)
    (resourceError : Reject → E) (sameMetal : Sizes → Except E (Planes A))
    (reserve : Nat → Except E Unit) (translate : E → F) (err : Reject)
    (failed : admit s maxWord alignment limit = .error err) :
    publicRaw (.ok s) maxWord alignment limit resourceError sameMetal reserve translate =
      .error (translate (resourceError err)) := by
  simp [publicRaw, failed, Except.bind, Except.map, Except.mapError, RawPublication.sourcePublish]

theorem public_first_failure {A E F : Type} (s : Sizes) (maxWord alignment limit : Nat)
    (resourceError : Reject → E) (sameMetal : Sizes → Except E (Planes A))
    (reserve : Nat → Except E Unit) (translate : E → F) (err : E) (re im : List A)
    (admitted : admit s maxWord alignment limit = .ok ()) :
    publicRaw (.error err) maxWord alignment limit resourceError sameMetal reserve translate =
      .error (translate err) ∧
    (sameMetal s = .error err →
      publicRaw (.ok s) maxWord alignment limit resourceError sameMetal reserve translate =
        .error (translate err)) ∧
    (sameMetal s = .ok (re, im) → reserve (re.length * 8) = .error err →
      publicRaw (.ok s) maxWord alignment limit resourceError sameMetal reserve translate =
        .error (translate err)) := by
  simp only [publicRaw, admitted, complexWidth, Except.bind, Except.map, Except.mapError,
    RawPublication.sourcePublish, true_and]
  exact ⟨fun failed => by rw [failed], fun returned failed => by simp [returned, failed]⟩

-- Logical phase totals after accepted checked arithmetic, not hardware memory.
theorem logical_live_bytes (s : Sizes) (planHost : Nat) :
    phases planHost s = (2 * s.plane + planHost + ((required s).map Prod.snd).sum,
      2 * s.plane + 2 * s.plane + 2 * s.plane) := by
  rfl

theorem matching_planes {A E F : Type} (s : Sizes) (maxWord alignment limit : Nat)
    (resourceError : Reject → E) (sameMetal : Sizes → Except E (Planes A))
    (reserve : Nat → Except E Unit) (translate : E → F) (re im : List A)
    (admitted : admit s maxWord alignment limit = .ok ())
    (returned : sameMetal s = .ok (re, im)) (space : reserve (re.length * 8) = .ok ()) :
    publicRaw (.ok s) maxWord alignment limit resourceError sameMetal reserve translate =
      .ok (re.zipWith Prod.mk im) := by
  simp [publicRaw, admitted, returned, space, complexWidth, Except.bind, Except.map,
    Except.mapError, RawPublication.sourcePublish, HostStateNumbers.sourceAmp]

-- Require the public success theorem at the original ordered-plane type,
-- independently of how publicRaw builds or rewrites its return value.
example {A E F : Type} (s : Sizes) (maxWord alignment limit : Nat)
    (resourceError : Reject → E) (sameMetal : Sizes → Except E (Planes A))
    (reserve : Nat → Except E Unit) (translate : E → F) (re im : List A)
    (admitted : admit s maxWord alignment limit = .ok ())
    (returned : sameMetal s = .ok (re, im)) (space : reserve (re.length * 8) = .ok ()) :
    publicRaw (.ok s) maxWord alignment limit resourceError sameMetal reserve translate =
      .ok (re.zipWith Prod.mk im) :=
  matching_planes s maxWord alignment limit resourceError sameMetal reserve translate
    re im admitted returned space

-- Both state planes fit exactly, but a later unitary coefficient does not.
example : (match admit ⟨32, true, true, 256, 32, false, 0, 0⟩ 4096 16 32 with
  | .error (.page 256 32) => true
  | _ => false) = true := by decide

-- Two separate allocations may each meet the page limit even when their sum
-- is larger. The public admission test is not a total budget.
example : (match admit ⟨32, false, false, 0, 0, false, 0, 0⟩ 4096 16 32 with
  | .ok () => true
  | _ => false) = true := by decide

end MetalRawResource
