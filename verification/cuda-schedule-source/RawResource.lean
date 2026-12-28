namespace CudaRawResource

inductive Fault (E : Type) where
  | reached (error : E)
  | sizeOverflow
  | page (requested limit : Nat)
  deriving DecidableEq, Repr

abbrev Planes (A : Type) := List A × List A

-- The component check covers each same-sized state/scratch plane. A generic
-- matrix uses two separate coefficient planes and two separate mask buffers.
-- All footprints remain in original gate order, not a total or a largest gate.
def unitary (arity : Nat) : List Nat :=
  if arity < 2 then []
  else
    let dim := 2 ^ arity
    let matrix := 4 * (dim * dim)
    let masks := 4 * arity
    [matrix, matrix, masks, masks]

-- ACTUAL_CUDA_RESOURCE

def checkedPage (maxWord cap : Nat) (members : List Nat) : Except (Fault E) Unit :=
  if members.any (fun bytes => bytes > maxWord) then .error .sizeOverflow
  else
    match members.find? (fun bytes => bytes > cap) with
    | none => .ok ()
    | some bytes => .error (.page bytes cap)

def walk (action : A → Except E Unit) : List A → Except E Unit
  | [] => .ok ()
  | member :: rest => (action member).bind fun _ => walk action rest

private theorem first (action : A → Except E Unit) (before after : List A)
    (member : A) (err : E) (ready : ∀ m ∈ before, action m = .ok ())
    (bad : action member = .error err) :
    walk action (before ++ member :: after) = .error err := by
  induction before with
  | nil => simp [walk, bad, Except.bind]
  | cons head rest ih =>
    have passed := ready head (List.mem_cons_self ..)
    simp [walk, passed, Except.bind,
      ih (fun m hm => ready m (List.mem_cons_of_mem _ hm))]

def deviceGate (arity : G → Option Nat) (maxWord cap : Nat) (gate : G) :
    Except (Fault E) Unit :=
  match arity gate with
  | none => .ok ()
  | some n => checkedPage maxWord cap (sourceUnitary n)

def admit (arity : G → Option Nat) (len maxWord cap : Nat) (gates : List G) :
    Except (Fault E) Unit := do
  checkedPage maxWord cap [sourceStateBytes len]
  walk (deviceGate arity maxWord cap) (sourceScan gates)

-- Consume the independent whole ordered-list contract. Even a successful
-- smaller prefix does not authorize allocating for a later unchecked gate.
theorem admission (arity : G → Option Nat) (len maxWord cap : Nat) (gates : List G) :
    (admit arity len maxWord cap gates : Except (Fault E) Unit) =
      (checkedPage maxWord cap [4 * len]).bind (fun _ =>
        walk (fun gate => checkedPage maxWord cap ((arity gate).toList.flatMap unitary)) gates) := by
  have sizes (n : Nat) : sourceUnitary n = unitary n := by
    simp only [sourceUnitary, unitary, Nat.mul_comm 4]
  have each (gate : G) :
      (deviceGate arity maxWord cap gate : Except (Fault E) Unit) =
        checkedPage maxWord cap ((arity gate).toList.flatMap unitary) := by
    cases h : arity gate <;> simp [deviceGate, checkedPage, h, sizes]
  have ordered : sourceScan gates = gates := by rfl
  have checks : (deviceGate arity maxWord cap : G → Except (Fault E) Unit) =
      (fun gate => checkedPage maxWord cap ((arity gate).toList.flatMap unitary)) :=
    funext each
  simp only [admit, sourceStateBytes, Nat.mul_comm 4, ordered, checks, Bind.bind]

-- Static planning/materialization and native input shape validation have
-- already run when the selected context is requested. The callbacks are the
-- reached Rust-visible outcomes, not a claim about arbitrary real allocators.
-- The existing CUDA dispatch/ownership contract supplies the returned banks.
structure Route (A G Context Handle E Public : Type) where
  prepare : Except (Fault E) (Nat × (Planes A × List G))
  context : Unit → Except (Fault E) Context
  page : Context → Except (Fault E) Nat
  upload : Context → Planes A → Except (Fault E) (Handle × Handle)
  scratch : Context → Nat → Except (Fault E) (Handle × Handle)
  dispatch : Context → List G → Bool → (Handle × Handle) → Option (Handle × Handle) →
    Except (Fault E) (Handle × Handle)
  fence : Context → (Handle × Handle) → Except (Fault E) Unit
  read : Context → Nat → (Handle × Handle) → Except (Fault E) (Planes A)
  reserve : Nat → Except (Fault E) Unit
  translate : Fault E → Public

def sourceExecution (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (maxWord : Nat) (fused : Bool) (request : Nat × (Planes A × List G)) :
    Except (Fault E) (Planes A) :=
  let (len, initial, gates) := request
  (r.context ()).bind fun ctx =>
    (r.page ctx).bind fun cap =>
      (admit arity len maxWord cap gates).bind fun _ =>
        (r.upload ctx initial).bind fun initialBuffers =>
          (if gates.any (fun g => (arity g).any (· ≥ 2)) then
            (r.scratch ctx len).map some else .ok none).bind fun scratch =>
              (r.dispatch ctx gates fused initialBuffers scratch).bind fun retained =>
                (r.fence ctx retained).bind fun _ => r.read ctx len retained

-- The public code/category are extracted from the existing bridge; the
-- payload is the original failed comparison, not a total or a retry.
abbrev PageView := String × String × (Nat × Nat)

def publicFault (translate : Fault E → Public) : Fault E → Public ⊕ PageView
  | .page requested limit =>
    let code := sourcePageCodes[2]?.getD ("", "")
    .inr (code.1, code.2, (requested, limit))
  | other => .inl (translate other)

def publicRaw (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (maxWord : Nat) (fused : Bool) : Except (Public ⊕ PageView) (List (A × A)) :=
  RawPublication.sourcePublish r.prepare (sourceExecution r arity maxWord fused)
    r.reserve 8 (publicFault r.translate)

-- Independent public contract: an occurrence in the original list fails
-- before state upload (irrespective of every callback after the comparison).
example (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (len maxWord cap : Nat) (fused : Bool) (ctx : Context) (initial : Planes A)
    (before after : List G) (bad : G) (err : Fault E)
    (prepared : r.prepare = .ok (len, initial, before ++ bad :: after))
    (opened : r.context () = .ok ctx) (page : r.page ctx = .ok cap)
    (stateOK : checkedPage maxWord cap [4 * len] = (.ok () : Except (Fault E) Unit))
    (ready : ∀ g ∈ before,
      checkedPage maxWord cap ((arity g).toList.flatMap unitary) =
        (.ok () : Except (Fault E) Unit))
    (failed : checkedPage maxWord cap ((arity bad).toList.flatMap unitary) = .error err) :
    publicRaw r arity maxWord fused = .error (publicFault r.translate err) := by
  have stopped : admit arity len maxWord cap (before ++ bad :: after) = .error err := by
    rw [admission, stateOK]
    exact first _ before after bad err ready failed
  simp only [publicRaw, RawPublication.sourcePublish, prepared, sourceExecution, opened, page,
    stopped, Except.bind]


-- The single component size check occurs before looking at any unitary.
example (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (len maxWord cap : Nat) (fused : Bool) (ctx : Context) (initial : Planes A)
    (gates : List G) (err : Fault E)
    (prepared : r.prepare = .ok (len, initial, gates))
    (opened : r.context () = .ok ctx) (page : r.page ctx = .ok cap)
    (rejected : checkedPage maxWord cap [4 * len] = .error err) :
    publicRaw r arity maxWord fused = .error (publicFault r.translate err) := by
  have stopped : admit arity len maxWord cap gates = .error err := by
    rw [admission, rejected]
    rfl
  simp only [publicRaw, RawPublication.sourcePublish, prepared, sourceExecution, opened, page,
    stopped, Except.bind]

-- No two device members are added for comparison to the reported page.
-- All metadata here fits an ordinary host word; no device allocation is made.
example : (admit id 16 65535 64 [some 2, none, some 3] : Except (Fault Unit) Unit) =
    .error (.page 256 64) := rfl

example : (admit id 16 65535 64 [some 2] : Except (Fault Unit) Unit) = .ok () := rfl

-- The boundary before device-page inquiry is observable when context
-- acquisition itself fails. It is neither an allocation nor a fallback.
example (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (maxWord : Nat) (fused : Bool) (request : Nat × (Planes A × List G)) (err : Fault E)
    (prepared : r.prepare = .ok request) (unavailable : r.context () = .error err) :
    publicRaw r arity maxWord fused = .error (publicFault r.translate err) := by
  rcases request with ⟨len, initial, gates⟩
  simp only [publicRaw, RawPublication.sourcePublish, prepared, sourceExecution,
    unavailable, Except.bind]

-- The active Rust read uses the real and imaginary handles in this order.
example : HostStateNumbers.sourceCudaPlanes = [false, true] := rfl

-- Reuse the audited packing and public error transport. Upload/launch/read
-- failure has no partial value; reserve failure cannot publish a wrapper.
example (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (maxWord : Nat) (fused : Bool) (request : Nat × (Planes A × List G))
    (prepared : r.prepare = .ok request) (error : Fault E) (re im : List A) :
    (sourceExecution r arity maxWord fused request = .error error →
      publicRaw r arity maxWord fused = .error (publicFault r.translate error)) ∧
    (sourceExecution r arity maxWord fused request = .ok (re, im) →
      (r.reserve (re.length * 8) = .error error →
        publicRaw r arity maxWord fused = .error (publicFault r.translate error)) ∧
      (r.reserve (re.length * 8) = .ok () →
        publicRaw r arity maxWord fused = .ok (re.zipWith Prod.mk im))) := by
  constructor
  · intro failed
    simp [publicRaw, RawPublication.sourcePublish, prepared, failed]
  · intro returned
    constructor <;> intro reserve
    · simp [publicRaw, RawPublication.sourcePublish, prepared, returned, reserve]
    · simp [publicRaw, RawPublication.sourcePublish, prepared, returned, reserve,
        HostStateNumbers.sourceAmp]

example (translate : Fault E → Public) (requested limit : Nat) :
    publicFault translate (.page requested limit) =
      .inr ("resource_limit_exceeded", "resource", (requested, limit)) := rfl

-- Same selected context, originally ordered descriptors and retained pair
-- feed sync/readback. Do not assume the fence succeeds or permit a later
-- successful read (or reserve) to hide its original error.
example (r : Route A G Context Handle E Public) (arity : G → Option Nat)
    (len maxWord cap : Nat) (fused : Bool) (gates : List G) (ctx : Context)
    (initial : Planes A) (uploaded retained : Handle × Handle)
    (scratch : Option (Handle × Handle)) (re im : List A)
    (prepared : r.prepare = .ok (len, initial, gates))
    (opened : r.context () = .ok ctx) (limit : r.page ctx = .ok cap)
    (fits : (checkedPage maxWord cap [4 * len]).bind (fun _ =>
        walk (fun g => checkedPage maxWord cap ((arity g).toList.flatMap unitary)) gates) =
      (.ok () : Except (Fault E) Unit))
    (uploadedOK : r.upload ctx initial = .ok uploaded)
    (scratchOK : (if gates.any (fun g => (arity g).any (· ≥ 2)) then
      (r.scratch ctx len).map some else .ok none) = .ok scratch)
    (launched : r.dispatch ctx gates fused uploaded scratch = .ok retained) (error : Fault E) :
    (r.fence ctx retained = .error error →
      publicRaw r arity maxWord fused = .error (publicFault r.translate error)) ∧
    (r.fence ctx retained = .ok () →
      (r.read ctx len retained = .error error →
        publicRaw r arity maxWord fused = .error (publicFault r.translate error)) ∧
      (r.read ctx len retained = .ok (re, im) → r.reserve (re.length * 8) = .ok () →
        publicRaw r arity maxWord fused = .ok (re.zipWith Prod.mk im))) := by
  have admitted : (admit arity len maxWord cap gates : Except (Fault E) Unit) = .ok () := by
    rw [admission]
    exact fits
  simp only [publicRaw, RawPublication.sourcePublish, prepared, sourceExecution, opened, limit,
    admitted, uploadedOK, scratchOK, launched, Except.bind]
  constructor
  · intro failed
    simp only [failed]
  · intro synced
    simp only [synced]
    constructor
    · intro failed
      simp only [failed]
    · intro observed reserved
      simp only [observed, reserved, HostStateNumbers.sourceAmp]

end CudaRawResource
