namespace PreparedOwnership

/-- The opaque tokens denote object identity and a successfully prepared owner,
    not amplitudes or any NumPy/PyO3 memory addresses. -/
structure Slot where
  key : Option Nat := none
  handle : Option Nat := none
  deriving DecidableEq

def coherent (s : Slot) : Prop := s.key.isSome = s.handle.isSome

def detach (s : Slot) : Slot × Option Nat :=
  let (key, handle, released) := sourceDetach s.handle
  (⟨key, handle⟩, released)

inductive Action where
  | close (handle : Nat)
  | prepare (key : Nat)
  deriving DecidableEq

def closeActions (released : Option Nat) : List Action :=
  released.toList.map Action.close

/-- Conversion, preparing, and synchronization are separate external outcomes.
    No new handle is stored unless preparing succeeds. -/
def acquire (s : Slot) (key : Nat) (releaseOK : Bool)
    (newHandle : Option Nat) : Slot × List Action :=
  if sourceHit s.key s.handle.isSome key then (s, []) else
    let (empty, released) := detach s
    if released.isSome && !releaseOK then (empty, closeActions released) else
      (match newHandle with
        | none => empty
        | some h => ⟨some key, some h⟩,
       closeActions released ++ [.prepare key])

theorem same_identity_reuses (h : Nat) (key : Nat) (ok : Bool) (fresh : Option Nat) :
    acquire ⟨some key, some h⟩ key ok fresh = (⟨some key, some h⟩, []) := by
  simp [acquire, sourceHit]

theorem different_identity_replaces (h new key other : Nat) (ne : key ≠ other) :
    acquire ⟨some key, some h⟩ other true (some new) =
      (⟨some other, some new⟩, [.close h, .prepare other]) := by
  simp [acquire, sourceHit, ne, detach, sourceDetach, closeActions]

theorem failed_release_detaches (h key other : Nat) (ne : key ≠ other)
    (fresh : Option Nat) :
    acquire ⟨some key, some h⟩ other false fresh = (⟨none, none⟩, [.close h]) := by
  simp [acquire, sourceHit, ne, detach, sourceDetach, closeActions]

theorem failed_prepare_leaves_empty (s : Slot) (key : Nat)
    (miss : sourceHit s.key s.handle.isSome key = false) :
    acquire s key true none = (⟨none, none⟩, closeActions s.handle ++ [.prepare key]) := by
  simp [acquire, miss, detach, sourceDetach]

theorem detach_is_idempotent (s : Slot) :
    detach s = (⟨none, none⟩, s.handle) ∧
      detach (detach s).1 = (⟨none, none⟩, none) := by
  simp [detach, sourceDetach]

def stop (closed : Bool) (s : Slot) : Bool × Slot × List Action :=
  let (closedAfter, release) := sourceStop closed
  if release then
    let (empty, handle) := detach s
    (closedAfter, empty, closeActions handle)
  else (closedAfter, s, [])

theorem closed_owner_is_not_released_twice (s : Slot) :
    stop false s = (true, ⟨none, none⟩, closeActions s.handle) ∧
      stop true (stop false s).2.1 = (true, ⟨none, none⟩, []) := by
  simp [stop, sourceStop, detach, sourceDetach]

def finish (executionOK : Bool) (s : Slot) : Slot × List Action :=
  if sourceCleanup executionOK then
    let (empty, handle) := detach s
    (empty, closeActions handle)
  else (s, [])

theorem failed_execution_detaches (s : Slot) :
    finish false s = (⟨none, none⟩, closeActions s.handle) := by
  simp [finish, sourceCleanup, detach, sourceDetach]

theorem acquire_preserves_coherence (s : Slot) (key : Nat) (ok : Bool)
    (fresh : Option Nat) (input : coherent s) :
    coherent (acquire s key ok fresh).1 := by
  unfold acquire
  split
  · exact input
  · simp only [detach, sourceDetach]
    by_cases h : (s.handle.isSome && !ok) = true <;> cases fresh <;> simp [h, coherent]

def run (s : Slot) : List (Nat × Bool × Option Nat) → Slot
  | [] => s
  | (key, ok, fresh) :: rest => run (acquire s key ok fresh).1 rest

theorem coherent_trace (steps : List (Nat × Bool × Option Nat)) (s : Slot)
    (input : coherent s) : coherent (run s steps) := by
  induction steps generalizing s with
  | nil => exact input
  | cons step rest ih =>
    rcases step with ⟨key, ok, fresh⟩
    exact ih _ (acquire_preserves_coherence _ _ _ _ input)


/-- The owner borrows for a reduction. On a primary failure only the owner,
    not the borrowed helper, releases; a cleanup error cannot replace it. -/
def finishBorrowed (body : Except Err Value) (cleanup : Except Err Unit) (s : Slot) :
    Slot × List Action × Except Err Value :=
  match body with
  | .ok value => (s, [], .ok value)
  | .error error =>
    let (empty, actions) := finish false s
    (empty, actions, match cleanup with
      | .ok () | .error _ => .error error)

theorem successful_borrow_keeps_handle (s : Slot) (value : Value)
    (cleanup : Except Err Unit) :
    finishBorrowed (.ok value) cleanup s = (s, [], .ok value) := rfl

theorem failed_borrow_keeps_primary (s : Slot) (error : Err) (cleanup : Except Err Unit) :
    finishBorrowed (.error error) cleanup s =
      (⟨none, none⟩, closeActions s.handle, (.error error : Except Err Value)) := by
  cases cleanup <;> simp [finishBorrowed, failed_execution_detaches]

/-- A normal context exit reports a close failure. An exceptional exit
    keeps the body error; the release attempt is the same in both cases. -/
def contextExit (body : Except Err Unit) (close : Except Err Unit) : Except Err Unit :=
  match body with
  | .ok () => close
  | .error error => .error error

theorem context_exit_keeps_primary (error : Err) (close : Except Err Unit) :
    contextExit (.error error) close = .error error := rfl

theorem normal_context_exit_reports_close (close : Except Err Unit) :
    contextExit (.ok ()) close = close := rfl

#print axioms PreparedOwnership.coherent_trace
#print axioms PreparedOwnership.failed_release_detaches

end PreparedOwnership
