namespace Distribution

-- A canonical inventory preserves multiplicity as well as membership.
def agrees {α : Type} [DecidableEq α] : List α → List α → Bool
  | [], [] => true
  | x :: xs, y :: ys => decide (x = y) && agrees xs ys
  | _, _ => false

theorem agrees_iff {α : Type} [DecidableEq α] (xs ys : List α) :
    agrees xs ys = true ↔ xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [agrees]
  | cons x xs ih => cases ys <;> simp [agrees, ih]

theorem missing {α : Type} [DecidableEq α] {xs ys : List α} {x : α}
    (required : x ∈ xs) (absent : x ∉ ys) : agrees xs ys = false := by
  cases h : agrees xs ys with
  | false => rfl
  | true => exact False.elim (absent ((agrees_iff xs ys).mp h ▸ required))

-- A candidate must join at the same build inputs, archive member and ABI.
-- The caller supplies revision, image and ABI identifiers. Their provenance
-- and the runtime's report of the imported extension are trusted inputs.
structure Evidence (Inputs Image ABI : Type) where
  requested : Inputs
  built : Inputs
  emitted : Image
  packaged : Image
  loaded : Image
  target : ABI
  tagged : ABI
  runtime : ABI

variable {Inputs Image ABI : Type}
def Joined (e : Evidence Inputs Image ABI) : Prop :=
  e.requested = e.built ∧ e.emitted = e.packaged ∧ e.packaged = e.loaded ∧
  e.target = e.tagged ∧ e.tagged = e.runtime

def joinCheck [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    (e : Evidence Inputs Image ABI) : Bool :=
  agrees [e.requested] [e.built] &&
  agrees [e.emitted, e.packaged] [e.packaged, e.loaded] &&
  agrees [e.target, e.tagged] [e.tagged, e.runtime]

theorem join_iff [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    (e : Evidence Inputs Image ABI) : joinCheck e = true ↔ Joined e := by
  simp [joinCheck, agrees_iff, Joined, and_assoc]

theorem foreign_image {e : Evidence Inputs Image ABI} (bad : e.emitted ≠ e.loaded) :
    ¬ Joined e := fun h => bad (h.2.1.trans h.2.2.1)

-- Each registered Qulomb entry needs its own implementation proof for the
-- emitted extension. The same request and typed outcome cross the boundary.
theorem candidate [DecidableEq Inputs] [DecidableEq Image] [DecidableEq ABI]
    {Entry Request Result Error : Type} [DecidableEq Entry] {required observed : List Entry}
    (e : Evidence Inputs Image ABI) (joined : joinCheck e = true)
    (covered : agrees required observed = true)
    (spec : Inputs → Entry → Request → Except Error Result → Prop)
    (call : Image → ABI → Entry → Request → Except Error Result)
    (implementation : ∀ k ∈ required, ∀ q, spec e.built k q (call e.emitted e.target k q))
    (k : Entry) (listed : k ∈ observed) (q : Request) :
    spec e.requested k q (call e.loaded e.runtime k q) := by
  obtain ⟨rev, pack, load, tag, abi⟩ := (join_iff e).mp joined
  rw [rev, ← load, ← pack, ← abi, ← tag]
  rw [← (agrees_iff _ _).mp covered] at listed
  exact implementation k listed q

-- A basis input is encoded by its unique unit coordinate, after checking every cell.
structure Request where
  width : Nat
  first : Nat
  next : Nat
  offset : Nat
  shots : Nat

-- Copy, replacement, retained child, re-entry, probability, full key and multiplicity.
def events (q : Request) (bits : Nat) : List Nat :=
  [bits, q.first, q.next, q.first, q.first, q.first, q.first * 2^q.offset, q.shots]

def matchesRun (e : Evidence String String String) (q : Request) (xs : List Nat) :=
  joinCheck e && decide (q.first < 2^q.width ∧ q.next < 2^q.width ∧ q.first ≠ q.next ∧
    0 < q.shots) && agrees (events q 32 ++ events q 64) xs

theorem run_iff (e : Evidence String String String) (q : Request) (xs : List Nat) :
    matchesRun e q xs = true ↔ Joined e ∧ q.first < 2^q.width ∧ q.next < 2^q.width ∧
      q.first ≠ q.next ∧ 0 < q.shots ∧ xs = events q 32 ++ events q 64 := by
  simp only [matchesRun, Bool.and_eq_true, join_iff, decide_eq_true_eq, agrees_iff, and_assoc]
  rw [show (events q 32 ++ events q 64 = xs) ↔ (xs = events q 32 ++ events q 64) from eq_comm]

-- No choice of the remaining observations can hide a child rebound to the next state.
theorem rebound (e : Evidence String String String) (q : Request) (tail : List Nat) :
    matchesRun e q (32 :: q.first :: q.next :: q.next :: tail) ≠ true := by
  intro h
  obtain ⟨_, _, _, distinct, _, rows⟩ := (run_iff _ _ _).mp h
  simp [events] at rows
  exact distinct rows.1.symm

end Distribution

-- Consume actual sorted rows without embedding a finite test set in the theorem.
def main (args : List String) : IO UInt32 := do
  if let "join" :: want :: built :: emitted :: packaged :: loaded :: target :: tagged ::
      runtime :: rest := args then
    let evidence : Distribution.Evidence String String String :=
      ⟨want, built, emitted, packaged, loaded, target, tagged, runtime⟩
    if let "run" :: data := rest then
      let some (w :: a :: b :: offset :: shots :: xs) := data.mapM String.toNat?
        | throw (IO.userError "invalid request")
      unless Distribution.matchesRun evidence ⟨w, a, b, offset, shots⟩ xs do
        IO.eprintln "candidate request mismatch"
        return 2
      return 0
    unless rest.isEmpty && Distribution.joinCheck evidence do
      IO.eprintln "candidate identity mismatch"
      return 2
    return 0
  let [expected, observed] := args | throw (IO.userError "expected two inventories")
  let xs ← IO.FS.lines expected
  let ys ← IO.FS.lines observed
  unless Distribution.agrees xs.toList ys.toList do
    throw (IO.userError "entry inventory mismatch")
  return 0
