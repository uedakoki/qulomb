-- Checked with the definitions of Pull, Event, Result, Base and run from
-- measurement-source/ConcurrentSampler.lean.
namespace QuriJobs
open ConcurrentSampler

structure Completed (C : Type) where
  counts : C

variable {S A E C : Type}

def submit (base : Base S A E C) : Base S A E (Completed C) := fun s req =>
  let (next, reply) := base s req
  (next, reply.map Completed.mk)

def readAll (r : Result S A E (Completed C)) : Result S A E C :=
  ⟨r.cursor, r.events, r.output.map (List.map Completed.counts)⟩

-- Read the same job arbitrarily often, even after further submissions.
theorem reread (j : Completed C) (s : S) (n : Nat) :
    (s, (List.replicate n j).map Completed.counts) =
      (s, List.replicate n j.counts) := by simp

-- This identity preserves events, error and cursor, as well as the list
-- of responses. In particular it specializes to DistributionSampler.submit.
theorem transparent (base : Base S A E C) (s : S) (batch : List (Pull A E)) :
    readAll (run (submit base) s batch) = run base s batch := by
  induction batch generalizing s with
  | nil => rfl
  | cons p tail ih =>
    cases p with
    | iterErr | unpackErr => rfl
    | item req =>
      simp only [run]
      cases h : base s req with
      | mk t reply =>
        cases reply with
        | error e => simp [submit, h, readAll, Except.map]
        | ok c =>
          simp only [← ih t]
          simp [submit, h, readAll, Except.map]
          cases (run (submit base) t tail).output <;> rfl

theorem completed_batch (base : Base S A E C) (start finish : S) (requests : List A)
    (values : List C) (seen : Seen base start requests finish values) :
    readAll (run (submit base) start (requests.map Pull.item)) =
      ⟨finish, pulls requests ++ [.pull], .ok values⟩ ∧ values.length = requests.length := by
  constructor
  · rw [transparent]
    simpa [run, Except.map] using arbitrary_suffix base start finish requests values seen []
  · induction seen with
    | nil => rfl
    | cons _ _ _ _ _ _ _ _ _ ih => simp [ih]

theorem failed_batch (base : Base S A E C) (start reached failed : S)
    (requests : List A) (values : List C) (seen : Seen base start requests reached values)
    (bad : A) (err : E) (stop : base reached bad = (failed, .error err))
    (tail : List (Pull A E)) :
    readAll (run (submit base) start (requests.map Pull.item ++ .item bad :: tail)) =
      ⟨failed, pulls requests ++ [.pull, .sample bad], .error err⟩ := by
  rw [transparent, arbitrary_suffix base start reached requests values seen]
  simp [run, stop, Except.map]

end QuriJobs
