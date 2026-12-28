namespace QuriVM
open ConcurrentSampler

-- The observation starts at the adapter boundary. No assumptions about
-- upstream batch preprocessing or the identity of a reused RNG are needed.
def callback (lower : S → Call A → S × Except E (Except E R) × Except E Unit)
    (route : String → A → Option A → Job A → Call A) (d : String) (p : A) :
    Base S (Option A × Job A) E R := fun s input =>
  let c := route d p input.1 input.2
  let response := lower s c
  (response.1, (finish c.managed response.2.1 response.2.2).2)

theorem public_calls (lower : S → Call A → S × Except E (Except E R) × Except E Unit)
    (d : String) (p : A) (s : S) (jobs : List (Pull (Option A × Job A) E)) :
    let actual := callback lower source d p
    Observables.Outcome (callback lower requested d p) s jobs
      (observe false actual actual s jobs) := by
  have same : @source A = @requested A := funext fun d => funext fun p =>
    funext fun n => funext fun j => routes d p n j
  rw [same]
  exact Observables.public_order false _ _ _ _

end QuriVM
