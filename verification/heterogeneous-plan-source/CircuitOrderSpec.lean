import Std

/-! Exact ordered circuit semantics. This law does not prescribe a
planner, fusion strategy, stored layout, floating-point or backend. -/
namespace CircuitOrderSpec

def execute (gate : S → G → S) : List G → S → S
  | [], initial => initial
  | next :: rest, initial => execute gate rest (gate initial next)

/-- The observer can use any context, including a later circuit or reading
    the amplitudes themselves. This is not equality after dropping phase. -/
def Refines (gate : S → G → S) (source : List G) (implementation : S → S)
    (observe : S → C → O) : Prop :=
  ∀ input context, observe (implementation input) context = observe (execute gate source input) context

theorem execute_fold (gate : S → G → S) (source : List G) (initial : S) :
    execute gate source initial = source.foldl gate initial := by
  induction source generalizing initial with
  | nil => rfl
  | cons command rest ih => exact ih (gate initial command)

theorem refines_of_state (gate : S → G → S) (source : List G) (implementation : S → S)
    (observe : S → C → O)
    (agrees : ∀ input, implementation input = source.foldl gate input) :
    Refines gate source implementation observe := by
  intro input context
  rw [agrees, execute_fold]

/-- A synchronous ordinary failure returns its typed error instead of the
    partial state. This is not a contract for panic or asynchronous failure. -/
def executeChecked (gate : S → G → Except E S) (source : List G) (initial : S) : Except E S :=
  source.foldlM gate initial

theorem checked_append (gate : S → G → Except E S) (left right : List G) (initial : S) :
    executeChecked gate (left ++ right) initial =
      (executeChecked gate left initial).bind (executeChecked gate right) := by
  simp only [executeChecked, List.foldlM_append] <;> rfl

theorem checked_first_error (gate : S → G → Except E S) (pref suffix : List G)
    (bad : G) (initial middle : S) (first : E)
    (passed : executeChecked gate pref initial = .ok middle)
    (failed : gate middle bad = .error first) :
    executeChecked gate (pref ++ bad :: suffix) initial = .error first := by
  rw [checked_append, passed]
  simp [executeChecked, Except.bind, failed, Bind.bind]

end CircuitOrderSpec
