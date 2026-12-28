import Std
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace VulkanAdmission

-- Only the metadata observed by wgpu is modeled. Physical device identity,
-- enumeration completeness and later device/queue operations are external.
structure Adapter where
  isVulkan : Bool
  name : String

inductive Failure where
  | unavailable

def finish : Option Adapter → Except Failure Adapter
  | none => .error .unavailable
  | some adapter => .ok adapter

def select (requested : String) (adapters : List Adapter) : Except Failure Adapter :=
  finish (adapters.find? (fun a => a.isVulkan && a.name == requested))

theorem selected_identity (requested : String) (adapters : List Adapter) (a : Adapter)
    (h : select requested adapters = .ok a) :
    a ∈ adapters ∧ a.isVulkan = true ∧ a.name = requested := by
  unfold select at h
  cases hf : adapters.find? (fun a => a.isVulkan && a.name == requested) with
  | none => simp [hf, finish] at h
  | some found =>
    simp [hf, finish] at h
    subst a
    have foundMatches := List.find?_some hf
    simp only [Bool.and_eq_true, beq_iff_eq] at foundMatches
    exact ⟨List.mem_of_find?_eq_some hf, foundMatches⟩

theorem unavailable_iff_no_exact_match (requested : String) (adapters : List Adapter) :
    select requested adapters = .error .unavailable ↔
      ∀ a ∈ adapters, ¬(a.isVulkan = true ∧ a.name = requested) := by
  unfold select
  cases hf : adapters.find? (fun a => a.isVulkan && a.name == requested) with
  | none =>
    simpa only [finish, true_iff, Bool.and_eq_true, beq_iff_eq] using
      (List.find?_eq_none.mp hf)
  | some found =>
    have foundMatches := List.find?_some hf
    simp only [Bool.and_eq_true, beq_iff_eq] at foundMatches
    simp only [finish, reduceCtorEq, false_iff]
    exact fun empty => empty found (List.mem_of_find?_eq_some hf) foundMatches

end VulkanAdmission
