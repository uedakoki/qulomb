import CudaSchedule
import NativeCudaMixed
import UnitaryProof

namespace CudaMixed
open CudaSchedule

abbrev State := Nat → Rat × Rat

/-- Already represented two coefficient planes in logical row-major order
    over the ordered target tuple. -/
structure Descriptor where
  targets : List Nat
  real : Nat → Rat
  imaginary : Nat → Rat

-- A direct launch or one target matrix from a fused run.
structure Single where
  target : Nat
  real : Nat → Rat
  imaginary : Nat → Rat

inductive Command where
  | scalar (d : Single)
  | generic (d : Descriptor)

def descriptor : Command → Descriptor
  | .scalar d => ⟨[d.target],d.real,d.imaginary⟩
  | .generic d => d

def firstGeneric (commands : List Command) : Option Descriptor :=
  commands.findSome? fun c => match c with
    | .generic d => some d
    | .scalar _ => none

def independent : Command → Dispatch Command
  | .scalar d => .inPlace (.scalar d)
  | .generic d => .outOfPlace (.generic d)

-- The descriptor is selected before reading its masks and both matrix planes.
def sourceCommands (fused : Bool) (commands : List Command) : List (Dispatch Command) :=
  commands.map fun
    | .scalar d => .inPlace (.scalar d)
    | .generic d =>
      .outOfPlace (.generic
        (if fused then NativeCudaMixed.fusedGeneric d
         else NativeCudaMixed.rawGeneric ((firstGeneric commands).getD d) d))

theorem source_order (fused : Bool) (commands : List Command) :
    sourceCommands fused commands = commands.map independent := by
  unfold sourceCommands
  congr 1
  funext c
  cases c <;> cases fused <;> rfl

def exactRow (d : Descriptor) (input : State) (out : Nat) : Rat × Rat :=
  let dim := 2 ^ d.targets.length
  let row := NativeDensityCell.extractBits out d.targets
  (List.range dim).foldl (fun (real, imaginary) col =>
    let k := row * dim + col
    let (ar, ai) := input (NativeDensityCell.replaceBits out col d.targets)
    let (mr, mi) := (d.real k, d.imaginary k)
    (real + (mr * ar - mi * ai), imaginary + (mr * ai + mi * ar))) (0, 0)

def genericKernel (n : Nat) (d : Descriptor) (input : State) (out : Nat) :
    Option (Nat × (Rat × Rat)) :=
  let (masks, real, imaginary) := NativeCudaMixed.packed d.targets d.real d.imaginary
  NativeUnitary.execute (2 ^ n) (2 ^ d.targets.length) out masks 0 (· + ·) (· - ·) (· * ·)
    (fun k => (real k, imaginary k)) input

-- Independent address law: local bit j is the j-th listed target, and
-- spectators do not change. This ties the reused indexing notation to
-- mathematical bit coordinates rather than taking its source as an oracle.
theorem descriptor_bits (d : Descriptor) (out col spectator : Nat)
    (unique : d.targets.Nodup) (j : Fin d.targets.length)
    (outside : spectator ∉ d.targets) :
    (NativeDensityCell.extractBits out d.targets).testBit j.val =
        out.testBit d.targets[j.val] ∧
    (NativeDensityCell.replaceBits out col d.targets).testBit d.targets[j.val] =
        col.testBit j.val ∧
    (NativeDensityCell.replaceBits out col d.targets).testBit spectator =
        out.testBit spectator :=
  ⟨GpuDensityLayout.source_pack_selected out d.targets j,
    GpuDensityLayout.source_replace_selected out col d.targets unique j,
    GpuDensityLayout.source_replace_other out col spectator d.targets outside⟩

private theorem fold_congr {A S : Type} (xs : List A) (init : S) (f g : S → A → S)
    (agrees : ∀ x, x ∈ xs → ∀ a, f a x = g a x) :
    xs.foldl f init = xs.foldl g init := by
  induction xs generalizing init with
  | nil => rfl
  | cons head tail ih =>
    simp only [List.foldl_cons]
    rw [agrees head (by simp)]
    exact ih _ fun x hx => agrees x (by simp [hx])

/-- Both signed components are from the selected descriptor and the same
    incoming pair. Reuse the generic placement and row identities. -/
theorem generic_row (n : Nat) (d : Descriptor) (input : State) (out : Nat)
    (active : out < 2 ^ n) :
    genericKernel n d input out = some (out, exactRow d input out) := by
  simp only [genericKernel, NativeCudaMixed.packed, NativeUnitary.execute, active, ↓reduceIte,
    Option.some.injEq, Prod.mk.injEq, true_and, exactRow]
  apply fold_congr
  intro col _ acc
  simp only [NativeUnitary.locations, UnitaryProof.packed, UnitaryProof.column_replacement]
  rcases acc with ⟨r, i⟩
  rfl

def pairAt (d : Single) (input : State) (out col : Nat) :=
  input (NativeDensityCell.replaceBits out col [d.target])

def scalarKernel (d : Single) (input : State) (out : Nat) :=
  NativeCudaMixed.scalar d.real d.imaginary (pairAt d input out 0)
    (pairAt d input out 1) (out.testBit d.target)

-- The two addresses are the low and high member of the same target pair.
theorem scalar_row (d : Single) (input : State) (out : Nat) :
    scalarKernel d input out = exactRow (descriptor (.scalar d)) input out := by
  have bit := GpuDensityLayout.source_pack_selected out [d.target] ⟨0,by simp⟩
  have small : NativeDensityCell.extractBits out [d.target] < 2 := by
    exact GpuDensityLayout.source_pack_in_range out [d.target]
  have row : NativeDensityCell.extractBits out [d.target] =
      if out.testBit d.target then 1 else 0 := by
    change (NativeDensityCell.extractBits out [d.target]).testBit 0 = out.testBit d.target at bit
    rw [← bit]
    generalize NativeDensityCell.extractBits out [d.target] = r at *
    have cases : r = 0 ∨ r = 1 := by omega
    rcases cases with rfl | rfl <;> decide
  simp only [scalarKernel, NativeCudaMixed.scalar, pairAt, exactRow, descriptor, row,
    List.length_singleton, Nat.pow_one, show List.range 2 = [0,1] by decide,
    List.foldl_cons, List.foldl_nil]
  cases out.testBit d.target <;>
    simp [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.zero_add]

def apply (n : Nat) (check : Command → Except E Unit) (input : State)
    (g : Command) : Except E State :=
  (check g).map fun _ out => if out < 2 ^ n then exactRow (descriptor g) input out else (0, 0)

def nativeApply (n : Nat) (check : Command → Except E Unit) (input : State)
    (g : Command) : Except E State :=
  (check g).map fun _ out => match g with
    | .scalar d => if out < 2 ^ n then scalarKernel d input out else (0, 0)
    | .generic d => ((genericKernel n d input out).map Prod.snd).getD (0, 0)

theorem native_matches (n : Nat) (check : Command → Except E Unit) :
    nativeApply n check = apply n check := by
  funext input g
  cases g with
  | scalar d => simp only [nativeApply, apply, scalar_row]
  | generic d =>
    unfold nativeApply apply
    congr 1
    funext _ out
    by_cases active : out < 2 ^ n
    · simp [generic_row n d input out active, descriptor, active]
    · simp [genericKernel, NativeUnitary.execute, active]

def sourceReturn (n : Nat) (check : Command → Except E Unit)
    (sync read : State → Except E Unit)
    (fused : Bool) (initial : Banks State) (commands : List Command) : Except E State := do
  let finished ← run (nativeApply n check) initial (sourceCommands fused commands)
  sync finished.current
  let result := NativeCudaMixed.returned finished.current finished.scratch
  read result
  pure result

/-- The returned modeled state is the same pair sent to synchronization and
    readback, or the first error. Real transport and numeric limits stay at
    those boundaries. No lowering-action agreement premise is used. -/
theorem circuit_return (n : Nat) (check : Command → Except E Unit)
    (sync read : State → Except E Unit)
    (fused : Bool) (initial : Banks State) (commands : List Command) :
    sourceReturn n check sync read fused initial commands = (do
      let finalState ← ideal (apply n check) initial.current commands
      sync finalState
      read finalState
      pure finalState) := by
  have ordered : (commands.map independent).map gateOf = commands := by
    induction commands with
    | nil => rfl
    | cons c rest ih => cases c <;> simp [independent, gateOf, ih]
  have terminalState := terminal (apply n check) initial (commands.map independent)
  rw [ordered] at terminalState
  simp only [sourceReturn, source_order, native_matches]
  cases outcome : run (apply n check) initial (commands.map independent) with
  | error e =>
    simp only [outcome, Except.map] at terminalState
    rw [← terminalState]
    rfl
  | ok finished =>
    simp only [outcome, Except.map] at terminalState
    rw [← terminalState]
    rfl

theorem no_return_after_sync_error (n : Nat) (check : Command → Except E Unit)
    (sync read : State → Except E Unit)
    (fused : Bool) (initial : Banks State) (commands : List Command)
    (value : State) (e : E)
    (computed : ideal (apply n check) initial.current commands = .ok value)
    (first : sync value = .error e) :
    sourceReturn n check sync read fused initial commands = .error e := by
  rw [circuit_return, computed]
  change (sync value).bind (fun _ => (read value).map fun _ => value) = .error e
  rw [first]
  rfl

end CudaMixed
