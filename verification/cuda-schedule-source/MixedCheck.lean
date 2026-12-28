import Mixed
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open CudaMixed CudaSchedule

-- Keeping the correct number of swaps does not establish which matrix was read.
example (ds : List Command) (fused : Bool) :
    sourceCommands fused ds = ds.map independent :=
  source_order fused ds

example (n : Nat) (d : Descriptor) (input : State) (out : Nat) (active : out < 2 ^ n) :
    genericKernel n d input out = some (out, exactRow d input out) :=
  generic_row n d input out active

example (d : Descriptor) (out col other : Nat) (unique : d.targets.Nodup)
    (j : Fin d.targets.length) (outside : other ∉ d.targets) :
    (NativeDensityCell.extractBits out d.targets).testBit j.val =
        out.testBit d.targets[j.val] ∧
    (NativeDensityCell.replaceBits out col d.targets).testBit d.targets[j.val] =
        col.testBit j.val ∧
    (NativeDensityCell.replaceBits out col d.targets).testBit other = out.testBit other :=
  descriptor_bits d out col other unique j outside

-- Require the published pair itself, not just successful ownership tags.
example (n : Nat) (check : Command → Except E Unit) (sync read : State → Except E Unit)
    (fused : Bool) (initial : Banks State) (commands : List Command) :
    sourceReturn n check sync read fused initial commands =
      (ideal (apply n check) initial.current commands).bind (fun final =>
        (sync final).bind (fun _ => (read final).map fun _ => final)) :=
  circuit_return n check sync read fused initial commands

example (n : Nat) (check : Command → Except E Unit) (sync read : State → Except E Unit)
    (fused : Bool) (initial : Banks State) (commands : List Command)
    (value : State) (first : E)
    (computed : ideal (apply n check) initial.current commands = .ok value)
    (failed : sync value = .error first) :
    sourceReturn n check sync read fused initial commands = .error first :=
  no_return_after_sync_error n check sync read fused initial commands value first computed failed

example (n : Nat) (check : Command → Except E Unit) (sync read : State → Except E Unit)
    (fused : Bool) (initial : Banks State) (commands : List Command)
    (value : State) (first : E)
    (computed : ideal (apply n check) initial.current commands = .ok value)
    (synced : sync value = .ok ()) (failed : read value = .error first) :
    sourceReturn n check sync read fused initial commands = .error first := by
  have same := circuit_return n check sync read fused initial commands
  rw [computed] at same
  change sourceReturn n check sync read fused initial commands =
    (sync value).bind (fun _ => (read value).map fun _ => value) at same
  rw [same, synced, failed]
  rfl

open Lean Elab Command in
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``scalar_row, ``generic_row, ``descriptor_bits, ``source_order, ``circuit_return, ``no_return_after_sync_error] do
    let extra := (← Lean.collectAxioms name).filter (fun a => !allowed.contains a)
    unless extra.isEmpty do throwError "unexpected CUDA mixed contract axiom: {name} {extra}"
  logInfo "CUDA mixed exact descriptors, signed rows, same result, and first failure checked"
