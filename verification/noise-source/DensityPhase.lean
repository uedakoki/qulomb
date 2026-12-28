import NativeDensityCell
import GpuDensityObservable

namespace DensityPhase
open NativeDensityCell GpuDensityObservable

-- |+><+| followed by K = diag(1,i). The right imaginary sign is
-- invisible to the real diagonal but changes the Pauli-Y expectation.
def cell (i : Nat) : C :=
  let k : Nat → C := fun j => if j = 0 then (1,0) else if j = 3 then (0,1) else (0,0)
  ((effects 2 2 1 i [0] 0 (·+·) (·-·) (·*·) (fun _ => (1/2,0)) k).map Prod.snd).getD (0,0)

def y := exactReduce 1 fun j => realProduct (if j = 0 then (0,1) else (0,-1)) (cell (2*j+(1-j)))

theorem same_diagonal : [(cell 0).1, (cell 3).1] = [1/2,1/2] := by decide +kernel

#eval y
theorem phase_observed : y = 1 := by decide +kernel
end DensityPhase
