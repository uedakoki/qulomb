import ActualCudaDenseBetween
import UnitaryProof

namespace CudaDenseBank

-- Passing the old scratch reference after the paired swap is well typed,
-- but then neither plane belongs to the just-executed dense gate.
def reached {A : Type} (active scratch : A) : A :=
  if ActualCudaDenseBetween.narrowUsesActive then active else scratch

theorem reached_current {A : Type} (active scratch : A) : reached active scratch = active := rfl
end CudaDenseBank
