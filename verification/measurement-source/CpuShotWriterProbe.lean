import CpuMultiTarget

open CpuShotTrace CpuMultiTarget

-- Basis-state fixture only: X, M(q0,c64), X, M(q0,c0). A measurement
-- leaves its eigenstate unchanged. Only the value sent to the writer varies.
private def probe (send : Nat → Nat) (seed : Cursor) :=
  let first := 1 - 0
  let high := keyAfter [0,0] [64] (send first)
  let second := 1 - first
  let key := keyAfter high [0] (send second)
  (second, sourceAdvance (sourceAdvance seed), ShotHistogram.aggregate [positional key])

#eval (probe (writerInput false) 7, probe (writerInput true) 7)
example : probe (writerInput false) 7 = (0, sourceAdvance (sourceAdvance 7), [(2^64, 1)]) ∧
    probe (writerInput true) 7 = (0, sourceAdvance (sourceAdvance 7), [(2^64, 1)]) ∧
    probe (fun i => i ^^^ 1) 7 = (0, sourceAdvance (sourceAdvance 7), [(1, 1)]) := by decide
