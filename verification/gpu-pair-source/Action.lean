
-- Each checked store must be the independently specified row-major matrix
-- action on the original pair, over exact arithmetic.  Rat models the
-- polynomial, not the IEEE754 result of each instruction.
theorem capturedActsAsMatrix (a b c d m0 m1 m2 m3 m4 m5 m6 m7 : Rat) :
    capturedRow0 a b c d m0 m1 m2 m3 m4 m5 m6 m7 = m0*a - m1*b + m2*c - m3*d ∧
    capturedRow1 a b c d m0 m1 m2 m3 m4 m5 m6 m7 = m0*b + m1*a + m2*d + m3*c ∧
    capturedRow2 a b c d m0 m1 m2 m3 m4 m5 m6 m7 = m4*a - m5*b + m6*c - m7*d ∧
    capturedRow3 a b c d m0 m1 m2 m3 m4 m5 m6 m7 = m4*b + m5*a + m6*d + m7*c := by
  unfold capturedRow0 capturedRow1 capturedRow2 capturedRow3
  grind

/-- info: 'capturedActsAsMatrix' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms capturedActsAsMatrix
