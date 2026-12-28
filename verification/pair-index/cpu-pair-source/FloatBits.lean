module
public import Aeneas

/- The generated buffer accessors use these types but do not do arithmetic.
   Model only the transported IEEE payloads, not floating-point operations. -/
public abbrev F32 := BitVec 32
public abbrev F64 := BitVec 64
