open DeviceAdmission

namespace CudaLifecycle

inductive Path where
  | direct | shared
  deriving DecidableEq

inductive Event where
  | issue (i : Nat) | fence | real | imag | result | detach
  deriving DecidableEq
