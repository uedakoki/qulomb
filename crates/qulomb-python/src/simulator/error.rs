// Keep CoreError-to-PyErr translation canonical in the crate-level private
// error module while exposing it through the simulator bridge boundary.
pub(super) use crate::error::to_py_err;
