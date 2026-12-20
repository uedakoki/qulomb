//! Shared source-order traversal for CPU circuit and shot execution.

pub(super) fn try_gates<G, E>(
    gates: &[G],
    perform: &mut impl FnMut(&G) -> Result<(), E>,
) -> Result<(), E> {
    let mut index = 0;
    while index < gates.len() {
        perform(&gates[index])?;
        index += 1;
    }
    Ok(())
}
