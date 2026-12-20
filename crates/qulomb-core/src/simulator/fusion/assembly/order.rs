// Compose a stable subsequence. The operation is later * earlier.
pub(super) fn compose_target<G, M: Copy>(
    gates: &[G],
    target: usize,
    gate_matrix: &impl Fn(&G) -> Option<(usize, M)>,
    multiply: impl Fn(M, M) -> M,
) -> Result<Option<M>, ()> {
    let mut index = 0;
    let mut invalid = false;
    let mut composed = None;
    while index < gates.len() && !invalid {
        match gate_matrix(&gates[index]) {
            Some((gate_target, matrix)) if gate_target == target => {
                composed = Some(match composed {
                    Some(previous) => multiply(matrix, previous),
                    None => matrix,
                });
            }
            Some(_) => {}
            None => invalid = true,
        }
        index += 1;
    }
    if invalid {
        Err(())
    } else {
        Ok(composed)
    }
}
