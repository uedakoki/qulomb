// Keep the first occurrence of each target in the planner's source order.
pub(super) fn remember(targets: &mut Vec<usize>, target: usize) {
    if !targets.contains(&target) {
        targets.push(target);
    }
}

// Stop at the first operation that cannot belong to the current contiguous run.
pub(super) fn span<T>(gates: &[T], mut index: usize, belongs: impl Fn(&T) -> bool) -> usize {
    while index < gates.len() && belongs(&gates[index]) {
        index += 1;
    }
    index
}

pub(super) fn collect<T, E>(
    mut operations: Vec<T>,
    len: usize,
    plan_next: impl Fn(usize) -> Result<(T, usize), E>,
) -> Result<Vec<T>, E> {
    let mut index = 0;
    while index < len {
        let (operation, next) = plan_next(index)?;
        operations.push(operation);
        index = next;
    }
    Ok(operations)
}
