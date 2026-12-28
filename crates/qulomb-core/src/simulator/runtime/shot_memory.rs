//! Instantaneous headroom for a shot batch, separate from the per-buffer limit.

use std::panic::{catch_unwind, AssertUnwindSafe};

use cubecl::{prelude::Client, MemoryPoolReport, MemoryScope, MemoryUsage};

use crate::error::CoreError;

/// A missing measurement permits only the caller's single-shot fallback.
/// A measured zero instead means there is no headroom.
pub(super) fn available_bytes(client: &Client) -> Result<Option<usize>, CoreError> {
    let Some(capacity) = client.properties().memory.max_memory() else {
        return Ok(None);
    };
    let report = catch_unwind(AssertUnwindSafe(|| {
        client.memory_report(MemoryScope::CurrentStream)
    }))
    .map_err(|_| CoreError::BackendExecutionFailed("shot memory report failed".to_owned()))?;
    let free = native_free_bytes(client)?;
    Ok(free.map(|bytes| {
        let pools = report
            .streams
            .iter()
            .flat_map(|stream| &stream.pools.dynamic);
        let budget = headroom(capacity, bytes, &report.usage(), pools);
        usize::try_from(budget).unwrap_or(usize::MAX)
    }))
}

fn native_free_bytes(client: &Client) -> Result<Option<u64>, CoreError> {
    match client.name() {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        "cuda" => super::cuda::shot_memory::free_bytes(client),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        "metal" => Ok(unified_free_bytes()),
        _ => Ok(None),
    }
}

fn live_bytes(usage: &MemoryUsage) -> u64 {
    usage.bytes_in_use.saturating_add(usage.bytes_padding)
}

fn headroom<'a>(
    capacity: u64,
    free: u64,
    usage: &MemoryUsage,
    pools: impl Iterator<Item = &'a MemoryPoolReport>,
) -> u64 {
    // Native free memory already excludes the allocator's pages. Give credit
    // only for idle dynamic storage on the stream that will run the batch.
    let reusable = pools
        .filter(|pool| pool.pages_unmapped == 0)
        .map(|pool| {
            pool.usage
                .bytes_reserved
                .saturating_sub(live_bytes(&pool.usage))
        })
        .fold(0u64, u64::saturating_add);
    let remaining = capacity.saturating_sub(live_bytes(usage));
    remaining.min(free.saturating_add(reusable))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn unified_free_bytes() -> Option<u64> {
    use std::{mem::MaybeUninit, sync::OnceLock};

    // Retain one host send right for the process, not one per request.
    static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
    #[allow(deprecated)]
    // SAFETY: mach_host_self takes no arguments and returns the caller's host port.
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let mut stats = MaybeUninit::<libc::vm_statistics64>::uninit();
    // SAFETY: the flavor, storage type and count all describe vm_statistics64.
    let result = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            &mut count,
        )
    };
    if result != libc::KERN_SUCCESS || count != libc::HOST_VM_INFO64_COUNT {
        return None;
    }
    // SAFETY: the host returned the full requested structure.
    let stats = unsafe { stats.assume_init() };
    // SAFETY: _SC_PAGESIZE is a supported sysconf selector with no pointer arguments.
    let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    // Estimate reclaimable cache conservatively. Speculative pages already
    // occur in free_count. Do not count all inactive anonymous pages as free.
    let cache = stats
        .external_page_count
        .saturating_sub(stats.speculative_count);
    let pages = u64::from(stats.free_count) + u64::from(stats.inactive_count.min(cache));
    pages.checked_mul(page_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::MemoryPoolKind;

    fn pool(used: u64, padding: u64, reserved: u64) -> MemoryPoolReport {
        MemoryPoolReport {
            kind: MemoryPoolKind::Direct,
            usage: MemoryUsage {
                number_allocs: u64::from(used > 0),
                bytes_in_use: used,
                bytes_padding: padding,
                bytes_reserved: reserved,
            },
            pages: 1,
            pages_peak: 1,
            pages_unmapped: 0,
            largest_alloc: used,
        }
    }

    #[test]
    fn native_free_and_reusable_pages_are_each_counted_once() {
        let mut dynamic = pool(60, 4, 64);
        let usage = dynamic.usage.clone();
        assert_eq!(headroom(256, 100, &usage, [&dynamic].into_iter()), 100);
        dynamic.usage.bytes_reserved = 128;
        let estimate = |capacity, free| headroom(capacity, free, &usage, [&dynamic].into_iter());
        assert_eq!(estimate(256, 36), 100);
        assert_eq!(estimate(128, 36), 64);
        assert_eq!(estimate(32, 36), 0);
        assert_eq!(estimate(256, u64::MAX), 192);
        dynamic.pages_unmapped = 1;
        assert_eq!(headroom(256, 36, &usage, [&dynamic].into_iter()), 36);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn macos_reports_a_live_unified_memory_snapshot() {
        assert!(unified_free_bytes().is_some());
    }
}
