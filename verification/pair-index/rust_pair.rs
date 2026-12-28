// SV-001: check the production additions against bit selection, not another sum.
#[path = "../../crates/qulomb-core/src/simulator/cpu/kernels/pair.rs"]
mod pair;

#[kani::proof]
fn pair_spec() {
    let n: u32 = kani::any();
    let q: u32 = kani::any();
    kani::assume(q < n && n < usize::BITS);
    let len = 1usize << n;
    let stride = 1usize << q;
    let i: usize = kani::any();
    kani::assume(i < len);

    // Every valid block and offset occurs for some basis index i.
    let base = i & !(2 * stride - 1);
    let offset = i & (stride - 1);
    let (low, high) = pair::indices(base, offset, stride);
    assert!(low == i & !stride);
    assert!(high == i | stride);
    assert!(low < len && high < len);
    kani::cover!(n == usize::BITS - 1 && q == n - 1 && i == len - 1);
}
