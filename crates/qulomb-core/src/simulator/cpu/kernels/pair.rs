// Shared by both CPU precisions.
pub(super) fn indices(base: usize, offset: usize, stride: usize) -> (usize, usize) {
    let low = base + offset;
    (low, low + stride)
}

// Layout operations used by both numeric precisions. Arithmetic stays in the
// caller; both input amplitudes are captured before either output is written.
pub(super) fn read<T: Copy>(re: &[T], im: &[T], low: usize, high: usize) -> [(T, T); 2] {
    [(re[low], im[low]), (re[high], im[high])]
}

pub(super) fn write<T: Copy>(
    re: &mut [T],
    im: &mut [T],
    low: usize,
    high: usize,
    [(low_re, low_im), (high_re, high_im)]: [(T, T); 2],
) {
    re[low] = low_re;
    im[low] = low_im;
    re[high] = high_re;
    im[high] = high_im;
}

// A statevector has equal-length buffers and its length is a multiple of 2*stride.
pub(super) fn apply<T: Copy>(
    re: &mut [T],
    im: &mut [T],
    stride: usize,
    transform: impl Fn([(T, T); 2]) -> [(T, T); 2],
) {
    let mut base = 0;
    while base < re.len() {
        let mut offset = 0;
        while offset < stride {
            let (low, high) = indices(base, offset, stride);
            let inputs = read(re, im, low, high);
            write(re, im, low, high, transform(inputs));
            offset += 1;
        }
        base += stride << 1;
    }
}
