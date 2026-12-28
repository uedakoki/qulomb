// Host-only replay of fixed emitted MSL. It does not run a GPU or allocate a full state.
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>
#include <type_traits>
using std::fma;
struct uint3 {
    uint32_t x, y, z;
    uint32_t operator[](unsigned i) const { return i == 0 ? x : i == 1 ? y : z; }
};
struct Plane {
    std::map<uint64_t, float> cells;
    unsigned touches = 0;
    float *at(uint64_t index) { ++touches; return &cells.at(index); }
};

// GENERATED_KERNEL

using C = std::complex<float>;
struct Site { unsigned q; char label; };
using Index = std::remove_reference_t<decltype(info_st::scalars_usize[0])>;

static constexpr uint32_t NX = 65535;
constexpr float c = 0.8660254037844386f;
constexpr float s = 0.5f;
constexpr C I(0, 1);
static_assert(sizeof(Index) * 8 == ADDRESS_WIDTH);
static_assert(offsetof(info_st, scalars_f32) == 2*sizeof(Index));
static_assert(offsetof(info_st, scalars_u32) == 2*sizeof(Index) + 8);

void launch(Plane &re, Plane &im, info_st &args, uint64_t index) {
    KERNEL_ENTRY(&re, &im, &args, KERNEL_BUILTINS);
}

C local_phase(uint64_t from, const std::vector<Site> &word) {
    C phase = 1;
    for (auto site : word) {
        bool bit = (from >> site.q) % 2;
        if (site.label == 'Y') phase *= bit ? -I : I;
        if (site.label == 'Z' && bit) phase *= -1;
    }
    return phase;
}

void check_case(Index len, uint64_t own, uint64_t peer, const std::vector<Site> &word) {
    info_st info{};
    info.scalars_usize[0] = len;
    info.scalars_usize[1] = Index(word.size());
    info.scalars_f32[0] = c;
    info.scalars_f32[1] = s;
    uint64_t flip = 0, ys = 0, zs = 0;
    unsigned count = 0;
    for (auto site : word) {
        auto bit = uint64_t(1) << site.q;
        if (site.label != 'Z') flip |= bit;
        if (site.label == 'Y') { ys |= bit; ++count; }
        if (site.label == 'Z') zs |= bit;
    }
    uint64_t fields[] = {flip, ys, zs};
    for (unsigned i = 0; i < 3; ++i) {
        info.scalars_u32[2*i] = uint32_t(fields[i]);
        info.scalars_u32[2*i+1] = uint32_t(fields[i] >> 32);
    }
    info.scalars_u32[6] = count % 4;
    info.static_meta[0] = len;
    info.static_meta[1] = len;
    const C a(0.8f, 0.0f);
    const C b(0.0f, 0.6f);
    Plane re{{{own, a.real()}}};
    Plane im{{{own, a.imag()}}};
    if (peer != own) {
        re.cells.emplace(peer, b.real());
        im.cells.emplace(peer, b.imag());
    }
    // Outside the logical range and the non-owner must not even form a live pointer.
    launch(re, im, info, len);
    if (peer != own) launch(re, im, info, peer);
    assert(re.touches == 0 && im.touches == 0);
    launch(re, im, info, own);
    C expected = c*a - I*s*local_phase(peer, word)*(own == peer ? a : b);
    assert(std::abs(C(re.cells.at(own), im.cells.at(own)) - expected) < 2e-7f);
    if (peer != own) {
        expected = c*b - I*s*local_phase(own, word)*a;
        assert(std::abs(C(re.cells.at(peer), im.cells.at(peer)) - expected) < 2e-7f);
    }
    assert(re.touches == (own == peer ? 1u : 2u));
    assert(im.touches == re.touches);
}

int main() {
    check_case(8, 6, 3, {{2,'X'}, {0,'Y'}, {1,'Z'}});
    check_case(8, 6, 6, {{2,'Z'}, {0,'Z'}});
    check_case(8, 6, 3, {{2,'Y'}, {0,'Y'}});
    check_case(8, 6, 1, {{2,'Y'}, {1,'Y'}, {0,'Y'}});
#if ADDRESS_WIDTH == 64
    const uint64_t highZ = uint64_t(1) << 34;
    const uint64_t high = uint64_t(1) << 33;
    check_case(highZ*2, highZ|high, highZ|1, {{33,'X'}, {0,'Y'}, {34,'Z'}});
    check_case(highZ*2, highZ, highZ, {{34,'Z'}});
    check_case(highZ*2, high, 1, {{33,'Y'}, {0,'Y'}});
#endif
    std::printf("U%d actual MSL sparse trace with host UB sanitizer passed\n", ADDRESS_WIDTH);
}
