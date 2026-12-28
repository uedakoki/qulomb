"""Compile and run a host shim for the four actual U64 MSL kernels.

The shim replaces shader-only decorations, vector builtins and reference
bitcasts. It does not rewrite arithmetic, pointer indexes, or branch logic.
"""

import re
import subprocess
import sys
from pathlib import Path

ORDER = {
    "wide-prob": (4, 5),
    "wide-tile": (2, 4),
    "wide-level": (1, 6),
    "wide-select": (6, 6),
}


def _stage(path: Path, stage_name: str, buffers: int, scalars: int) -> str:
    text = path.read_text()
    func = re.search(r"\[\[kernel\]\] void (\w+)\(([^\n]+)\) \{", text)
    if not func:
        raise ValueError(f"{path.name}: missing shader entry")
    name, signature = func.groups()
    pattern = r"\[\[buffer\((\d+)\)\]\]"
    if re.findall(pattern, signature) != [str(i) for i in range(buffers)]:
        raise ValueError(f"{path.name}: buffer order")
    if not re.search(rf"uint64_t scalars_usize\[{scalars}\];", text):
        raise ValueError(f"{path.name}: required U64 scalar ABI")
    if bool(re.search(r"uint32_t scalars_u32\[4\]", text)) != (stage_name == "wide-select"):
        raise ValueError(f"{path.name}: low/high/shot/ordinal scalar ABI")
    roles = re.findall(
        r"\[\[(threadgroup_position_in_grid|threadgroups_per_grid|thread_index_in_threadgroup)\]\]",
        signature,
    )
    if len(set(roles)) != 3:
        raise ValueError(f"{path.name}: shader builtin order")
    calls = {
        "threadgroup_position_in_grid": "uint3{i / 32, 0, 0}",
        "threadgroups_per_grid": "uint3{(work + 31) / 32, 1, 1}",
        "thread_index_in_threadgroup": "uint32_t(i % 32)",
    }
    if not re.search(r"uint64_t const v\d+ = 32;\nuint64_t const v\d+ = v\d+ \* v\d+;", text):
        raise ValueError(f"{path.name}: wrapper is only for measured cube width 32")
    text = re.sub(
        r"^(?:#include <metal_stdlib>|using namespace metal;|typedef [^;]+;)\s*$",
        "",
        text,
        flags=re.MULTILINE,
    )
    if stage_name == "wide-select":
        # Supply either a contiguous buffer or an indexed virtual one, without
        # altering any selector instructions/index expressions.
        for scalar, attr in (("float", 0), ("uint32_t", 1)):
            pattern = rf"device {scalar} const\* const (v\d+) \[\[buffer\({attr}\)\]\]"
            text, count = re.subn(pattern, rf"ReadBuffer<{scalar}> const \1", text)
            if count != 1:
                raise ValueError(f"{path.name}: virtual buffer {attr} shape")
    text = re.sub(r"\[\[[^\]]+\]\]", "", text)
    text = text.replace("constant info_st&", "const info_st&")
    text = re.sub(r"\b(?:thread|device|constant) ", "", text)
    text = re.sub(
        r"reinterpret_cast<const uint32_t&>\((v\d+)\)", r"std::bit_cast<uint32_t>(\1)", text
    )
    return (
        f"namespace {stage_name.replace('-', '_')} {{\n{text}\n"
        "template<class... A> void run(uint64_t work, A... args) {\n"
        "for (uint64_t i=0;i<((work+31)/32)*32;++i) {\n"
        f"{name}(args..., {', '.join(calls[role] for role in roles)});\n"
        "}\n}\n}\n"
    )


HARNESS = r"""
static uint32_t unmix32(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x43021123u;
    x = (x ^ (x >> 15) ^ (x >> 30)) * 0x1d69e2a5u;
    return x ^ (x >> 16);
}
static uint64_t inverse(uint64_t y, uint32_t shot, uint32_t ordinal) {
    const auto hi=uint32_t(y>>32), lo=uint32_t(y);
    const auto seed_hi=unmix32(lo)^0x77696465u^hi^ordinal;
    const auto r3=unmix32(hi)^0x85ebca6bu^ordinal;
    const auto r2=unmix32(r3)^0x9e3779b9u^shot;
    const auto r1=unmix32(r2)^0x63d835a9u^seed_hi;
    const auto seed_lo=unmix32(r1)^0xa511e9b3u;
    return (uint64_t(seed_hi)<<32)|seed_lo;
}
int main() {
    {
        // Non-monotone logical order and padding. Independent full-domain oracle.
        std::array<float,40> re{},im{};
        for (unsigned row=0; row<2; ++row) for (unsigned i=0;i<16;++i) {
            re[row*20+i] = float(int((i*3+row)%13)-7)/8.0f;
            im[row*20+i] = float(int((i*2+row)%7)-3)/16.0f;
        }
        std::array<uint32_t,2> targets{3,1};
        std::array<float,10> p{}; p[8]=89; p[9]=97;
        wide_prob::info_st info{{2,20,16,2,4},{}};
        wide_prob::run(8,re.data(),im.data(),p.data(),targets.data(),&info);
        for (unsigned row=0; row<2; ++row) for (unsigned b=0;b<4;++b) {
            float expected=0;
            for(unsigned i=0;i<16;++i) if ((((i>>3)&1)|(((i>>1)&1)<<1))==b) {
                expected=std::fma(re[row*20+i],re[row*20+i],expected);
                expected=std::fma(im[row*20+i],im[row*20+i],expected);
            }
            assert(p[row*4+b]==expected);
        }
        assert(p[8]==89&&p[9]==97);
    }
    constexpr unsigned rows=4, n=8192, blocks=2, per_row=3, ordinal=7, shot0=31;
    {
        // Two exactly 2^127 integer weights cross the 32-bit limb boundary.
        // Row 0 crosses within a leaf; row 1 crosses when combining leaves.
        std::array<float,2*n> carry_bins{};
        carry_bins[0]=carry_bins[1]=carry_bins[n]=carry_bins[n+4096]=0x1p-22f;
        std::array<uint32_t,2*per_row*12> carry_tree{};
        wide_tile::info_st ti{{2,n,per_row,blocks},{}};
        wide_tile::run(2*blocks,carry_bins.data(),carry_tree.data(),&ti);
        assert(carry_tree[3]==0 && carry_tree[4]==1);
        assert(carry_tree[36+3]==0x80000000u && carry_tree[48+3]==0x80000000u);
        wide_level::info_st pi{{2,per_row,0,blocks,blocks,1},{}};
        wide_level::run(2,carry_tree.data(),&pi);
        assert(carry_tree[24+4]==1 && carry_tree[60+3]==0 && carry_tree[60+4]==1);
        std::fill(carry_bins.begin(),carry_bins.end(),0.f);
        carry_bins[0]=std::bit_cast<float>(uint32_t(1));
        carry_bins[1]=-0.0f;
        carry_bins[4096]=std::bit_cast<float>(0x7f7fffffu);
        wide_tile::run(2*blocks,carry_bins.data(),carry_tree.data(),&ti);
        assert(carry_tree[0]==1 && carry_tree[11]==0);
        assert(carry_tree[12+7]==0xe0000000u && carry_tree[12+8]==0x001fffffu);
        assert(carry_tree[12+11]==0);
    }
    std::vector<float> bins(rows*n,0);
    // The tiny middle bin is selected at the exact midpoint. Its tile differs
    // from the first large mass. The other rows distinguish error precedence.
    bins[0]=1; bins[4096]=0x1p-100f; bins[8191]=1;
    bins[n]=1; bins[n+2]=-1.0f;
    bins[2*n+1]=std::numeric_limits<float>::quiet_NaN();
    std::array<uint32_t,rows*per_row*12+2> tree{};
    tree[rows*per_row*12]=89; tree[rows*per_row*12+1]=97;
    wide_tile::info_st t{{rows,n,per_row,blocks},{}};
    wide_tile::run(rows*blocks,bins.data(),tree.data(),&t);
    wide_level::info_st lev{{rows,per_row,0,blocks,blocks,1},{}};
    wide_level::run(rows,tree.data(),&lev);
    assert(tree[rows*per_row*12]==89 && tree[rows*per_row*12+1]==97);
    const auto root0=(per_row-1)*12;
    assert(tree[root0+1] == (1u<<(49-32))); // 2^-100 in 2^-149 units.
    assert(tree[root0+4] == (1u<<(150-128))); // total 2 + 2^-100.
    assert(tree[root0+11]==0 && tree[root0+per_row*12+11]==1);
    const uint64_t seed=inverse(1ull<<63,shot0,ordinal);
    std::array<uint32_t,2*rows+2> outcomes{};
    outcomes[2*rows]=67; outcomes[2*rows+1]=71;
    std::array<uint32_t,rows> status{0,6,0,0};
    std::array<uint32_t,rows*2> classical{};
    std::array<uint32_t,13> cbits{0,1,2,3,4,5,6,7,8,9,10,11,35};
    wide_select::info_st select{{rows,13,n,2,per_row,2},
        {uint32_t(seed),uint32_t(seed>>32),shot0,ordinal},{}};
    wide_select::run(rows,bins.data(),tree.data(),outcomes.data(),classical.data(),status.data(),cbits.data(),&select);
    assert((status==std::array<uint32_t,rows>{0,6,1,5}));
    assert(outcomes[0]==4096 && outcomes[1]==0 && classical[0]==0 && classical[1]==8);
    assert(outcomes[2*rows]==67 && outcomes[2*rows+1]==71);
    {
        // Execute the actual selector at a 33-bit index without allocating
        // 2^33 rows. Independent uniform-bin tree values supply logical reads.
        constexpr uint64_t n33=1ull<<33, leaves=1ull<<21, parents=1ull<<9;
        constexpr uint64_t records=leaves+parents+1;
        ReadBuffer<float> uniform(+[](uint64_t i) {
            assert(i<n33);
            return 0x1p-33f;
        });
        ReadBuffer<uint32_t> represented(+[](uint64_t i) -> uint32_t {
            const auto cell=i/12, digit=i%12;
            assert(cell<records);
            const unsigned unit=cell<leaves ? 128 : cell<leaves+parents ? 140 : 149;
            return digit==unit/32 ? 1u<<(unit%32) : 0u;
        });
        std::array<uint32_t,33> destinations{};
        for(unsigned i=0;i<32;++i) destinations[i]=i;
        destinations[32]=45;
        for(uint64_t raw : {(1ull<<63)+(1ull<<31), ~0ull}) {
            const auto key=raw>>31, seed33=inverse(raw,0,0);
            std::array<uint32_t,2> selected{0,91}, bits{0,91};
            uint32_t status=0;
            wide_select::info_st params{{1,33,n33,2,records,3},
                {uint32_t(seed33),uint32_t(seed33>>32),0,0},{}};
            wide_select::run(1,uniform,represented,selected.data(),bits.data(),
                &status,destinations.data(),&params);
            assert(status==0 && selected[0]==uint32_t(key) && selected[1]==1);
            assert(bits[0]==uint32_t(key) && bits[1]==(91u|(1u<<13)));
        }
    }
}
"""


def _main() -> None:
    captures, scratch = map(Path, sys.argv[1:])
    translation = """
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>
using std::array;
using std::min;
struct uint3 {
    uint64_t x,y,z;
    uint64_t operator[](unsigned i) const { return i==0?x:(i==1?y:z); }
};
template<class T> struct ReadBuffer {
    const T* data=nullptr;
    T (*value)(uint64_t)=nullptr;
    mutable std::map<uint64_t,T> slots;
    ReadBuffer(const T* ptr):data(ptr) {}
    explicit ReadBuffer(T (*func)(uint64_t)):value(func) {}
    const T& operator[](uint64_t i) const {
        return value ? slots.try_emplace(i,value(i)).first->second : data[i];
    }
};
"""
    for name, (buffers, scalars) in ORDER.items():
        translation += _stage(captures / f"{name}-U64.msl", name, buffers, scalars)
    source = scratch / "msl-host.cpp"
    exe = scratch / "msl-host"
    source.write_text(translation + HARNESS)
    subprocess.run(
        ["c++", "-std=c++20", "-fno-fast-math", "-ffp-contract=off", str(source), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
    print(
        "actual MSL host shim: ordered gather, padding, tile+parent carry, "
        "exact tiny bin, status latch, virtual 33-bit limbs PASS"
    )


if __name__ == "__main__":
    _main()
