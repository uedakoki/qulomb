"""Replay stock CubeCL MSL using sparse logical buffer slots, not a GPU."""

import re
import subprocess
import sys
from pathlib import Path


def _declared_abi(source: str, meta: str, width: int) -> tuple[str, str]:
    header = re.search(
        r"(?m)^\[\[max_total_threads_per_threadgroup\(64\)\]\] \[\[kernel\]\] void "
        r"(apply_multi_controlled_kernel_\w+)\(device float \* const v\d+ \[\[buffer\(0\)\]\], "
        r"device float \* const v\d+ \[\[buffer\(1\)\]\], constant info_st const\* const v\d+, "
        r"([^\n]+)\) \{$",
        source,
    )
    if not header:
        raise ValueError("unexpected MSL kernel parameter ABI: expected real slot 0, imag slot 1")
    scalar_words = 2 if width == 32 else 1
    layout = re.search(r"struct info_st \{([^{}]+)\};", source)
    if not layout or re.sub(r"\s+", "", layout[1]) != (
        f"uint{width}_tscalars_usize[{scalar_words}];floatscalars_f32[8];"
        f"uint32_tscalars_u32[4];uint{width}_tstatic_meta[2];"
    ):
        raise ValueError("unexpected order or widths of MSL info_st members")

    slots = (
        "x y z re im controls_low controls_high target_low target_high len "
        "m00_re m00_im m01_re m01_im m10_re m10_im m11_re m11_im"
    )
    if (
        " ".join(re.findall(r"(?m)^        (\w+):", meta)) != slots
        or re.findall(r"(?m)^    address_type: U(\d+),$", meta) != [str(width)]
        or "cube_dim:Dim3{x:32,y:1,z:1,}," not in re.sub(r"\s+", "", meta)
    ):
        raise ValueError("unexpected CubeCL kernel metadata arguments or launch width")

    args = {
        "threadgroups_per_grid": ("uint3", "grid"),
        "thread_index_in_threadgroup": ("uint32_t", "uint32_t(x%32)"),
        "threadgroup_position_in_grid": ("uint3", "uint3{{uint32_t(x/32),0,0}}"),
    }
    expressions = []
    seen = set()
    for param in header[2].split(", "):
        match = re.fullmatch(r"(\w+) const \w+ \[\[(\w+)\]\]", param)
        if not match or match[2] not in args or match[2] in seen or match[1] != args[match[2]][0]:
            raise ValueError("unexpected declared MSL grid argument")
        seen.add(match[2])
        expressions.append(args[match[2]][1])
    if seen != args.keys():
        raise ValueError("missing declared MSL grid argument")
    return header[1], ",".join(expressions)


def _reject_swapped_planes(source: str, meta: str, width: int) -> None:
    wrong, count = re.subn(
        r"\[\[buffer\(([01])\)\]\]",
        lambda match: f"[[buffer({1 - int(match[1])})]]",
        source,
    )
    if count != 2:
        raise ValueError("expected two live MSL buffer declarations")
    try:
        _declared_abi(wrong, meta, width)
    except ValueError as exc:
        if "expected real slot 0, imag slot 1" not in str(exc):
            raise
    else:
        raise ValueError("the swapped Metal buffer slots escaped")


def _compile_and_run(path: Path, width: int) -> None:
    source, meta = path.read_text(), path.with_suffix(".meta").read_text()
    # Bind Metal's host-visible declarations before erasing any attributes.
    function, grid_args = _declared_abi(source, meta, width)
    _reject_swapped_planes(source, meta, width)
    source = source.removeprefix("\n#include <metal_stdlib>\nusing namespace metal;\n")
    source = source.replace("constant info_st&", "const info_st&")
    source = re.sub(r"\[\[[^\]]+\]\]\s*|\b(?:device|constant|thread) ", "", source)
    source, buffers = re.subn(
        r"float \* const (v\d+)(?=\s*, (?:float \* const|info_st))", r"Plane* const \1", source
    )
    source, effects = re.subn(r"&(v\d+)\[(v\d+)\]", r"\1->at(\2)", source)
    if (buffers, effects) != (2, 4):
        raise ValueError("expected two independent planes and four live pointer operations")

    code = f"""
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <map>
using std::fma;
struct uint3 {{ uint32_t v[3]; uint32_t operator[](unsigned i) const {{ return v[i]; }} }};
struct Plane {{
    std::map<uint64_t, float> values;
    unsigned touches = 0;
    float invalid = 99;
    float* at(uint64_t x) {{
        ++touches;
        auto found = values.find(x);
        return found == values.end() ? &invalid : &found->second;
    }}
}};
{source}
int main() {{
    using word = uint{width}_t;
    constexpr bool wide = {width} == 64;
    constexpr uint64_t owner = wide ? (1ul << 33) | 1 : 13;
    constexpr unsigned target = wide ? 32 : 1;
    constexpr uint64_t peer = owner | (1ul << target);
    constexpr uint64_t blocked = wide ? (1ul << 34) | 1 : 9;
    constexpr uint64_t len = wide ? 1ul << 35 : 16;
    constexpr uint64_t mask = owner;
    Plane re{{{{{{owner,0.25f}},{{peer,-0.25f}},{{blocked,7}}}}}};
    Plane im{{{{{{owner,.125f}},{{peer,-.375f}},{{blocked,8}}}}}};
    info_st arguments{{{{word(len)}},{{.5f,.5f,-.5f,-.5f,.5f,.5f,.5f,.5f}},
        {{uint32_t(mask),uint32_t(mask >> 32),target,0}},{{}}}};
    const uint3 grid {{{{uint32_t((len+31)/32 + 1),1,1}}}};
    const auto invoke = [&](uint64_t x) {{
        {function}(&re,&im,&arguments,{grid_args});
    }};
    invoke(peer); // no target-one owner
    invoke(blocked); // low control set, one declared control missing
    invoke(len); // padded work item
    if (re.touches || im.touches) return 1;
    invoke(owner);
    // sqrt(Y)(1/4+i/8, -1/4-3i/8) = (i/2, (1-i)/8).
    if (re.values.at(owner)!=0 || im.values.at(owner)!=.5f ||
        re.values.at(peer)!=.125f || im.values.at(peer)!=-.125f ||
        re.values.at(blocked)!=7 || im.values.at(blocked)!=8 ||
        re.touches!=2 || im.touches!=2 || re.invalid!=99 || im.invalid!=99) return 2;
    std::printf("U{width}: owner=%lu peer=%lu; one active pair, blocked and padded untouched\\n",
        owner,peer);
}}
"""
    cpp = path.with_suffix(".cc")
    executable = path.with_suffix(".cpu")
    cpp.write_text(code)
    subprocess.run(
        ["c++", "-std=c++17", "-ffp-contract=off", str(cpp), "-o", str(executable)], check=True
    )
    subprocess.run([str(executable)], check=True)


if __name__ == "__main__":
    capture = Path(sys.argv[1]).resolve()
    for address_width in (32, 64):
        _compile_and_run(capture / f"controlled-U{address_width}.msl", address_width)
