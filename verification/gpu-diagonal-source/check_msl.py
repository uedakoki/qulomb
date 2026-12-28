"""Execute bounded offline MSL with only its five pointer spaces adapted to C++."""

import re
import struct
import subprocess
import sys
from pathlib import Path


# Arithmetic independent of the AST/descriptor encoder.
def _oracle() -> list[complex]:
    out = [0j] * 16
    for i in range(16):
        q = [i // (2**j) % 2 for j in range(4)]
        value = 1j ** (i // 3 % 4) / 4
        value *= 1j ** q[1] * (1, 1j, -1, -1j)[q[3] + 2 * q[0]]
        q[2] = (q[2] + q[3]) % 2
        value *= (-1) ** (q[3] + q[1] + q[0] * q[2])
        if q[3] and q[2]:
            value *= 1j * (-1) ** q[1]
        out[sum(q[j] * 2**j for j in range(4))] = value
    return out


def _run(path: Path, u: int, payload: bytes, output: Path, bad: bool) -> None:
    tag = "qulomb_core::kernels::diagonal::apply_diagonal_run_kernel::ApplyDiagonalRunKernel"
    metadata = re.sub(r"\s+", "", path.with_suffix(".meta").read_text())
    wanted = (
        f"name:{tag}id:KernelId{{type:{tag},address_type:U{u},"
        "cube_dim:Dim3{x:32,y:1,z:1,},mode:Unchecked,info:ApplyDiagonalRunKernelInfo{"
        + "".join(
            f"{n}:BufferCompilationArg{{inplace:None,}},"
            for n in ("re", "im", "descriptors", "phase_re", "phase_im")
        )
        + "len:(),run_start:(),run_gate_count:(),},}"
    )
    if metadata != wanted:
        raise ValueError("unreviewed KernelId, geometry or bindings")
    d = struct.unpack("<35I40f", payload)
    descriptor, reals, imags = d[:35], d[35:55], d[55:]
    expected = _oracle()
    source = path.read_text().strip()
    # Even before the CPU shim, reject the wrong physical binding order/type.
    m = re.search(r"\[\[kernel\]\] void (\w+)\((.*?)\) \{", source, re.S)
    if not m or not m[1].startswith("apply_diagonal_run_kernel_"):
        raise ValueError("unreviewed entry")
    name, signature = m.groups()
    parts = signature.split(", ")
    kinds = ["float *", "float *", "uint32_t const*", "float const*", "float const*"]
    for i, k in enumerate(kinds):
        if not re.fullmatch(rf"device {re.escape(k)} const v\d+ \[\[buffer\({i}\)\]\]", parts[i]):
            raise ValueError(f"unexpected buffer {i}")
    if not re.fullmatch(r"constant info_st const\* const v\d+", parts[5]):
        raise ValueError("wrong metadata ABI")
    builtins = {
        "thread_index_in_threadgroup": "i",
        "threadgroup_position_in_grid": "uint3{{0,0,0}}",
        "threadgroups_per_grid": "uint3{{1,1,1}}",
    }
    passes = []
    for part in parts[6:]:
        n = re.search(r"\[\[(\w+)\]\]", part)
        if not n:
            raise ValueError("unreviewed thread builtin")
        passes.append(builtins.pop(n[1]))
    if builtins:
        raise ValueError("missing thread builtins")

    scalars, table = (4, 6) if u == 32 else (3, 5)
    expected_info = f"uint{u}_t scalars_usize[{scalars}];uint{u}_t static_meta[{table}];"
    if expected_info not in source or "[[max_total_threads_per_threadgroup(64)]]" not in source:
        raise ValueError("wrong scalar/buffer table ABI or compiler thread group")
    source = source.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
    source = source.replace("constant info_st&", "const info_st&")
    source = re.sub(r"\[\[[^\]]+\]\]\s*|\b(?:device|constant|thread) ", "", source)
    cpp = f"""
#include <cstdint>
#include <cmath>
#include <cstdio>
using std::fma;
struct uint3 {{ uint32_t v[3]; uint32_t operator[](unsigned i) const {{ return v[i]; }} }};
{source}
int main() {{
    uint32_t desc[] = {str(list(descriptor)).replace("[", "{").replace("]", "}")};
    float p_re[] = {str(list(reals)).replace("[", "{").replace("]", "}")};
    float p_im[] = {str(list(imags)).replace("[", "{").replace("]", "}")};
    const float test_re[] = {str([v.real for v in expected]).replace("[", "{").replace("]", "}")};
    const float test_im[] = {str([v.imag for v in expected]).replace("[", "{").replace("]", "}")};
    float re[32], im[32];
    for (unsigned i=0; i<32; ++i) {{
      re[i] = i >= 16 ? 44 : 0.25f * ((i/3)%4==0 ? 1 : ((i/3)%4==2 ? -1 : 0));
      im[i] = i >= 16 ? 55 : 0.25f * ((i/3)%4==1 ? 1 : ((i/3)%4==3 ? -1 : 0));
    }}
    using word = uint{u}_t;
    info_st initial {{{{word(16),word(0),word(2)}},{{}}}};
    info_st last {{{{word(16),word({0 if bad else 2}),word(3)}},{{}}}};
    for (unsigned i=0; i<32; ++i) {name}(re,im,desc,p_re,p_im,&initial,{",".join(passes)});
    for (unsigned i=8; i<16; ++i) if (!(i&4)) {{
        float r = re[i], m = im[i];
        re[i] = re[i|4]; im[i] = im[i|4]; re[i|4] = r; im[i|4] = m;
    }}
    for (unsigned i=0; i<32; ++i) {name}(re,im,desc,p_re,p_im,&last,{",".join(passes)});
    unsigned delta=0;
    for (unsigned i=0;i<16;++i) delta += re[i]!=test_re[i] || im[i]!=test_im[i];
    for (unsigned i=16;i<32;++i) if (re[i]!=44 || im[i]!=55) return 2;
    std::printf("U{u} {"wrong" if bad else "correct"} offset: %u differing active lanes, "
                "padded lanes unchanged\\n",delta);
    return (!delta) == {"false" if bad else "true"} ? 0 : 1;
}}
"""
    output.with_suffix(".cc").write_text(cpp)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-ffp-contract=off",
            str(output.with_suffix(".cc")),
            "-o",
            str(output),
        ],
        check=True,
    )
    subprocess.run([str(output)], check=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    for width in (32, 64):
        for bad in (False, True):
            _run(
                directory / f"diagonal-U{width}.msl",
                width,
                (directory / "phase-planes.bin").read_bytes(),
                directory / f"diagonal-host-{width}-{bad}",
                bad,
            )
