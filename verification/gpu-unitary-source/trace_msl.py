"""Host trace of exact MSL arithmetic and addressing after pointer-space shim."""

import ctypes
import hashlib
import re
import subprocess
from pathlib import Path

from trace_ptx import PLANES, Event, Grid, Memory, Scalars

READ = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_uint32, ctypes.c_uint64)
WRITE = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_double)

PREFIX = """
#include <cmath>
#include <cstdint>
#include <map>
using std::fma;
struct uint3 {
    uint32_t x,y,z;
    uint32_t operator[](uint32_t i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
using Read = double (*)(uint32_t, uint64_t);
using Write = void (*)(uint32_t, uint64_t, double);
struct Stop {};
struct Log { Read read; uint64_t count, limit; };
template<class T> struct Plane {
    Log &log;
    uint32_t slot;
    std::map<uint64_t, T> cells;
    T &operator[](uint64_t i) {
        if (slot != 2 && slot != 3) {
            ++log.count;
            auto v = log.read(slot, i);
            if (log.count == log.limit) throw Stop {};
            return cells.insert_or_assign(i, static_cast<T>(v)).first->second;
        }
        auto [pos, newCell] = cells.try_emplace(i);
        if (!newCell) throw 0;  // each active invocation stores once per output plane
        return pos->second;
    }
};
"""


def _builtins(parameters: str) -> tuple[str, dict[str, str]]:
    metadata, *tail = parameters.split(", ")[8:]
    meta = re.fullmatch(r"constant info_st const\* const (v\d+)", metadata)
    kinds = {
        "thread_index_in_threadgroup": "uint32_t",
        "threadgroup_position_in_grid": "uint3",
        "threadgroups_per_grid": "uint3",
    }
    names = {}
    for part in tail:
        m = re.fullmatch(r"(uint32_t|uint3) const (\w+)_v(\d+) \[\[(\w+)\]\]", part)
        if not m or m[2] != m[4] or m[1] != kinds.get(m[4]) or m[4] in names:
            raise ValueError("bad MSL builtin name or type")
        names[m[4]] = m[2] + "_v" + m[3]
    if not meta or names.keys() != kinds.keys():
        raise ValueError("bad MSL metadata or thread builtin binding")
    return meta[1], names


def normalize_msl(text: str) -> str:
    """Canonicalize builtin parameter order and application-local SSA names only."""
    # The first '(' belongs to the threadgroup attribute; separate its fixed prelude.
    prelude, kernel = text.strip().split("[[kernel]] void ", 1)
    header, body = kernel.split(") {", 1)
    lead, params = header.split("(", 1)
    _builtins(params)
    fields = params.split(", ")
    ordered = ", ".join(fields[:9] + sorted(fields[9:], key=lambda s: s.split("[[", 1)[1]))
    numbers: dict[str, int] = {}

    def rename(token: re.Match[str]) -> str:
        return "v" + str(numbers.setdefault(token[0], len(numbers)))

    return re.sub(
        r"(?<![A-Za-z0-9])v\d+\b",
        rename,
        prelude + "[[kernel]] void " + lead + "(" + ordered + ") {" + body,
    )


def compile_msl(text: str, width: int, scratch: Path) -> ctypes._CFuncPtr:
    """Compile the authenticated arithmetic with host-only pointer spaces."""
    s = text.strip()
    header, function = s.split("[[max_total_threads_per_threadgroup(64)]] [[kernel]] void ", 1)
    expected_info = 4 if width == 32 else 3
    word = f"uint{width}_t"
    if not re.search(
        rf"struct info_st \{{\s*{word} scalars_usize\[{expected_info}\];"
        rf"{word} static_meta\[8\];\s*\}};",
        header,
    ):
        raise ValueError("bad MSL metadata slots")
    signature, body = function.split(") {", 1)
    name, rest = signature.split("(", 1)
    if not re.fullmatch(r"apply_unitary_kernel_[a-f0-9]+", name):
        raise ValueError("foreign MSL kernel")
    params = []
    for expected_slot, part in enumerate(rest.split(", ")[:8]):
        kind = "float" if expected_slot < 6 else "uint32_t"
        const = "" if expected_slot in (2, 3) else " const"
        m = re.fullmatch(
            rf"device {kind}{const} ?\* const (v\d+) \[\[buffer\({expected_slot}\)\]\]", part
        )
        if not m:
            raise ValueError(f"bad MSL slot {expected_slot}")
        params.append((kind, m[1]))
    meta, builtins = _builtins(rest)
    lane = builtins["thread_index_in_threadgroup"]
    position = builtins["threadgroup_position_in_grid"]
    counts = builtins["threadgroups_per_grid"]
    glyph = r"\b(?:device|thread|constant) "
    decls = [f"Plane<{ty}>{arg}{{log,{i},{{}}}};" for i, (ty, arg) in enumerate(params)]
    adapt = f"""
extern "C" int run(uint64_t len, uint64_t arity, uint64_t dim,
    uint32_t lane, uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny,
    Read read, Write write, uint64_t cap) {{
    info_st info{{{{{word}(len),{word}(arity),{word}(dim)}}, {{}}}};
    info_st *{meta} = &info;
    uint32_t {lane} = lane;
    uint3 {position}{{x,y,z}}, {counts}{{nx,ny,0}};
    Log log{{read,0,cap}};
    {"".join(decls)}
    auto kernel = [&]() {{
    {re.sub(glyph, "", body)};
    try {{ kernel(); }} catch (const Stop &) {{ return 0; }} catch (...) {{ return 1; }}
    for (auto [i,v] : {params[2][1]}.cells) write(2,i,v);
    for (auto [i,v] : {params[3][1]}.cells) write(3,i,v);
    return 0;
}}
"""
    header = re.sub(r"#include <metal_stdlib>\s*using namespace metal;\s*", "", header)
    filename = scratch / f"msl-{width}-{hashlib.sha256(s.encode()).hexdigest()[:12]}.cc"
    filename.write_text(PREFIX + header + adapt)
    library = filename.with_suffix(".so")
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "-o",
            str(library),
            str(filename),
        ],
        check=True,
    )
    run = ctypes.CDLL(str(library)).run
    run.argtypes = [ctypes.c_uint64] * 3 + [ctypes.c_uint32] * 6 + [READ, WRITE, ctypes.c_uint64]
    run.restype = ctypes.c_int
    return run


def trace(
    run: ctypes._CFuncPtr,
    grid: Grid,
    scalars: Scalars,
    memory: Memory,
    read_limit: int | None = None,
) -> list[Event]:
    """Run one invocation with a sparse value provider and collect accesses."""
    accesses: list[Event] = []
    errors = []

    @READ
    def read(slot: int, elem: int) -> float:
        accesses.append(("read", PLANES[slot], elem))
        # The stop instruction is intentionally traced without inspecting its payload.
        if len(accesses) == read_limit:
            return 0
        try:
            return memory(PLANES[slot], elem)
        except ValueError as exc:
            errors.append(str(exc))
            return 0

    @WRITE
    def write(slot: int, elem: int, value: float) -> None:
        accesses.append(("write", PLANES[slot], elem, value))

    if run(*scalars, *grid, read, write, read_limit or 0):
        raise ValueError("MSL trace encountered duplicate or unsupported output")
    if errors:
        raise ValueError(errors[0])
    return accesses
