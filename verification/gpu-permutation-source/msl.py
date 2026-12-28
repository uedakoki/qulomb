"""Decode narrow audited MSL U32 permutation specializations."""

import re

from effects import GATES, Effects, Expr, check_gate, parameters, require, unsigned


def decode(text: str, gate: str, lanes: int) -> list[str]:
    """Validate typed guard and memory effects, then extract the local trace."""
    n = GATES[gate]
    text = " ".join(re.sub(r"//[^\n]*", "", text).split())
    header, body = text.split(f"[[max_total_threads_per_threadgroup({max(64, lanes)})]] ", 1)
    require(
        header.strip()
        == (
            "#include <metal_stdlib> using namespace metal; "
            "typedef unsigned int uint32_t; typedef unsigned char uint8_t; "
            "typedef unsigned short uint16_t; typedef unsigned long int uint64_t; "
            "typedef signed char int8_t; typedef signed short int16_t; "
            "typedef signed int int32_t; typedef signed long int int64_t; "
            f"struct info_st {{ uint32_t scalars_usize[2]; uint32_t scalars_u32[{2 * n}];"
            "uint32_t static_meta[2]; };"
        ),
        "unsupported Metal header or scalar layout",
    )
    args, entry = body.split("{", 1)
    sig = re.fullmatch(
        rf"\[\[kernel\]\] void apply_{gate}_kernel_\w+\("
        r"device float \* const (\w+) \[\[buffer\(0\)\]\], "
        r"device float \* const (\w+) \[\[buffer\(1\)\]\], "
        r"constant info_st const\* const (\w+), (.*)\) ",
        args,
    )
    require(sig, "wrong Metal entry or argument order")
    real, imag, info, builtins = sig.groups()
    require(len({real, imag, info}) == 3, "Metal parameter names alias")
    env = {
        real: ("buffer", "re"),
        imag: ("buffer", "im"),
        info: ("info", None),
    }
    flags = {
        "threadgroup_position_in_grid": ("uint3", ("x", "y", "z")),
        "threadgroups_per_grid": ("uint3", ("nx", "ny", "nz")),
        "thread_index_in_threadgroup": ("uint32_t", "lane"),
    }
    for decl in builtins.split(", "):
        m = re.fullmatch(r"(uint3|uint32_t) const (\w+) \[\[(\w+)\]\]", decl)
        require(m and m[2] not in env and m[3] in flags, "duplicate or unknown builtin")
        dtype, val = flags.pop(m[3])
        require(dtype == m[1], "wrong builtin type")
        env[m[2]] = dtype, val
    require(not flags, "missing builtin")
    pre = re.match(
        rf" constant uint32_t const\* const (\w+) = "
        rf"reinterpret_cast<constant uint32_t const\*>\({info} \+ 1\); "
        rf"constant info_st& (\w+) = \*{info}; "
        r"bool (\w+) = true; thread bool \* (\w+) = &(\w+);",
        entry,
    )
    require(pre and pre[3] == pre[5], "unexpected layout or guard initialization")
    require(
        len(set(pre.groups()[:4])) == 4 and not set(pre.groups()[:4]) & set(env),
        "metadata aliases a parameter",
    )
    dynamic, scalar, flag, pointer, _ = pre.groups()
    env.update(
        {
            dynamic: ("meta", None),
            scalar: ("meta", None),
            flag: ("flag", None),
            pointer: ("flag_ptr", None),
        }
    )
    scopes = re.fullmatch(
        rf" *(.*?)if\((\w+)\) {{ bool const (\w+) = false; \*{pointer} = \3; }} "
        rf"bool const (\w+) = \*{pointer}; if\(\4\) {{ (.*?)if\((\w+)\) "
        r"{ (.*?) } } return; }",
        entry[pre.end() :],
    )
    require(scopes, "unexpected guard structure")
    for name in (scopes[3], scopes[4]):
        require(name not in env, "guard temporary aliases another name")
        env[name] = ("guard", None)
    effects = Effects()
    words = [v for i in range(n) for v in (f"q{i}", f"high{i}")]

    def get(token: str, dtype: str) -> Expr:
        if token.isdecimal() and dtype in ("uint32_t", "uint64_t"):
            return unsigned(token, int(dtype[4:6]))
        ty, val = env[token]
        require(ty == dtype, f"{token} has unexpected type")
        return val

    def put(name: str, dtype: str, value: Expr) -> None:
        require(name not in env, f"duplicate SSA value {name}")
        env[name] = (dtype, value)

    def walk(code: str, memory: bool) -> None:
        require(code.rstrip().endswith(";"), "unterminated Metal statements")
        for stmt in code.rstrip()[:-1].split(";"):
            stmt = stmt.strip()
            addr = re.fullmatch(r"device float \* const (\w+) = &(\w+)\[(\w+)\]", stmt)
            if addr:
                require(memory, "unguarded typed address")
                put(addr[1], "ptr", (get(addr[2], "buffer"), get(addr[3], "uint32_t")))
                continue
            store = re.fullmatch(r"\*(\w+) = (\w+)", stmt)
            if store:
                require(memory, "unguarded write")
                effects.store(get(store[1], "ptr"), get(store[2], "float"))
                continue
            assign = re.fullmatch(r"(uint32_t|uint64_t|bool|float) const (\w+) = (.*)", stmt)
            require(assign, f"unknown Metal instruction {stmt}")
            dtype, var, rhs = assign.groups()
            access = re.fullmatch(r"(\w+)(\.\w+)?\[(\d+)\]", rhs)
            cast = re.fullmatch(r"(uint32_t|uint64_t)\((\w+)\)", rhs)
            binary = re.fullmatch(r"(\w+) (>=|==|&&|<<|>>|[+*&|^]) (\w+)", rhs)
            if access:
                base, fld, slot = access[1], access[2], int(access[3])
                require(dtype == "uint32_t", "non-u32 metadata/builtin")
                if base == scalar:
                    if fld == ".scalars_usize":
                        require(slot == 0, "read of count padding")
                        value = "len"
                    else:
                        require(fld == ".scalars_u32", "unexpected scalar field")
                        value = words[slot]
                else:
                    require(fld is None, "unexpected grid attribute")
                    value = get(base, "uint3")[slot]
            elif cast:
                to, value_name = cast.groups()
                origin, value = env[value_name]
                require(to == dtype and origin in ("uint32_t", "uint64_t"), "bad width cast")
                if dtype == "uint32_t" and origin == "uint64_t":
                    require(isinstance(value, tuple) and value[0] == "|", "not an ABI limb join")
                    lo, hi = value[1:]
                    require(
                        lo in parameters(gate) and hi == ("<<", f"high{lo[1:]}", 32),
                        "mixed qubit limbs",
                    )
                    value = lo
            elif binary:
                a, op, b = binary.groups()
                if op in (">=", "==", "&&"):
                    require(dtype == "bool", "wrong comparison type")
                    ty = "bool" if op == "&&" else "uint32_t"
                    op = "and" if op == "&&" else op
                else:
                    require(dtype in ("uint32_t", "uint64_t"), "unsupported arithmetic")
                    ty = dtype
                value = (op, get(a, ty), get(b, ty))
            elif rhs.startswith("*"):
                require(memory and dtype == "float", "unguarded or non-float load")
                value = effects.load(get(rhs[1:], "ptr"))
            else:
                value = get(rhs, dtype)
            put(var, dtype, value)

    walk(scopes[1], False)
    idx = (
        "+",
        ("*", ("+", ("+", ("*", ("*", "z", "ny"), "nx"), ("*", "y", "nx")), "x"), lanes),
        "lane",
    )
    require(get(scopes[2], "bool") == (">=", idx, "len"), "wrong Metal U32 launch guard")
    walk(scopes[5], False)
    check_gate(gate, idx, get(scopes[6], "bool"), exit_predicate=False)
    walk(scopes[7], True)
    return effects.lower(gate, idx)
