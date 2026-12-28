# ruff: noqa: RUF001, S101  # Emitted Lean syntax and fail-closed checks; optimized Python is rejected.
"""Read this restricted typed LLBC normal-control skeleton; no Rust/FP evaluator."""

import json
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

type Node = dict[str, Any]
type BranchPath = tuple[tuple[int, str | int], ...]
type Symbol = Call | Aggregate | Ref | tuple[Any, ...] | int | bool
type Env = dict[int | tuple[Any, ...], Symbol]


def walk(value: object) -> Iterator[Node]:
    """Walk nested dictionaries and lists in one compiler output."""
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def loaded(node: Node, table: dict[int, Node]) -> Node:
    """Resolve a typed interned value without guessing from source spans."""
    if "Deduplicated" in node:
        return table[node["Deduplicated"]]
    return node["Value"][1]


def item_names(rows: list[Node]) -> dict[int, tuple[str, ...]]:
    """Decode canonical compiler item names."""
    interned = {
        k: name
        for n in walk(rows)
        if isinstance(row := n.get("Value"), list)
        and len(row) == 2
        and isinstance(row[1], dict)
        and set(row[1]) >= {"parent", "elem"}
        for k, name in [row]
    }

    def path(node: Node | None) -> tuple[str, ...]:
        if node is None:
            return ()
        item = loaded(node, interned)
        ident = item["elem"].get("Ident")
        return (*path(item["parent"]), ident[0] if ident else "<impl>")

    return {row["key"]["Fun"]: path(row["value"]) for row in rows if "Fun" in row["key"]}


if not __debug__:
    raise SystemExit("LLBC source guards require Python assertions enabled")

raw = json.loads(Path(sys.argv[1]).read_text())
d = raw["translated"]
assert raw["charon_version"] == "0.1.341" and not raw["has_errors"]
assert d["crate_name"] == "qulomb_core" and d["preset"] == "Aeneas"
names = item_names(d["item_names"])
funcs = {f["def_id"]: f for f in d["fun_decls"] if f is not None}
types = {t["def_id"]: t for t in d["type_decls"] if t is not None}
vals, consts = {}, {}
for n in walk(d):
    v = n.get("Value")
    if isinstance(v, list) and len(v) == 2 and isinstance(v[1], dict):
        k, x = v
        if set(x) == {"ty", "kind"}:
            table = consts
        elif set(x) in ({"Ref"}, {"Adt"}, {"Scalar"}):
            table = vals
        else:
            continue
        assert k not in table or table[k] == x
        table[k] = x


def tag_sum(t: int, v: int) -> str:
    """Read an enum variant from its declared type."""
    return types[t]["kind"]["Enum"][v]["name"]


def body(i: int) -> Node:
    """Require the current crate's actual structured body."""
    f = funcs[i]
    assert f["item_meta"]["is_local"] and not f["item_meta"]["has_errors"], i
    return f["body"]["Structured"]["body"]


def exact(*rel: str) -> int:
    """Resolve a unique local function by its qualified producer name."""
    (i,) = [i for i, n in names.items() if n == ("qulomb_core", "simulator", *rel) and i in funcs]
    return i


def adt_of(t: Node) -> int:
    """Resolve a compiler ADT identifier."""
    return loaded(t, vals)["Adt"]["id"]


def closure(owner: str, type_id: int) -> int:
    """Use the actual closure receiver type to identify call_mut."""

    def receiver(i: int) -> int:
        t = loaded(funcs[i]["signature"]["inputs"][0], vals)
        return adt_of(t["Ref"][1])

    (i,) = [
        i
        for i, n in names.items()
        if i in funcs
        and n[:4] == ("qulomb_core", "simulator", "trajectory", owner)
        and n[-1] == "call_mut"
        and receiver(i) == type_id
    ]
    return i


@dataclass(frozen=True)
class Call:
    """A typed direct or trait call in one normal block."""

    sid: int
    fid: int | None
    args: tuple[Symbol, ...]
    dest: int
    path: BranchPath


@dataclass(frozen=True)
class Aggregate:
    """A compiler ADT value with its original field order."""

    ty: int
    variant: int | None
    fields: tuple[Symbol, ...]


@dataclass(frozen=True)
class Ref:
    """A reference to symbolic storage without evaluating Rust."""

    mode: str
    owner: tuple[Any, ...]


def field(v: Symbol, i: int) -> Symbol:
    """Select a tuple/ADT field or retain a typed symbolic field."""
    if isinstance(v, Aggregate):
        return v.fields[i]
    return ("field", v, i)


def slot(i: int) -> tuple[str, int]:
    """Identify a local storage location."""
    return ("slot", i)


def addr_of_ref(r: Symbol) -> tuple[Any, ...]:
    """Keep the underlying location through a reborrow."""
    return r.owner if isinstance(r, Ref) else ("deref", r)


def local(p: Node) -> int:
    """Require a direct local place."""
    return p["kind"]["Local"]


def value(p: Node, env: Env) -> Symbol:
    """Read a recognized place symbolically."""
    k = p["kind"]
    if "Local" in k:
        return env.get(k["Local"], ("arg", k["Local"]))
    if "Projection" not in k:
        return ("external",)
    p, op = k["Projection"]
    if op == "Deref":
        a = addr_of_ref(value(p, env))
        return env.get(a, ("read", a))
    if "Field" in op:
        return field(value(p, env), op["Field"][1])
    return ("unknown-projection",)


def address(p: Node, env: Env) -> tuple[Any, ...]:
    """Follow a place to its symbolic storage location."""
    k = p["kind"]
    if "Local" in k:
        return slot(k["Local"])
    if "Projection" not in k:
        return ("external",)
    p, op = k["Projection"]
    if op == "Deref":
        return addr_of_ref(value(p, env))
    if "Field" in op:
        return field(address(p, env), op["Field"][1])
    return ("unknown-address",)


def operand(o: Node, env: Env) -> Symbol:
    """Read recognized typed operand variants."""
    if "Move" in o:
        return value(o["Move"], env)
    if "Copy" in o:
        return value(o["Copy"][0], env)
    if "Const" in o:
        c = loaded(o["Const"], consts)["kind"]
        if "Integer" in c:
            ((_, literal),) = c["Integer"].values()
            return int(literal)
        if "Bool" in c:
            return c["Bool"]
    return ("other-operand",)


def discriminant(c: Node) -> str:
    """Decode an enum case used in structured control."""
    k = loaded(c, consts)["kind"]["Discriminant"]
    return tag_sum(k[0]["id"], k[1])


class Routine:
    """The restricted normal-control observation of one compiler function."""

    def __init__(self, i: int) -> None:
        self.calls = []
        self.switches = []
        self.exits = []
        self.writes = []
        self.position = {}
        self.loop_roots = set()
        self.blocks = {}
        self.walk(body(i), {}, ())

    def walk(self, block: Node, parent: Env, path: BranchPath) -> None:
        """Visit structured normal blocks, keeping branches separate."""
        env = dict(parent)
        self.blocks[path] = block["statements"]
        for n in block["statements"]:
            s, op = n["id"], n["kind"]
            self.position[s] = len(self.position)
            if op == "Return":
                self.exits.append((path, "return", env.get(0)))
            elif not isinstance(op, dict):
                continue
            elif "Call" in op:
                k = op["Call"]
                c = k["call"]
                fid = c["func"].get("Regular", {}).get("kind", {}).get("Fun")
                out = local(k["dest"])
                call = Call(s, fid, tuple(operand(a, env) for a in c["args"]), out, path)
                self.calls.append(call)
                env[out] = call
            elif "Assign" in op:
                p, v = op["Assign"]
                dest = address(p, env)
                if "Use" in v:
                    val = operand(v["Use"][0], env)
                elif "Ref" in v:
                    r = v["Ref"]
                    val = Ref(r["kind"], address(r["place"], env))
                elif "BinaryOp" in v:
                    operator, left, right = v["BinaryOp"]
                    symbol = operator if isinstance(operator, str) else next(iter(operator))
                    val = (symbol, operand(left, env), operand(right, env))
                elif "UnaryOp" in v and v["UnaryOp"][0] == {"Cast": {"Scalar": {"Float": "F64"}}}:
                    val = ("f64", operand(v["UnaryOp"][1], env))
                elif "Aggregate" in v and "Adt" in v["Aggregate"][0]:
                    a, xs = v["Aggregate"]
                    meta, variant, _ = a["Adt"]
                    val = Aggregate(meta["id"], variant, tuple(operand(x, env) for x in xs))
                else:
                    val = ("value", s)
                self.writes.append((path, dest, val))
                if "Local" in p["kind"]:
                    env[local(p)] = val
                else:
                    env[dest] = val
            elif "Switch" in op:
                q = op["Switch"]
                shape = q["data"]
                disc = shape["scrutinee"].get("Discriminant")
                scrut = value(disc, env) if disc is not None else None
                if disc is not None:
                    tags = {discriminant(k): i for k, i in shape["branches"]}
                    self.switches.append((path, s, scrut, tags))
                for i, b in enumerate(q["branches"]):
                    self.walk(b, env, (*path, (s, i)))
            elif "Loop" in op:
                self.loop_roots.add((*path, (s, "loop")))
                self.walk(op["Loop"], env, (*path, (s, "loop")))
            elif "Break" in op or "Continue" in op:
                k, amount = next(iter(op.items()))
                self.exits.append((path, (k, amount), env.get(0)))

    def at(self, fid: int) -> list[Call]:
        """Find calls to a concrete local declaration."""
        return [c for c in self.calls if c.fid == fid]

    def one(self, fid: int) -> Call:
        """Require one call to the concrete declaration."""
        (x,) = self.at(fid)
        return x


def final_name(c: Call) -> str:
    """Read the final segment of a direct callee."""
    return names.get(c.fid, ("trait",))[-1]


def named(r: Routine, name: str) -> Call:
    """Require one call with the expected callee name."""
    (c,) = [c for c in r.calls if final_name(c) == name]
    return c


def closed_effects(r: Routine, *calls: tuple[str, ...], at: BranchPath = ()) -> bool:
    """Reject extra normal calls or projected-place stores in the selected block tree."""
    observed = Counter(names.get(c.fid) for c in r.calls if under(c.path, at))
    return observed == Counter(calls) and all(
        p[0] == "slot" for path, p, _ in r.writes if under(path, at)
    )


def arg_pointee(i: int) -> tuple[Any, ...]:
    """The caller-owned place carried by one Rust reference argument."""
    return ("deref", ("arg", i))


def addresses(values: tuple[Symbol, ...]) -> Iterator[tuple[Any, ...]]:
    """Follow an operand or closure aggregate to its forwarded reference places."""
    for v in values:
        if isinstance(v, Ref):
            yield v.owner
        elif isinstance(v, Aggregate):
            yield from addresses(v.fields)
        elif isinstance(v, tuple) and len(v) == 2 and v[0] == "arg":
            yield ("deref", v)


def compare_zero(op: str, tested: Symbol, r: Routine) -> int:
    """Find a typed comparison with the exact binary64 zero."""
    writes = {(p, a) for p, a, v in r.writes if v == (op, tested, ("other-operand",))}
    ((token, dest),) = [
        (v["BinaryOp"][2]["Const"], local(p))
        for path, block in r.blocks.items()
        for n in block
        if isinstance(n["kind"], dict) and "Assign" in n["kind"]
        for p, v in [n["kind"]["Assign"]]
        if "BinaryOp" in v
        and v["BinaryOp"][0] == op
        and "Local" in p["kind"]
        and (path, slot(local(p))) in writes
    ]
    assert loaded(token, consts)["kind"] == {"Float": {"value": "0", "bits": "0", "ty": "F64"}}
    return dest


def bool_arm(i: int, truth: bool, r: Routine) -> tuple[int, int]:
    """Resolve the structured branch taken at the tested boolean local."""
    ((stmt, data),) = [
        (s["id"], s["kind"]["Switch"]["data"])
        for block in r.blocks.values()
        for s in block
        if isinstance(s["kind"], dict)
        and "Switch" in s["kind"]
        and s["kind"]["Switch"]["data"]["scrutinee"].get("Value", {}).get("Move", {}).get("kind")
        == {"Local": i}
    ]
    ((key, yes),) = data["branches"]
    literal = loaded(key, consts)["kind"]["Bool"]
    return stmt, yes if truth == literal else data["fallback"]


def under(a: BranchPath, b: BranchPath) -> bool:
    """Test lexical containment in the normal structured tree."""
    return a[: len(b)] == b


def outgoing(r: Routine, c: Call) -> tuple[Call, BranchPath, BranchPath]:
    """Locate the Result branch and discriminate Continue from Break."""
    (branch,) = [x for x in r.calls if final_name(x) == "branch" and x.args == (c,)]
    ((p, s, _, v),) = [x for x in r.switches if x[2] == branch]
    (yes, no) = ((*p, (s, v["Continue"])), (*p, (s, v["Break"])))
    return branch, yes, no


def residual_terminates(r: Routine, no: BranchPath, error: Symbol) -> bool:
    """Require propagation to return or the enclosing loop exit."""
    (residual,) = [
        q
        for q in r.calls
        if q.path == no and q.dest == 0 and final_name(q) == "from_residual" and q.args == (error,)
    ]
    logical = {"Assign", "Call", "Switch", "Loop", "Break", "Continue", "Return"}

    def after(block: list[Node], index: int) -> Node | str | None:
        for n in block:
            if r.position[n["id"]] <= r.position[index]:
                continue
            k = n["kind"]
            key = k if isinstance(k, str) else next(iter(k))
            if key in logical:
                return k
        return None

    p, start = no, residual.sid
    while True:
        impending = after(r.blocks[p], start)
        if impending is not None:
            return impending == "Return" or impending == {"Break": 0}
        if not p or p[-1][1] == "loop":
            return False
        start = p[-1][0]
        p = p[:-1]


def aborts(r: Routine, c: Call) -> tuple[bool, BranchPath] | None:
    """Find the successful continuation only when the error route is recognized."""
    try:
        branch, yes, no = outgoing(r, c)
    except (ValueError, KeyError):
        return False
    try:
        stops = residual_terminates(r, no, field(branch, 0))
    except ValueError:
        stops = False
    return stops, yes


def stage_then(r: Routine, a: Call, b: Call, *, direct: bool = False) -> bool:
    """Check that a later stage is reached only after the typed success."""
    res = aborts(r, a)
    if not res or not res[0]:
        return False
    yes = res[1]
    # A direct residual ends the error arm. A later sibling in the
    # same lexical block cannot be reached through that arm.
    return (b.path == yes if direct else under(b.path, yes)) or (
        b.path == yes[:-1] and r.position[b.sid] > r.position[yes[-1][0]]
    )


def root(ref: Symbol) -> tuple[Any, ...]:
    """Require a resolved borrow and return its storage location."""
    if not isinstance(ref, Ref) or not isinstance(ref.owner, tuple):
        raise ValueError("expected live borrow")
    return ref.owner


def ref_type_arg(i: int, p: int) -> str:
    """Read the actual reference mode from the compiled signature."""
    t = loaded(funcs[i]["signature"]["inputs"][p], vals)
    return t["Ref"][2]


run = Routine(exact("trajectory", "run_cpu"))
reset = run.one(exact("trajectory", "initialize_state"))
schedule = run.one(exact("density", "try_schedule"))
terminal = run.one(exact("trajectory", "terminal_outcome"))
insert = run.one(exact("trajectory", "increment_count"))
seed = run.one(exact("cpu", "sampling", "initialize_rng"))
(shot_loop,) = run.loop_roots
assert under(schedule.path, shot_loop)

# Identify the instantiated callback via the actual constructed closure's
# unique receiver ADT. Do not select a callback by a debug-local name.
perform_owner = root(schedule.args[3])
((_, _, perform),) = [
    (p, a, v) for p, a, v in run.writes if a == perform_owner and isinstance(v, Aggregate)
]
perform_id = closure("run_cpu", perform.ty)
callback = Routine(perform_id)
application = callback.one(exact("trajectory", "apply_channel"))
callback_effects = closed_effects(
    callback,
    ("alloc", "vec", "<impl>", "deref_mut"),
    ("qulomb_core", "simulator", "trajectory", "apply_channel"),
    ("qulomb_core", "statevector", "<impl>", "parts_mut"),
    ("qulomb_core", "simulator", "cpu", "kernels", "apply_gate_f32"),
    ("qulomb_core", "simulator", "cpu", "kernels", "apply_gate_f64"),
)
assert ref_type_arg(perform_id, 0) == "Mut"


def captured_arg(outer: Aggregate, actual: Symbol) -> tuple[Any, ...]:
    """Follow the normalized callback reborrow via the field in receiver &mut Self."""
    addr = root(actual)
    assert addr[0] == "deref"
    read = addr[1]
    assert read[:2] == ("field", ("read", ("deref", ("arg", 1))))
    return root(outer.fields[read[2]])


def referent_value(r: Routine, call: Call, ref: Symbol) -> Symbol:
    """Require one reaching value for the borrowed local."""
    # In these SSA-like normal paths exact owner candidates are the ancestor
    # writes; choose the last reachable one before the specified sibling call.
    a = root(ref)
    values = [v for p, owner, v in r.writes if a == owner and under(call.path, p)]
    values += [v for v in r.calls if a == slot(v.dest) and under(call.path, v.path)]
    (x,) = values
    return x


# Tie the scheduled Gate payload to the exact ordered mutable planes of
# the same state that reset, channel commit and terminal own.
event = field(("arg", 2), 0)
((event_parent, event_switch, _, event_tags),) = [
    x for x in callback.switches if x[2] == event and set(x[3]) == {"Channel", "Gate"}
]
planes = named(callback, "parts_mut")
((planes_parent, planes_switch, _, planes_tags),) = [
    x for x in callback.switches if x[2] == planes and set(x[3]) == {"F32", "F64"}
]
channel_arm = (*event_parent, (event_switch, event_tags["Channel"]))
# Charon's normal early return puts the gate match after the event switch.
gate_planes = (
    captured_arg(perform, planes.args[0]) == root(reset.args[0])
    and planes.path == planes_parent == event_parent
    and callback.position[event_switch] < callback.position[planes.sid]
    and (channel_arm, "return", application) in callback.exits
)
for variant in ("F32", "F64"):
    gate = callback.one(exact("cpu", "kernels", "apply_gate_" + variant.lower()))
    gate_planes = gate_planes and (
        gate.path == (*planes_parent, (planes_switch, planes_tags[variant]))
        and tuple(root(x) for x in gate.args)
        == (("deref", field(planes, 0)), ("deref", field(planes, 1)), ("deref", field(event, 0)))
        and gate.dest == 0
    )


seed_source, _, _ = outgoing(run, seed)
branch_same_frame = captured_arg(perform, application.args[0]) == root(reset.args[0])
schedule_seed = captured_arg(perform, application.args[5])
seed_origin = field(seed_source, 0)
(seedwrite,) = [v for _, a, v in run.writes if a == schedule_seed]
request_fn = funcs[exact("trajectory", "run_cpu")]
# Check the source operand too. Matching only the mutable destination permits
# resetting to zero or to a previous shot instead of the caller's vector.
request_type = types[adt_of(request_fn["signature"]["inputs"][0])]["kind"]["Struct"]
request_fields = {f["name"]: i for i, f in enumerate(request_type)}
options = request_fields["options"]
option_fields = {
    f["name"]: i for i, f in enumerate(types[adt_of(request_type[options]["ty"])]["kind"]["Struct"])
}
assert reset.args[1] == field(field(("arg", 1), options), option_fields["initial_state"])
assert root(schedule.args[1]) == ("deref", field(("arg", 1), request_fields["applications"]))
gates_read = root(schedule.args[0])
assert gates_read[0] == "deref" and isinstance(gates_read[1], Call)
assert names[gates_read[1].fid] == ("qulomb_core", "circuit", "<impl>", "gates")
assert root(gates_read[1].args[0]) == ("deref", field(("arg", 1), request_fields["circuit"]))
# The boundary getter and the channel arm must project the same application
# type at the current position. Resolve both fields from the LLBC declaration.
assert isinstance(schedule.args[2], Aggregate)
getter = Routine(closure("run_cpu", schedule.args[2].ty))
(forward,) = getter.calls
assert names[forward.fid] == (*names[exact("trajectory", "run_cpu")], "<impl>", "call")
assert forward.args[1] == ("arg", 2)
getter_input = loaded(funcs[forward.fid]["signature"]["inputs"][1], vals)["Adt"]
(app_ref,) = getter_input["generics"]["types"]
app_type = adt_of(loaded(app_ref, vals)["Ref"][1])
event_arg = loaded(funcs[perform_id]["signature"]["inputs"][1], vals)["Adt"]
(scheduled_type,) = event_arg["generics"]["types"]
assert adt_of(loaded(scheduled_type, vals)["Adt"]["generics"]["types"][1]) == app_type
app_fields = {f["name"]: i for i, f in enumerate(types[app_type]["kind"]["Struct"])}
current = ("read", ("deref", event))
assert Routine(forward.fid).exits == [((), "return", field(current, app_fields["after_gate"]))]
assert root(application.args[3]) == (
    "deref",
    field(("read", ("deref", field(event, 0))), app_fields["channel"]),
)
precision_read = application.args[4]
assert precision_read[0] == "read" and precision_read[1][0] == "deref"
assert captured_arg(perform, Ref("Shared", precision_read[1])) == field(
    field(slot(1), options), option_fields["precision"]
)
seed_from_input = seedwrite == seed_origin and seed.args == (
    field(("arg", 1), request_fields["seed"]),
)
admission = run.one(exact("trajectory", "validate_request"))
assert stage_then(run, admission, seed)
assert not any(under(seed.path, p) for p in run.loop_roots)
assert under(schedule.path, outgoing(run, seed)[1])
shared_word = root(terminal.args[1]) == schedule_seed and seed_from_input
committed = root(terminal.args[0]) == root(reset.args[0]) and branch_same_frame
committed = committed and captured_arg(perform, application.args[1]) != root(reset.args[0])

tok, _, _ = outgoing(run, terminal)
key_flow = insert.args[1] == field(tok, 0)
owned_count = referent_value(run, insert, insert.args[0])
successes = [
    (p, v.fields[0])
    for p, why, v in run.exits
    if why == "return"
    and isinstance(v, Aggregate)
    and v.variant is not None
    and tag_sum(v.ty, v.variant) == "Ok"
]
(loop_return,) = [
    (p, row) for p, row in successes if any(under(p, branch) for branch in run.loop_roots)
]
(outside_return,) = [
    (p, row) for p, row in successes if not any(under(p, branch) for branch in run.loop_roots)
]
(next_shot,) = [
    c
    for c in run.calls
    if final_name(c) == "next" and any(under(c.path, branch) for branch in run.loop_roots)
]
((loop_p, next_case, _, cases),) = [x for x in run.switches if x[2] == next_shot]
exhausted = (*loop_p, (next_case, cases["None"]))
iterator = named(run, "into_iter")
(convert,) = [
    c
    for c in run.calls
    if names.get(c.fid) == ("core", "convert", "num", "ptr_try_from_impls", "<impl>", "try_from")
]
(mapped,) = [c for c in run.calls if final_name(c) == "map_err" and c.args[0] == convert]
bound, _, _ = outgoing(run, mapped)
(rng,) = iterator.args
assert isinstance(rng, Aggregate)
iterator_owner = root(next_shot.args[0])
locals_ = request_fn["body"]["Structured"]["locals"]["locals"]
range_ty = loaded(locals_[iterator.dest]["ty"], vals)["Adt"]
usize = {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
exact_shot_range = (
    convert.args == (field(("arg", 1), request_fields["shots"]),)
    and stage_then(run, mapped, admission)
    and stage_then(run, admission, iterator)
    and names[iterator.fid] == ("core", "iter", "traits", "collect", "<impl>", "into_iter")
    and types[rng.ty]["item_meta"]["lang_item"] == "Range"
    and rng.ty == range_ty["id"]
    and [loaded(t, vals) for t in range_ty["generics"]["types"]] == [usize]
    and rng.fields == (0, field(bound, 0))
    and next_shot.path == loop_p == shot_loop
    and iterator.path == shot_loop[:-1]
    and iterator_owner[0] == "slot"
    and [(p, v) for p, a, v in run.writes if a == iterator_owner] == [(iterator.path, iterator)]
    and all(slot(c.dest) != iterator_owner for c in run.calls)
    and reset.path == shot_loop
    and run.position[next_case] < run.position[reset.sid]
)
publish_counts = (
    loop_return[0] == exhausted
    and loop_return[1].fields == (owned_count,)
    and outside_return[1].fields != (owned_count,)
    and isinstance(owned_count, Call)
    and names[owned_count.fid][-3:] == ("vec", "<impl>", "new")
)


# The published terminal read must stay on the committed frame, not merely
# on the same storage. Screen out an extra effect in the enclosing shot loop.
branch = ("core", "result", "<impl>", "branch")
residual = ("core", "result", "<impl>", "from_residual")
shot_effects = closed_effects(
    run,
    ("core", "iter", "range", "<impl>", "next"),
    ("qulomb_core", "circuit", "<impl>", "gates"),
    *(names[c.fid] for c in (reset, schedule, terminal, insert)),
    *(branch,) * 4,
    *(residual,) * 4,
    at=shot_loop,
)

check_commit = Routine(exact("trajectory", "apply_channel"))
select_f = exact("trajectory", "select_and_collapse")
(pick_f32, pick_f64) = check_commit.at(select_f)
assert pick_f32.args[1] == pick_f64.args[1] and isinstance(pick_f32.args[1], Aggregate)
chooser = Routine(closure("apply_channel", pick_f32.args[1].ty))
pick = chooser.one(exact("trajectory", "select_branch"))
chooser_word = pick_f32.args[1].fields[0].owner == ("deref", ("arg", 6)) and root(pick.args[1]) == (
    "deref",
    ("field", ("read", ("deref", ("arg", 1))), 0),
)

chooser_word = (
    chooser_word
    and len(pick_f32.args[1].fields) == 1
    and closed_effects(chooser, names[pick.fid])
    and chooser.exits == [((), "return", pick)]
)

# Full commit/terminal ABI semantics are outside this skeleton: consume
# the actual callback receiver fields and success-only copies in both variants.
side_checks = []
state_parts = [q for q in check_commit.calls if names.get(q.fid, ())[-1:] == ("parts_mut",)]
assert len(state_parts) == 2
assert [root(q.args[0]) for q in state_parts] == [
    ("deref", ("arg", 1)),
    ("deref", ("arg", 2)),
]
sched = Routine(exact("density", "try_schedule"))
event_performs = [
    q
    for q in sched.calls
    if q.fid is None and isinstance(q.args[0], Ref) and q.args[0].owner == ("deref", ("arg", 4))
]
assert len(event_performs) == 2
assert [tag_sum(e.ty, e.variant) for q in event_performs for e in q.args[1].fields] == [
    "Channel",
    "Gate",
]
scheduler_residuals = all((res := aborts(sched, c)) and res[0] for c in event_performs)
egress = Routine(exact("trajectory", "terminal_outcome"))
(live_parts,) = [q for q in egress.calls if names.get(q.fid, ())[-1:] == ("parts",)]
assert root(live_parts.args[0]) == ("deref", ("arg", 1))
terminal_planes = []
for precision in ("f32", "f64"):
    fn = exact("trajectory", "sample_terminal_" + precision)
    event = egress.one(fn)
    phase = Routine(fn)
    sample = phase.one(exact("trajectory", "sample_terminal"))
    assert root(sample.args[1]) == ("deref", ("arg", 3))
    assert tuple(x.owner for x in sample.args[2].fields) == tuple(
        ("deref", ("arg", i)) for i in (1, 2)
    )
    terminal_planes.append(
        [root(x) for x in event.args]
        == [("deref", field(live_parts, 0)), ("deref", field(live_parts, 1)), ("deref", ("arg", 2))]
    )

for precision, wrapper in zip(("f32", "f64"), (pick_f32, pick_f64), strict=True):
    owner = root(wrapper.args[2])
    (visit,) = [v for _, a, v in check_commit.writes if a == owner and isinstance(v, Aggregate)]
    assert arg_pointee(6) not in addresses(visit.fields)
    assert [x.owner for x in visit.fields[:4]] == [
        ("deref", field(p, i)) for p in state_parts for i in (0, 1)
    ]
    worker = Routine(closure("apply_channel", visit.ty))
    apply = worker.one(exact("trajectory", "apply_kraus_" + precision))
    norm = worker.one(exact("trajectory", "normalize_" + precision))
    copies = [q for q in worker.calls if names.get(q.fid, ())[-1:] == ("copy_from_slice",)]
    reim = [(root(c.args[0]), root(c.args[1])) for c in copies]

    def cap(pos: int) -> tuple[Any, ...]:
        """Identify one borrowed plane in the concrete visit closure."""
        return ("deref", ("field", ("read", ("deref", ("arg", 1))), pos))

    copy = ("core", "slice", "<impl>", "copy_from_slice")
    worker_effects = closed_effects(
        worker, names[apply.fid], names[norm.fid], branch, branch, residual, residual, copy, copy
    )
    side_checks.append(
        worker_effects
        and stage_then(worker, apply, norm)
        and len(copies) == 2
        and all(stage_then(worker, norm, c) for c in copies)
        and reim == [(cap(0), cap(2)), (cap(1), cap(3))]
        and tuple(root(x) for x in norm.args[:2]) == (cap(2), cap(3))
        and tuple(root(x) for x in apply.args[:4]) == tuple(map(cap, range(4)))
        and norm.args[2] == field(outgoing(worker, apply)[0], 0)
    )

done = aborts(run, insert)
next_shot_only_if_inserted = bool(
    done
    and done[0]
    and [p for p, why, _ in run.exits if under(p, shot_loop) and why == ("Continue", 0)]
    == [done[1]]
)
# Confirm the reached count insertion branch uses the same owner and key
# in the actual Vec calls. The Rust standard library behavior remains a premise.
counter = Routine(exact("trajectory", "increment_count"))
search = named(counter, "binary_search_by_key")
indexed = named(counter, "index")
indexed_mut = named(counter, "index_mut")
reserve = named(counter, "try_reserve_exact")
new_row = named(counter, "insert")
assert root(search.args[0]) == ("deref", named(counter, "deref"))
assert root(search.args[1]) == slot(2)
(count_key,) = [
    x
    for _, why, x in Routine(closure("increment_count", search.args[2].ty)).exits
    if why == "return"
]
assert count_key == ("read", field(("deref", field(("arg", 2), 0)), 0))
assert all(
    root(q.args[0]) == ("deref", ("arg", 1)) for q in (indexed, indexed_mut, reserve, new_row)
)
assert indexed.args[1] == indexed_mut.args[1] == new_row.args[1] == field(search, 0)
assert new_row.args[2].fields == (("arg", 2), 1) and reserve.args[1] == 1
(existing_add,) = [
    q
    for q in counter.calls
    if final_name(q) == "checked_add" and q.args == (field(("read", ("deref", indexed)), 1), 1)
]
reserved = named(counter, "map_err")
assert reserved.args[0] == reserve and stage_then(counter, reserved, new_row)
(existing_ok,) = [
    q for q in counter.calls if final_name(q) == "ok_or_else" and q.args[0] == existing_add
]
assert stage_then(counter, existing_ok, indexed_mut)
assert [(a, v) for _, a, v in counter.writes if a == field(("deref", indexed_mut), 1)] == [
    (field(("deref", indexed_mut), 1), field(outgoing(counter, existing_ok)[0], 0))
]

# The existing pure PRNG leaf is connected through the reached caller's
# concrete mutable cursor. Only integer/cast operands are projected;
# the field relation does not interpret arbitrary floating-point values.
native_draw = exact("cpu", "sampling", "next_random")
native_step = exact("cpu", "sampling", "advance_rng")
step = Routine(native_step)
(mul,) = [c for c in step.calls if names.get(c.fid, ())[-1:] == ("wrapping_mul",)]
(add,) = [c for c in step.calls if names.get(c.fid, ())[-1:] == ("wrapping_add",)]
assert len(step.calls) == 2 and mul.args[0] == ("arg", 1) and add.args[0] == mul
assert [x for _, why, x in step.exits if why == "return"] == [add]
factor, bump = mul.args[1], add.args[1]
arg_cursor = ("deref", ("arg", 1))
draw = Routine(native_draw)
advance = draw.one(native_step)
assert len(draw.calls) == 1 and advance.args == (("read", arg_cursor),)
assert [x for _, dest, x in draw.writes if dest == arg_cursor] == [advance]
(ret,) = [x for _, why, x in draw.exits if why == "return"]
op, num, den = ret
assert op == "Div" and num[0] == den[0] == "f64"
shrop, word, shift = num[1]
shlop, unity, scale = den[1]
assert (shrop, word, shlop, unity) == ("Shr", advance, "Shl", 1)
assert all(type(n) is int and 0 <= n < 2**64 for n in (factor, bump))
assert all(type(n) is int and 0 <= n < 64 for n in (shift, scale))
# The caller must see the word update, not merely the same borrowed address
# at the call. In particular, none of these wrapper bodies may restore it.
application_closed = closed_effects(
    check_commit,
    ("qulomb_core", "simulator", "density", "<impl>", "operators"),
    ("core", "slice", "<impl>", "len"),
    ("core", "slice", "<impl>", "get_mut"),
    ("core", "option", "<impl>", "ok_or_else"),
    branch,
    residual,
    *(names[c.fid] for c in (pick_f32, pick_f64, *state_parts)),
    *(("alloc", "str", "<impl>", "to_owned"),) * 4,
)
admit_weights = named(check_commit, "ok_or_else")
(weights_ok, success_path) = aborts(check_commit, admit_weights)
((precision_sid, precision_tags),) = [
    (s, tags) for p, s, v, tags in check_commit.switches if p == () and v == ("arg", 5)
]
application_closed = (
    application_closed
    and not check_commit.loop_roots
    and all(
        arg_pointee(6) not in addresses(c.args)
        for c in check_commit.calls
        if c not in (pick_f32, pick_f64)
    )
    and weights_ok
    and check_commit.position[success_path[-1][0]] < check_commit.position[precision_sid]
    and all(
        wrapper.dest == 0 and wrapper.path[0] == (precision_sid, precision_tags[kind])
        for wrapper, kind in ((pick_f32, "F32"), (pick_f64, "F64"))
    )
)

visit = Routine(select_f)
(pick_weights,) = [c for c in visit.calls if c.fid is None and c.args[0] == ("arg", 2)]
# The other indirect calls are to the disjoint visit closure. By Rust's
# ownership rules the by-value FnOnce closure can be called at most once.
# Its body and capture above restrict it to the caller's cursor.
assert all(
    c.fid is not None or c == pick_weights or root(c.args[0]) == arg_pointee(3) for c in visit.calls
)
assert aborts(visit, pick_weights)[0]
assert all(
    under(path, pick_weights.path)
    for path, why, v in visit.exits
    if why == "return" and isinstance(v, Aggregate) and tag_sum(v.ty, v.variant) == "Ok"
)

terminal_closed = closed_effects(
    egress,
    names[live_parts.fid],
    *(names[exact("trajectory", "sample_terminal_" + p)] for p in ("f32", "f64")),
    *(branch,) * 2,
    *(residual,) * 2,
    *(("core", "convert", "num", "ptr_try_from_impls", "<impl>", "try_from"),) * 2,
    *(("core", "result", "<impl>", "map_err"),) * 2,
)
terminal_sampler = exact("trajectory", "sample_terminal")
((term_parent, term_switch, _, term_tags),) = [
    event for event in egress.switches if event[2] == live_parts
]
double_path = (*term_parent, (term_switch, term_tags["F64"]))
conversion_widths = set()
terminal_key_flow = True
for precision in ("f32", "f64"):
    variant = exact("trajectory", "sample_terminal_" + precision)
    event = egress.one(variant)
    # The f64 arm returns from terminal_outcome before the later f32
    # continuation. Neither arm can drop the other arm into a second draw.
    assert event.path == (double_path if precision == "f64" else term_parent)
    assert not egress.loop_roots
    sample_branch, _, _ = outgoing(egress, event)
    (cast,) = [
        c
        for c in egress.calls
        if c.path == event.path
        and names.get(c.fid)
        == ("core", "convert", "num", "ptr_try_from_impls", "<impl>", "try_from")
    ]
    cast_sig = funcs[cast.fid]["signature"]
    assert [loaded(t, vals) for t in cast_sig["inputs"]] == [
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]
    cast_result = loaded(cast_sig["output"], vals)["Adt"]
    assert [tag_sum(cast_result["id"], i) for i in (0, 1)] == ["Ok", "Err"]
    unsigned = loaded(cast_result["generics"]["types"][0], vals)["Scalar"]["Integer"]["Unsigned"]
    conversion_widths.add(int(unsigned.removeprefix("U")))
    (mapped_key,) = [
        c
        for c in egress.calls
        if c.path == event.path and names.get(c.fid) == ("core", "result", "<impl>", "map_err")
    ]
    failure = mapped_key.args[1]
    assert isinstance(failure, Aggregate) and failure.fields == ()
    (error_fn,) = [
        i
        for i, n in names.items()
        if i in funcs
        and n
        == ("qulomb_core", "simulator", "trajectory", "terminal_outcome", "<impl>", "call_once")
        and adt_of(funcs[i]["signature"]["inputs"][0]) == failure.ty
    ]
    error_body = Routine(error_fn)
    ((error_path, error_exit, error_value),) = error_body.exits
    assert (
        closed_effects(error_body)
        and error_path == ()
        and error_exit == "return"
        and isinstance(error_value, Aggregate)
        and error_value.ty == adt_of(funcs[error_fn]["signature"]["output"])
        and tag_sum(error_value.ty, error_value.variant) == "ResourceSizeOverflow"
    )
    terminal_key_flow = (
        terminal_key_flow
        and cast.args == (field(sample_branch, 0),)
        and stage_then(egress, event, cast)
        and mapped_key.args[0] == cast
        and egress.position[cast.sid] < egress.position[mapped_key.sid]
        and mapped_key.dest == 0
        and [v for p, why, v in egress.exits if p == event.path and why == "return"] == [mapped_key]
    )
    phase = Routine(variant)
    sample = phase.one(terminal_sampler)
    terminal_closed = (
        terminal_closed
        and closed_effects(phase, names[terminal_sampler], ("core", "slice", "<impl>", "len"))
        and [v for _, why, v in phase.exits if why == "return"] == [sample]
    )

for entry in ("select_branch", "sample_terminal"):
    consumer = Routine(exact("trajectory", entry))
    use = consumer.one(native_draw)
    assert root(use.args[0]) == arg_pointee(2)
    total = named(consumer, "finish")
    (consumption_loop,) = [p for p in consumer.loop_roots if under(use.path, p)]
    (next_row,) = [
        c for c in consumer.calls if c.path == consumption_loop and final_name(c) == "next"
    ]
    ((parent, end, _, end_tags),) = [x for x in consumer.switches if x[2] == next_row]
    assert parent == consumption_loop and (end, end_tags["None"]) in use.path
    (finite,) = [c for c in consumer.calls if final_name(c) == "is_finite" and c.args == (total,)]
    assert (
        bool_arm(finite.dest, True, consumer) in use.path
        and bool_arm(compare_zero("Le", total, consumer), False, consumer) in use.path
    )
    # The draw subtree terminates this invocation. Only the nested
    # terminal walk may continue its own loop; it cannot return to the draw.
    assert any(path == use.path and why == "return" for path, why, _ in consumer.exits)
    assert all(
        why != ("Continue", 0)
        or any(under(path, loop) and under(loop, use.path) for loop in consumer.loop_roots)
        for path, why, _ in consumer.exits
        if under(path, use.path)
    )
    # These routines reach the caller's u64 only through next_random.
    # No projected stores, and all other operands (including nested
    # closure captures) must be disjoint from that place.
    assert all(p[0] == "slot" for _, p, _ in consumer.writes)
    for c in consumer.calls:
        if c != use:
            assert arg_pointee(2) not in addresses(c.args), "extra selector/terminal cursor escape"


facts = [
    shared_word and chooser_word and callback_effects,
    application_closed and terminal_closed,
    committed and shot_effects and callback_effects and all(side_checks) and all(terminal_planes),
    terminal_key_flow and key_flow and publish_counts,
    stage_then(run, reset, schedule, direct=True),
    stage_then(run, schedule, terminal, direct=True) and scheduler_residuals,
    stage_then(run, terminal, insert, direct=True),
    next_shot_only_if_inserted,
    gate_planes,
    exact_shot_range,
]
print("import CpuShotController")
print("namespace NativeCpuShotController")
print(
    "def actual : CpuShotController.Route := ⟨"
    + ", ".join("true" if v else "false" for v in facts)
    + "⟩"
)
print(f"def prngStep (seed : BitVec 64) : BitVec 64 := seed * {factor}#{64} + {bump}#{64}")
print("def drawOperands (seed : BitVec 64) : Nat × Nat :=")
print(f"  ((prngStep seed).toNat / 2^{shift}, 2^{scale})")
(key_width,) = conversion_widths
print(f"def terminalKeyBits : Nat := {key_width}")
print("end NativeCpuShotController")
