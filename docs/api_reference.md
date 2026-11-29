# Python API reference

Generate a local HTML reference from the docstrings and type annotations of
`qulomb` and `qulomb_quri`:

```bash
just build-api-docs
uv run --no-sync python -m http.server 8000 --directory build/api
```

Open `http://localhost:8000` to browse both packages. Stop the server with Ctrl-C.
First complete the [source setup](../CONTRIBUTING.md#setup-and-build), using
ordinary Rust/uv tools or the optional Nix environment. Run from the repository root.

The recipe selects Python 3.13, uses the tracked `uv.lock`, installs the `docs`
dependency group and QURI extra, and builds/installs the native extension through
the existing uv/maturin project build. An existing up-to-date environment and
native build are reused. No GPU execution is required. Python 3.14 QURI dependency
availability remains a separate [distribution limitation](distribution.md).

The generator is [pdoc](https://pdoc.dev/docs/pdoc.html), locked in `uv.lock`.
It documents the objects exported in each root package's `__all__`, including
their public methods and attributes. Implementation submodules, private helpers,
native bridge classes, `qulomb_reference`, Rust API docs, and developer documents
are excluded. Source-code panels are disabled to keep internal implementation
details out of the reference. `Circuit` and `StateVector` are obtained from the
builder and simulator rather than constructed directly.

Generated HTML and its search index live in `build/api/`, covered by the existing
`/build/` Git ignore rule. They are local, disposable output: do not commit or
publish them. The recipe overwrites the current pages; remove `build/api/` before
rebuilding if inspecting output left by a different generator or module selection.

`just check-python` (and therefore `just check`) includes `build-api-docs`.
Dependency, native import, rendering, and pdoc warning failures return a nonzero
exit status. This command generates local documentation.

For usage examples, see the [user guide](user_guide.md) and
[compatibility matrix](compatibility.md).
