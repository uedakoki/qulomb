# Python API リファレンス / Python API reference

[日本語サイト](https://uedakoki.github.io/qulomb/ja/api/index.html) · [English site](https://uedakoki.github.io/qulomb/en/api/index.html)

## ローカルで生成する

[ソースのセットアップ](../CONTRIBUTING.ja.md#セットアップとビルド)を済ませ、リポジトリのルートで
次のコマンドを実行します。`qulomb` と `qulomb_quri` の公開 API を確認するには
`http://localhost:8000` を開きます。Ctrl-C でサーバーを停止します。

生成には Python 3.13、`uv.lock`、`docs` グループ、`quri` extra を使います。GPU の実行は不要です。
`build/api/` の HTML は手元で確認するための出力です。コミットや公開の対象から外してください。

## Generate a local reference

After [source setup](../CONTRIBUTING.md#setup-and-build), run these commands from
the repository root to generate HTML from the docstrings and type annotations
of `qulomb` and `qulomb_quri`.

```bash
just build-api-docs
uv run --no-sync python -m http.server 8000 --directory build/api
```

Open `http://localhost:8000` to browse both packages. Stop the server with Ctrl-C.
The recipe selects Python 3.13, uses the tracked `uv.lock`, installs the `docs`
dependency group and QURI extra, and builds/installs the native extension through
the existing uv/maturin project build. An existing up-to-date environment and
native build are reused. No GPU execution is required. See the [distribution guide](distribution.md)
for the supported Python versions and wheel targets.

The generator is [pdoc](https://pdoc.dev/docs/pdoc.html), locked in `uv.lock`.
It documents the objects exported in each root package's `__all__`, including
their public methods and attributes. The reference omits private helpers, implementation
submodules, native bridge classes and source-code panels. For the optional QURI VM adapter,
see `qulomb_quri.vm.QulombSimulator` in the [QURI guide](https://uedakoki.github.io/qulomb/en/quri.html#general-samplers).
The builder returns a `Circuit` and the simulator returns a `StateVector`.

Generated HTML and its search index live in `build/api/`, covered by the existing
`/build/` Git ignore rule. They are local, disposable output: do not commit or
publish them. The recipe overwrites the current pages; remove `build/api/` before
rebuilding if inspecting output left by a different generator or module selection.

`just check-python` (and therefore `just check`) includes `build-api-docs`.
Dependency, native import, rendering, and pdoc warning failures return a nonzero
exit status. This command generates local documentation.

For usage examples, see the [user guide](user_guide.md) and
[compatibility matrix](compatibility.md). See the [formal specification index](../verification/README.md)
for the definitions and theorems that describe observable behavior.
