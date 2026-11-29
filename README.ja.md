# Qulomb

[English](README.md) | 日本語

Qulomb は量子回路向けの実験的で移植性のある GPU 状態ベクトルシミュレーターです。
最初の評価対象は Apple Silicon / Metal です。
[CubeCL](https://github.com/tracel-ai/cubecl) によってバックエンドの移植性を確保し、
オプションで [QURI Parts](https://github.com/QunaSys/quri-parts) アダプターを提供します。
CUDA を必須としない GPU シミュレーションを探求することが目標です。
バックエンドを明示的に選択し、CubeCL のすべての対象でのサポートを約束するものではありません。

Qulomb はプレアルファ段階で、まだ PyPI に公開していません。リポジトリからビルドするか、
ローカルの候補 wheel をインストールしてください。リリースまでに API や性能が変わる可能性があり、
API の安定性は保証しません。

初回 wheel リリースは Apple Silicon 向けに、通常の CPython 3.12 / 3.13（cp312/cp313）で
CPU、Metal、オプションの QURI extra を使える構成で準備しています。
候補は macOS 27.0 で検証しました。古い macOS と macOS 27.0.1 は未検証です。
Python 3.14 は上流の Qulacs wheel を待つため初回 QURI 評価では延期しており、
保持している cp314 wheel は未公開の検証用 artifact です。
[対応環境とローカル wheel のインストール方法](docs/distribution.md)を参照してください。Qulomb はまだ PyPI では配布していません。

## リポジトリからインストールする

[ソースのセットアップ](CONTRIBUTING.ja.md#前提条件)には Git、Rust/rustup、uv、
ネイティブのコンパイラー・リンカーを使用します。uv が Python 3.13 を選択し、
固定された開発ツールをインストールします。Nix は任意の代替経路です。

```bash
git clone https://github.com/uedakoki/qulomb.git
cd qulomb
uv python install 3.13
uv sync --locked --all-groups --extra quri
uv run --locked --extra quri python examples/bell_state.py
```

Rust 1.99.1、rustfmt、Clippy は `rust-toolchain.toml` で選択します。CPU の MSRV は 1.85 のままです。
前提条件、検証、Rust 編集後の再ビルドは[開発への参加](CONTRIBUTING.ja.md)、
明示的な Metal の利用は[リポジトリからの導入手順](docs/user_guide.ja.md#リポジトリからインストールする)を参照してください。

## CPU で使い始める

```python
from qulomb import CircuitBuilder, Simulator

circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
state = Simulator(device="cpu").run(circuit)

print(state.to_numpy())
print(state.probabilities())
```

Qulomb の量子ビットのインデックスはリトルエンディアンです（`q0` が最下位ビット）。
`Simulator(device="cpu")` の既定の精度は `f32` です。
初期状態、ショット実行、精度、エラー処理、Metal、QURI Parts の例は
[ユーザーガイド](docs/user_guide.ja.md)を参照してください。

## 現在のサポート範囲

現在のサポート範囲は[互換性マトリクス](docs/compatibility.md)から確認できます。
CPU と Metal の `f32` 状態ベクトル実行は正式なサポート対象です。
CPU の `f64` と、明示的に選択する CUDA の `f32` 状態ベクトル実行は実験的な機能です。
バックエンドは明示的に選択し、別のデバイスへ暗黙にフォールバックすることはありません。
QURI extra は core/circuit/rust の `>=0.27.0` を必要とし、現在は `0.27.0` に固定しています。
公開済みの `MeasurementNoise` セレクターの例外は
[ユーザーガイドの既知の制限](docs/user_guide.ja.md#既知の制限)を参照してください。

関連する文書・サンプル:

- [API リファレンスの生成と閲覧](docs/api_reference.md)
- [Python API リファレンス](docs/api_reference.md)
- [QURI Parts の使い方](docs/user_guide.ja.md#quri-parts)
- [サンプル](examples/)
- [再現可能な Apple Silicon の VQE・ノイズワークフロー](docs/apple_silicon_workflows.md)
- [ドキュメント案内](docs/README.md)

## 開発

[ソースのセットアップ](CONTRIBUTING.ja.md#セットアップとビルド)後、リポジトリのコマンドは
`just` を使って実行します。主なコマンドは次のとおりです。

```bash
just test       # CPU-safe tests
just check      # normal quality gates
just test-metal # Metal build, diagnostics, and tests when available
```

開発への参加と検証の規則は[開発への参加](CONTRIBUTING.ja.md)を参照してください。

## ライセンス

Copyright 2026 UEDA, Koki

Qulomb 独自のコードと文書は [Apache-2.0](LICENSE) でライセンスされています。
第三者のコンポーネントには各自のライセンスが適用されます。
[NOTICE](NOTICE) と[第三者に関する通知](THIRD_PARTY_NOTICES.txt)を参照してください。
所有者は将来の配布先に PyPI を選択しています。公開には所有者からの別途の明示的な指示が必要です。
配布物全体のライセンス表現とネイティブコードの再配布条件は引き続き確認中です。
これらの通知は、公開条件がすべて解決済みであることを証明するものではありません。

利用者向け文書は日本語版を原文として編集し、英語版へ翻訳します。
詳細は上記の言語方針を参照してください。

通常の不具合とセキュリティ問題は [GitHub Issues](https://github.com/uedakoki/qulomb/issues) に報告してください。
