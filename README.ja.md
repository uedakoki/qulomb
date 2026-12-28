# Qulomb

[English](README.md) | 日本語

Qulomb は量子回路シミュレーターです。[CubeCL](https://github.com/tracel-ai/cubecl) を使い、
CPU、Apple Silicon の GPU（Metal）、Linux の GPU（CUDA・Vulkan）で計算します。
[QURI Parts](https://github.com/QunaSys/quri-parts) からも利用できます。

[日本語のガイド](https://uedakoki.github.io/qulomb/ja/) · [English guide](https://uedakoki.github.io/qulomb/en/)

Qulomb はプレアルファ段階です。API や性能は変更されることがあり、API の安定性は保証しません。

## PyPI からインストールする

0.1.0a4 の配布対象は通常の CPython 3.12・3.13 です。Apple Silicon（macOS 27.0 以上）では
CPU と Metal、Linux x86_64（glibc 2.28 以上）では CPU・CUDA・Vulkan を同じ wheel に収めます。
0.1.0a3 までの Linux wheel は CPU 専用です。Python 3.14 は今回の配布対象外です。

[PyPI](https://pypi.org/project/qulomb/) でお使いの環境に合う 0.1.0a4 の wheel を確認し、
Python の仮想環境で次のいずれかを実行してください。

```sh
python -m pip install --only-binary=:all: 'qulomb==0.1.0a4'
# QURI Parts 連携も使う場合
python -m pip install --only-binary=:all: 'qulomb[quri]==0.1.0a4'
```

詳しくは[配布ガイド](docs/distribution.md)を参照してください。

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

Rust 1.99.1、rustfmt、Clippy は `rust-toolchain.toml` で選択します。CPU の MSRV は 1.95 です。
前提条件、検証、Rust 編集後の再ビルドは[開発への参加](CONTRIBUTING.ja.md)、
GPU を使う場合は[バックエンドの選択と実行条件](docs/user_guide.ja.md#バックエンドを選ぶ)を参照してください。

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

CPU と Metal の `f32` 状態ベクトル実行は正式なサポート対象です。CPU の `f64` と、
Linux での CUDA・Vulkan の `f32` と `f64` は実験的です。Metal は `f32` のみです。
デバイスを明示的に選びます。指定したデバイスや精度を使えない場合はエラーになります。

Linux の CPU 実行に GPU ドライバーは不要です。CUDA には対応する NVIDIA ドライバーと
実行時ライブラリ、Vulkan にはローダーと GPU の ICD が必要です。
[互換性マトリクス](docs/compatibility.md)で実行条件と制約を確認してください。

`quri` extra は `quri-parts-core`、`quri-parts-circuit`、`quri-parts-rust` の
`>=0.28.0` を要求します。リポジトリでは 3 パッケージとも `0.28.0` に固定しています。

- [Python API リファレンス](https://uedakoki.github.io/qulomb/ja/api/index.html)
- [API リファレンスをローカルで生成する](docs/api_reference.md)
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
配布物全体のライセンス表現とネイティブコードの再配布条件は引き続き確認中です。
これらの通知は、公開条件がすべて解決済みであることを証明するものではありません。

利用者向け文書は日本語版を原文として編集し、英語版へ翻訳します。

通常の不具合とセキュリティ問題は [GitHub Issues](https://github.com/uedakoki/qulomb/issues) に報告してください。

[形式定義と定理の索引](verification/README.md) · [形式検証を追試する](verification/PUBLIC.ja.md)
