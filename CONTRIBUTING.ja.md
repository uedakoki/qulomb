# 開発への参加

[English](CONTRIBUTING.md) | 日本語

Qulomb はプレアルファ段階で、仕様や公開 API が変わる可能性があります。
小さなバグ修正、テスト、文書の改善、対象範囲が明確な機能追加を歓迎します。

## 前提条件

CPU 向けのソース開発には Git、[rustup](https://rustup.rs/)、
[uv](https://docs.astral.sh/uv/getting-started/installation/)（>=0.11.14）、
[just](https://github.com/casey/just#installation)（>=1.51.0）をインストールしてください。
ネイティブ C コンパイラーとリンカーも必要です。例えば Linux では GCC とプラットフォームの
開発用ヘッダー、macOS では Xcode Command Line Tools を使用します。
CPU ビルドには CUDA、Vulkan、GPU SDK は不要です。

`rust-toolchain.toml` は日常の検証用に Rust 1.99.1、rustfmt、Clippy を選択します。
CPU の最小対応 Rust バージョン（MSRV）は **1.95** で、`just test-msrv` で別途検証します。
開発用のバージョン固定によって MSRV が上がることはありません。
`.python-version` は通常の CPython 3.13 を選択します。uv は PATH に `python3.13` がなくても
ダウンロードできます。別の互換インタープリターを使う場合は、`UV_PYTHON` にバージョンまたは
実行ファイルのパスを指定してください。[配布対象](docs/distribution.md)は通常の CPython 3.12・3.13 です。

## セットアップとビルド

Nix シェルに入らず、取得したリポジトリで実行します。

```bash
git clone https://github.com/uedakoki/qulomb.git
cd qulomb
rustup toolchain install 1.99.1 --profile minimal --component rustfmt --component clippy
uv python install 3.13
uv sync --locked --all-groups --extra quri
uv run --locked --extra quri python examples/bell_state.py
```

これにより `.venv` を作成し、ネイティブ拡張をビルドして、固定されたテスト・API 文書・開発ツールを
インストールします。`dev` グループは Ruff 0.17.6、ty 0.0.115、maturin 1.16.0 を提供し、
スキーマ生成器や wheel スモークチェックなどの子プロセスからも利用できるようにします。
分離された PEP 517 バックエンドにも `pyproject.toml` で maturin 1.16.0 の制約を独立に指定しています。
`tool.maturin.locked` は追跡対象の `Cargo.lock` を要求し、`uv --locked` は別途
追跡対象の `uv.lock` を要求します。ビルド・検証コマンドで両ロックを暗黙に更新してはいけません。
別のビルドフロントエンドでも同じ maturin の制約を指定してください。

Python の編集は editable インストールを通じて反映されます。
Rust ソースを編集した後は、Python のテストやサンプルを実行する前に拡張を再ビルドしてください。

```bash
just rebuild
```

以後のコマンドも同じインタープリターと target ディレクトリを使用してください。
`CARGO_TARGET_DIR` で別の Cargo キャッシュを選択できます。通常の CPU の既定値は Cargo の `target/` です。
ホスト上のソースビルドは移植可能な配布用 wheel ではありません。
[wheel 配布の検証](docs/distribution.md)には別の要件があります。

### 任意の Nix 環境

固定された Nix 環境も引き続きサポートします。

```bash
nix develop
uv sync --locked --all-groups --extra quri
just check
```

シェルはネイティブツールを提供し、`target/nix` キャッシュを使用します。
Rust は固定した rust-overlay 経由で同じ `rust-toolchain.toml` から選択します。
macOS では、Nix の Cargo が CubeCL の LLVM ビルドツールに `zstd` を提供します。
このシェルから起動する Cargo は、ビルドスクリプトにライブラリの検索パスが届くよう、
依存クレートにも適用されるホストの `RUSTC_WRAPPER` を無効にします。
どちらのセットアップ経路でも同じ名前の `just` コマンドとプロジェクトのロックを使用します。
ツールを更新するときは、開発用の固定バージョンと Nix 環境の整合性を保ってください。

### worktree のビルド容量

Cargo の既定の `dev` プロファイルと、それを継承する `test` はインクリメンタルコンパイルを無効にし、
行番号テーブルのデバッグ情報だけを保持します。バックトレースのファイル名と行番号を維持しつつ、
生成データを削減します。編集した Rust コードの再ビルドは遅くなる場合があり、
デバッガーで変数を調べるには完全なデバッグ情報が必要です。release と benchmark のプロファイルは変更しません。

一つのセッションで完全なデバッグ情報とインクリメンタルコンパイルを有効にするには、次を実行します。

```bash
CARGO_PROFILE_DEV_DEBUG=2 CARGO_PROFILE_DEV_INCREMENTAL=true just test-rust
# In a Nix shell, use the same variables before nix develop --command just test-rust.
```

同時に使う worktree の `target` ディレクトリと `.venv` は分離してください。
uv の標準依存キャッシュは共有できます。一つの worktree では通常使うツールチェーンと
 target ディレクトリを揃え、`target/` と `target/nix/` の両方に同等のビルドが蓄積するのを避けてください。
MSRV と移植可能な wheel のビルド用ディレクトリは、引き続きそれぞれの分離要件のために使用します。

この既定設定はディスク容量の上限を設けず、既存の生成ファイルも削除しません。
worktree が不要になったら、変更と必要な wheel・研究 artifact を保護してから生成データと一緒に削除してください。
Git の clean 状態では ignored ファイルの存在は確認できません。

## 利用者向けサイトのプレビュー

リポジトリのルートで次を実行し、`http://127.0.0.1:8000/qulomb/` を開きます。

```bash
preview="$(mktemp -d)"
just build-user-site "$preview/qulomb"
python3 -m http.server --bind 127.0.0.1 --directory "$preview" 8000
```

生成にはビルド環境と CPython 3.13 を使います。出力先には新しいディレクトリを指定してください。
uv が一時環境に [文書用の依存関係](docs/site/requirements.txt) を導入します。
日本語の[原稿](docs/site/ja/index.md)と[英訳](docs/site/en/index.md)を一緒に更新し、
両言語で節の ID を揃えます。API は手元のソースから、図は `docs/site/figures/` から読み込みます。
CSV の `build` は測定に使用したビルドの識別名です。配布バージョンを示すものではありません。

## テストと検証

```bash
just fmt           # apply Python and Rust formatting
just fmt-check     # verify formatting
just lint          # Ruff and Clippy
just typecheck     # public Python types
just test          # CPU-safe Python and Rust tests
just check-docs    # local links and document contracts
just build-api-docs
just check         # complete ordinary quality gate, including wheel smoke and docs
```

変更箇所に最も近いテストを実行し、レビューを依頼する前に `just check` を実行してください。
文書だけの変更には `git diff --check` と `just check-docs` を使用できます。
生成 HTML は ignored の `build/api/` 配下でローカルに保持してください。

任意の高速な Git フックも、Nix を必須とせず同じツールを使用します。

```bash
uv tool run pre-commit install
uv tool run pre-commit run --all-files
```

追加の任意ゲート（`just test-msrv`、`just dependency-matrix`、`just audit-dependencies`、
`just lint-workflows`）は、cargo-deny、pip-audit、actionlint、shellcheck など、それぞれのツールを使います。
これらは CPU ソースビルドの前提条件ではなく、毎回の `just check` にも含まれません。

NumPy の上限 `numpy<2.6` は wheel の `quri` extra で宣言します。
`just dependency-matrix` は QURI Parts の下限版と最新版の検査で NumPy の版を
別途指定せず、`current` では `uv.lock` に従います。Qulomb 単体にはこの上限を設けません。

0.1.0a5 の公開用 CI では、2027 年 1 月 2 日 0 時（日本時間）まで、QURI 構成で
Pillow 13.0.0 の [CVE-2026-137940](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
だけが検出された場合に限り、`quality` と `release-candidate` が警告を出して続行します。
Qulomb の実装と利用例では、対象となる `ImageMath` 演算を直接使っていません。
この版の Pillow をロックした配布候補も同時刻に失効します。
通常の `just audit-dependencies` と定期監査では、この指摘も失敗として扱います。

## 任意の Metal 検証

GitHub Actions の `quality` は CPU テストを実行し、Metal に関係する変更と手動実行では
macOS の `metal_build` で Metal 対応のテストをコンパイルします。
ホスト環境では GPU を使用しないため、検証結果の Metal 実行状態は `not-run` です。
Metal の動作を変更した場合は、同じコミットを実機で検証し、結果を PR に記載してください。
リリース候補の検証では、実機 Mac で通常の Metal テストと 25 量子ビットのテストの両方を実行します。

Metal には Apple Silicon Mac と MSL 3.2 対応のネイティブ SDK・ランタイムが必要です。
どちらのセットアップ経路でも、明示的にビルドして検証してください。

```bash
just test-metal
uv run --no-sync python examples/quri_estimator_helpers.py --vqe --device metal --precision f32 --iterations 2 --measured-runs 1
```

`test-metal` は Metal feature を有効にして再ビルドし、doctor の状態が `available` であることを要求してから、
Python と Rust の Metal テストを実行します。`UV_PYTHON` と既存の `CARGO_TARGET_DIR` を尊重し、
後者が未設定ならキャッシュに `target/dev` を使用します。Nix シェルでは `target/nix` を維持します。
Metal ビルド後は `uv run --no-sync` を使い、通常の CPU 同期で置き換わるのを防いでください。
`just test` は意図的に Metal を利用不可にするため、GPU の動作成功を示しません。
[Apple Silicon の例](docs/apple_silicon_workflows.md)を参照してください。

## Linux で CUDA・Vulkan を検証する

Linux x86_64 で [GPU の実行条件](docs/user_guide.ja.md#バックエンドを選ぶ)を確認し、
リポジトリのルートで両方の機能を有効にします。CPU ビルドに戻すときは `just rebuild` を実行します。

```bash
uv sync --locked --all-groups --extra quri --reinstall-package qulomb \
  --config-setting=build-args=--features=cuda,vulkan
```

それぞれの GPU でテストを実行します。Vulkan は `vulkaninfo --summary` で確認した物理 GPU の
`deviceName` と完全に一致する名前を指定してください。GPU 対応の拡張を維持するため、`--no-sync` を使います。

```bash
QULOMB_TEST_PRECISION_DEVICES=cuda uv run --no-sync pytest tests/quri/test_simulation_precision.py
export QULOMB_VULKAN_ADAPTER='NVIDIA GeForce RTX 4070 SUPER'
QULOMB_TEST_PRECISION_DEVICES=vulkan uv run --no-sync pytest tests/quri/test_simulation_precision.py
```

`test_vm` は `quri-vm` を使います。追加の依存を用意できない場合は、各コマンドの末尾に
`-k 'not test_vm'` を追加し、VM の検証を省いたことを記録してください。
CPU、CUDA、Vulkan の結果は個別に記録し、未実施の実機検証も明記してください。

## プルリクエストと生成ファイル

問題、対象範囲、関連するテストと結果、実施できなかったプラットフォーム検証を説明してください。
コミットタイトルは gitmoji 付きの conventional commit 形式とし、本文に変更の説明を短く記載します。
会話、開発者向け文書、Issue / PR / review の内容、CI の要約は日本語で記述します。
利用者向け文書とこの参加ガイドは日本語版を原文とし、日本語版を先に編集して同じ変更内で英語に翻訳します。
コード識別子、コメント、コード内の API 文書は英語を維持します。技術名と、引用するコード・ログは原文を保ちます。

[形式定義と定理の索引](verification/README.md)から対象の定義と定理を確認します。
観測可能な動作を変更するときは、対応する形式仕様、公開文書、回帰テストを更新してください。
[形式検証の手順](verification/PUBLIC.ja.md)に検証の範囲と前提条件を示します。
[ユーザーガイド](docs/user_guide.ja.md)と [API リファレンス](docs/api_reference.md)は、
使い方と文書への入口です。

ゲートカタログの変更では `schemas/quri_gate_compatibility.json` を編集してから、次を実行します。

```bash
just generate-gate-compatibility
just check-gate-compatibility
```

生成対象は `python/qulomb_quri/_generated_gate_compatibility.py` と
`docs/site/{ja,en}/compatibility.md` の表です。生成部分は直接編集しないでください。
生成器には固定された Ruff フォーマッターが必要です。
追跡対象のベンチマーク出力には、入力、コマンド、ソースのリビジョン、ベースラインを更新する理由を含めてください。

通常の不具合とセキュリティ問題は [GitHub Issues](https://github.com/uedakoki/qulomb/issues) に報告してください。
