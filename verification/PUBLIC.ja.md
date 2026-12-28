# 形式検証を追試する

[English](PUBLIC.md) · [形式定義と定理の索引](README.md)

## Lean で定理を検査する

just、Bash、Python 3.12 以降、Rust を用意し、[Lean 4.36.0](pair-index/lean-toolchain) を
`PATH` に追加します。リポジトリのルートで実行します。

```sh
just verify-specs
```

[Lean の検査スクリプト](check_lean.sh)は一部の Rust・Python ソースから式を抽出し、
指定した定義と定理を検査します。必要な宣言が欠けている場合や Lean が警告を出した場合は失敗します。
例えば、振幅ペアの添字は [`PairIndex.pair_spec`](pair-index/PairIndex.lean) で確認できます。

## Linux x86_64 で Rust の実装を検査する

rustup、curl、GNU tar、sha256sum、sed と C/C++ のビルド環境を用意します。
初回だけネットワークに接続して次を実行します。既定の作成先は `target/kani-0.68-env` です。
既存のディレクトリは上書きしません。

```sh
just setup-kani
```

[セットアップ](kani_env.sh)は Kani 0.68.0、Rust nightly-2026-08-21、ロック済みの Cargo 依存を
専用ディレクトリに置きます。マクロ名の衝突を避けるため、SHA-256 を照合した
`backtrace` 0.3.76 の検証用コピーで `unreachable!()` を `std::unreachable!()` と明示します。
共有キャッシュと配布用ソースは変更しません。

準備後は次のコマンドで、コアライブラリの証明と [Rust の添字計算](pair-index/rust_pair.rs)を
オフラインで繰り返し検査できます。

```sh
just verify-kani
```

Lean と Kani を順に実行するには `just verify-formal` を使います。
作成先を変える場合は各コマンドに同じパスを渡します。
例えば `just setup-kani target/proofs` の後に `just verify-formal target/proofs` を実行します。

## 検査の対象外

上記のコマンドの対象は指定された証明に限られます。GPU 実機の動作は別途確認してください。
ほかの検査には過去のソースや別途採取したコンパイラ出力を必要とするものがあります。
例えば [Metal の出力照合](metal-sequence/check.py)に必要な採取時の
`claim-captures/` と `claim-io.toml` は公開版に含まれません。
