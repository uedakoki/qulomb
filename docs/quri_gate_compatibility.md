# QURI Parts gate compatibility

[日本語の対応表](site/ja/compatibility.md) · [English table](site/en/compatibility.md)

表は Qulomb が受け付けるゲートと変換方法を示します。`Permutation` を使うには、このゲートを提供する
QURI SDK が必要です。QURI Parts 0.30.0 で利用できます。リポジトリの既定の `uv.lock` は 0.28.0 です。
`Permutation` は状態ベクトル用です。途中測定を含む回路には[ショットランナー](user_guide.ja.md#ネイティブ-quri-ショットランナー)を使います。

The tables list the gates Qulomb accepts and how to convert them. `Permutation`
requires a QURI SDK that provides the gate, such as QURI Parts 0.30.0.
The repository's default `uv.lock` selects 0.28.0. Use `Permutation` for state
vectors and the [shot runner](user_guide.md#native-quri-shot-runner) for circuits with measurements.
