(python-api-reference)=
# Python API

(adapter-api)=
## QURI Parts バックエンド

[サンプラーと推定器](../quri.md) · [GPU の指定](../gpu.md)

- 最終状態の抽選 · {py:func}`~qulomb_quri.create_vector_sampler`
- パウリ期待値 · {py:func}`~qulomb_quri.create_vector_estimator`
- 期待回数 · {py:func}`~qulomb_quri.create_vector_ideal_sampler`
- 古典ビットの読み出し · {py:func}`~qulomb_quri.create_shot_runner`
- 密度行列 · {py:func}`~qulomb_quri.create_density_matrix_sampler`
- ノイズ軌道 · {py:func}`~qulomb_quri.create_stochastic_vector_sampler`
- 回路変換 · {py:func}`~qulomb_quri.convert_circuit`
- 回路の再利用 · {py:func}`~qulomb_quri.compile_circuit`
- 同期ジョブ · {py:class}`~qulomb_quri.QulombSamplingBackend`
- 周辺確率 · {py:func}`~qulomb_quri.get_marginal_probability`

(core-api)=
## Qulomb の直接利用

| 操作 | API | 結果 |
| --- | --- | --- |
| ゲートを追加して回路を確定する | {py:meth}`qulomb.CircuitBuilder.build` | {py:class}`qulomb.Circuit` |
| 回路を実行する | {py:meth}`qulomb.Simulator.run` | {py:class}`qulomb.StateVector` |
| 基底ごとの確率を求める | {py:meth}`qulomb.StateVector.probabilities` | 確率の配列 |
| 測定結果を数える | {py:meth}`qulomb.Simulator.run_shots` | 古典レジスタの値と回数 |

[実行例](../guide.md)

(modules)=
## モジュール別リファレンス

```{toctree}
:maxdepth: 1

qulomb_quri
qulomb
```
