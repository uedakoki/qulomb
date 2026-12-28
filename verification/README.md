# 形式仕様と検証

[検証を実行する](PUBLIC.ja.md) · [Reproduce the checks](PUBLIC.md)

Qulomb の振る舞いの正本は、独立レビューを経て採用した形式定義です。
仕様を参照するときは、ファイルと定義名を示し、使う定理の前提と結論を確認してください。
採用した定義がない振る舞いは**未定義**です。説明文や現在の実装、テスト結果から補いません。

例えば、回路の途中でゲートが失敗したときの結果は
[`CircuitOrderSpec.executeChecked`](heterogeneous-plan-source/CircuitOrderSpec.lean) で確認できます。
同じファイルの `checked_first_error` は、それまでのゲートがすべて成功し、
次のゲートがエラーを返すと、後続のゲート列にかかわらずそのエラーが回路の結果になることを示します。
この定理が扱うのは同期的なエラーです。非同期の失敗やパニックは対象外です。

## 振る舞いから定義を探す

各行のリンクから、定義と定理を収めた Lean ファイルを開けます。

| 対象 | 定義 | 関連する定理 |
| --- | --- | --- |
| [ゲートの追加とビルド](pair-index/BuilderLifecycle.lean) | `push`, `build` | `append_commits_once_or_preserves_prefix`, `built_keeps_owned_program` |
| [回路の実行順と失敗](heterogeneous-plan-source/CircuitOrderSpec.lean) | `execute`, `executeChecked` | `execute_fold`, `checked_first_error` |
| [実行計画と命令順](heterogeneous-plan-source/PlanModel.lean) | `plan` | `source_order` |
| [振幅ペアの添字](pair-index/PairIndex.lean) | `encode`, `decode` | `unique_coord`, `pair_spec` |
| [ゲートの融合](pair-index/Fusion.lean) | `act`, `applyAt` | `same_target`, `different_targets` |
| [回路全体の丸め誤差](gate-roundoff/Circuit.lean) | `propagate`, `certified` | `circuit_bound` |
| [初期振幅の丸めと二乗ノルムの変化](pair-index/InitialStateHandoff.lean) | `mass`, `entryChange` | `quantization_mass_delta` |
| [状態ベクトルのビューの寿命](state-ownership/StateOwnership.lean) | `step`, `descendants` | `export_after_parent_releases` |
| [測定ビットの格納順と上書き](pair-index/Measurement.lean) | `pack`, `applyClassicalWrites` | `packed_bit`, `classical_last_write_wins` |
| [途中測定の履歴と集計](measurement-source/MeasurementHistory.lean) | `history`, `key` | `last_bit`, `history_counts` |
| [周辺確率](pair-index/Marginal.lean) | `scan`, `reference` | `scan_matches`, `partition_total` |
| [ショットの分割](shot-batch/ShotBatch.lean) | `batches` | `exact_indices`, `rng_index` |
| [有限精度の抽選](numerics/FiniteTree.lean) | `walk` | `walk_band`, `frequency` |
| [密度行列へのノイズの作用](noise-source/Kraus.lean) | `channel` | `sequence_mix`, `trace_preserved` |
| [ノイズ軌道の分岐](noise-source/TrajectorySpec.lean) | `weights`, `pick` | `selected_replay` |
| [QURI のパラメータ束縛](pair-index/ParametricBinding.lean) | `bindPlan` | `compiled_matches_direct` |
| [QURI の基底置換と部分測定](pair-index/QuriBasis.lean) | `applyBasis`, `partialMass` | `control_hit`, `control_miss`, `partial_bin` |
| [QURI への逆変換](quri-reverse/Reverse.lean) | `exportCircuit` | `roundtrip`, `snapshot_widths` |
| [観測量と結果の返却順](quri-observables/Observables.lean) | `moment`, `Outcome` | `moment_bins`, `public_order` |
| [Pauli 期待値への寄与](pauli-egress/PauliReduction.lean) | `contribution` | `cpu_contraction`, `gpu_contraction` |
| [状態間の重なり](overlap-handoff/Overlap.lean) | `reference` | `single`, `weighted` |
| [デバイスと精度の選択](device-admission/Admission.lean) | `admitted`, `run` | `admitted_identity`, `rejected_entry_is_first` |
| [必要なメモリの計算](device-admission/Resources.lean) | `estimate` | `fits`, `first_overflow` |
| [Metal のゲート融合（異なる対象ビット）](gpu-pair-source/FusedModel.lean) | `applyAt`, `kernelSum` | `tensor_is_sequence` |
| [Metal の実行と読み戻し](metal-sequence/MetalHost.lean) | `result` | `endpoint`, `read_error` |
| [CUDA の実行順](cuda-schedule-source/Schedule.lean) | `run` | `no_result_after_failure`, `scheduled_terminal` |
| [Vulkan のデバイス選択](vulkan-statevector/Selection.lean) | `select` | `selected_identity`, `unavailable_iff_no_exact_match` |

## 証明が及ぶ範囲

定理の結論はそのモデルと前提の範囲で成り立ちます。実装との対応を確認できない経路は**未接続**です。
ソースのハッシュの一致は検査した入力を特定します。有限のテストや実機での観測は、その入力と環境での結果を示します。

例えば、[`PairIndex.pair_spec`](pair-index/PairIndex.lean) は、幅と添字の条件のもとで、
二つの添字が範囲内にあり、対象ビットだけが異なることを示します。
[Rust の Kani 検査](pair-index/rust_pair.rs)では、`kani::assume` で入力を制限し、
実装の `pair::indices` が返す値をビット演算の結果と照合します。
