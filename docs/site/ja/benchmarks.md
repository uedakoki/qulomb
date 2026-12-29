(chemistry-benchmarks)=
# 分子計算のベンチマーク

水素鎖と水分子のエネルギー計算時間を Qulacs と比較しました。

(apple-m4)=
## MacBook Air M4

(hydrogen-timings)=
### 水素鎖

```{container} timing-plots
![水素鎖の定常実行時間（秒）](../figures/hydrogen.svg)

![Metal f32 を基準にした水素鎖の定常実行時間比](../figures/hydrogen-relative.svg)
```

(water-check)=
### 水分子（20 量子ビット）

![水分子の定常実行時間と Metal f32 に対する時間比](../figures/water.svg)

(cuda-benchmarks)=
## GeForce RTX 4070 SUPER / Ryzen 9 7900X3D

(cuda-hydrogen)=
### 水素鎖

```{container} timing-plots
![水素鎖の定常実行時間（秒）](../figures/cuda-hydrogen.svg)

![CUDA f64 を基準にした水素鎖の定常実行時間比](../figures/cuda-hydrogen-relative.svg)
```

(cuda-water)=
### 水分子（20 量子ビット）

![水分子の定常実行時間と CUDA f64 に対する時間比](../figures/cuda-water.svg)

(benchmark-method)=
## 測定条件

両機で QURI Parts 0.30.0 を使い、パラメータの設定からハミルトニアンと恒等演算子の期待値の読み出しまでを測りました。
分子積分と回路構築は除きました。Qulacs 0.6.14 では 2 つの演算子で 1 つの状態を共有し、CPU 版は 1 スレッドで実行しました。

ウォームアップを除き、各プロセスで定常区間の中央値を取りました。図にはそのプロセス間の中央値を示します。
時間比は同じ分子の Metal f32（Mac）または CUDA f64（Linux）を 1 とします。Mac の図には異なる精度の結果を含みます。

両機とも水素鎖の測定範囲は GPU が 4〜28 量子ビット、CPU が 4〜24 量子ビットです。
Qulomb CPU は Mac ではコア数を制限せず、Linux では 2 コアを使用できる設定にしました。
Qulacs GPU は Linux だけで測りました。

(mac-measurements)=
(linux-measurements)=
### Mac と Linux の測定回数

小さな回路では初回の後も実行時間が変化したため、20 量子ビット以下ではウォームアップの回数を増やしました。
同じ量子ビット数では、両機の全経路で回数をそろえました。
表のウォームアップと定常は 1 プロセスあたりの回数です。ウォームアップには初回も含めます。

| 測定対象 | プロセス数 | ウォームアップ | 定常 |
| --- | ---: | ---: | ---: |
| 4〜10 量子ビット | 5 | 61 | 60 |
| 12・14 量子ビット | 3 | 46 | 6 |
| 16〜20 量子ビット（水分子を含む） | 3 | 4 | 6 |
| 22〜28 量子ビット | 1 | 1 | 1 |

小さな回路では、ウォームアップ後もプロセスごとに実行時間がばらつきます。
Mac で 12 量子ビットの水素鎖を Qulomb CPU f32 で測ると、3 プロセスの定常時間は 6.23〜12.03 ms でした。
図にはその中央値の 7.40 ms を示しています。
