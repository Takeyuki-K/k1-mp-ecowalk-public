# K1 階段・不整地歩行 Stage 2 / Stage 3（高さスキャン + 安全着地エリア認識、Stage 3 はオンボードセンサー推論、MuJoCo シミュレーションのみ）

ROBOTIS AI Sapiens K1（足首ロールは受動ばね K=20 / D=0.3、足首ピッチはモータ ±45°、つま先 MP は受動ばね）で、
**足元〜前方の地形の高さスキャンを見ながら、平地・不整地・斜面・ランダム段差・階段（登り／降り）を歩く方策** をまとめたフォルダです。
**実機では未検証**です。モータのトルクはメーカー最大値（QC080 72.6 Nm / QC060 30 Nm）以内で評価しています。K1 の XML・物理モデルは変更していません。
外部コードの引用はありません（このリポジトリの Apache-2.0 の K1 コードベース上の独自実装）。

## Stage 2 とは

採用方策: **`policies/best_it0900.pt`**（学習ラン `s2_v3` の 900 iter 目 `it0900.pt` のコピー、約 2.6 MB）

Stage 1（11×7 = 77 点の高さスキャン）に対して、ユーザーからの 2 つの指摘
「① 平地で腰が左右に大きく揺れて歩容が不自然」「② 階段で足が段の縁からはみ出して着地している」に対応したものです。

- **観測**: 胴体ヨー座標系の **17×7 グリッド × 2 チャンネル = 238 点**
  1. 相対高さマップ（17×7）
  2. K1 の実足裏サイズ（**18.8×9.2 cm**）に基づく **安全着地エリア（面積）マップ**（17×7）。各点に足裏を置いたとき、足裏全体が同じ高さの面に収まるかを表す。
  - アクタ観測 319 次元、クリティック 337 次元。
- **転移学習**: F1 平地歩行方策（`k1_mp_gait56_ankle_spring/runs/final_spring/walk_Qup075.pt`、= `walk_cand_Qup075_it100.pt`）から、
  地形入力 238 次元の重みを 0 初期化して転移（`s2_v1`）。MLP 512-256-128 ELU、左右ミラー対称損失（2 チャンネルのスキャンのミラー写像込み）。
- **報酬**: 歩容の自然化（腰ロール・姿勢の安定化 `TW_LEVEL`, `TW_UPRIGHT`, `TW_ROLLRATE`, `TW_PITCHRATE`, `TW_ARMROLL`、過剰な足上げの抑制 `TW_HIGHLIFT`）と、
  段内接地（`TW_FOOTHOLD`）、段の縁はみ出しペナルティ（`TW_OVERHANG`）、下りでの速度超過ペナルティ（`TW_OVERSPD`）。
- **学習の流れ**:
  | ラン | 初期値 | 設定 | iter | 結果 |
  |---|---|---|---|---|
  | `s2_v1` | F1（ゼロ初期化転移） | `configs/s2.env`, lr 1.5e-4, seed 31 | 1,400 | 平地ロール 1.00°、登り段内 82.1%、ただし階段降り 37/90 |
  | `s2_v2` | F1（ゼロ初期化転移） | `configs/s2b.env`, lr 1.5e-4, seed 32 | 1,400 | 階段降り段内 88.2%（63/90）、ただし登り 52/90 |
  | `s2_v3` | `s2_v1/it1400.pt`（`policies/s2_v1_it1400.pt`） | `configs/s2c.env`（階段降り重視）, lr 6e-5, seed 33, reset_std −1.15 | 1,000 | **it0900 を採用**（it1000 は 511/540 に低下） |

## Stage 1 vs Stage 2（統一評価: 6 地形 × 10 レベル × 9 外乱 = 540 試行 + 静止立ち + 平地）

| 指標 | Stage 1 (`s1_v2/best_it0600`) | Stage 2 (`s2_v3/best_it0900`) |
|---|---|---|
| **全体完走数（540 試行）** | 503/540 (93.1%) | **524/540 (97.0%)** |
| 不整地 rough（最大 ±8 cm） | 88/90（ロール 5.53°） | **89/90**（ロール 0.99°） |
| 上り斜面（最大 16°） | 90/90（ロール 5.29°） | **89/90**（ロール 1.30°） |
| 下り斜面（最大 −16°） | 89/90（ロール 6.20°） | **89/90**（ロール 1.48°） |
| ランダム段差（最大 ±11 cm） | 85/90（L9 7/9、段内 81.3%） | **86/90**（L9 9/9、段内 **89.2%**） |
| 階段登り（蹴上 最大 17.5 cm） | 85/90（L9 7/9、段内 46.1%） | **85/90**（L9 8/9、段内 **91.1%**） |
| 階段降り（蹴上 最大 17.5 cm） | 66/90（L9 0/9、段内 54.9%） | **86/90**（L9 8/9、段内 **97.0%**） |
| 平地 0.7 m/s 腰ロール揺れ (std) | 5.26° | **0.91°** |
| 平地 0.7 m/s ピッチ (std / mean) | 1.20° / −3.7° | **0.49° / −0.6°** |
| 平地 0.7 m/s 遊脚高さ (mean / p95) | 13.0 / 19.4 cm | **10.8 / 15.7 cm** |
| 平地 0.7 m/s 実測速度（誤差） | 0.723 m/s (+0.023) | **0.657 m/s (−0.043)** |
| 静止立ち（8 秒）歩数 / 電力 | 0 歩 / 16.2 W | **0 歩 / 14.0 W** |
| トルク上限超過（全 544 試行） | 0（最大 72.6 Nm / 足首ロール 0.0 Nm） | **0**（最大 72.6 Nm / 足首ロール 0.0 Nm） |

「段内」= 足裏段内収まり率（接地した足裏が段・ブロックの縁からはみ出さずに収まっていた割合）。
評価の生データ: `results/s2_v3_it0900.json` / `.log`、`results/s1_best_unified.json` / `.log`。学習ログ: `results/s2_v1_train_log.txt`, `results/s2_v3_train_log.txt`。

### 候補チェックポイントの比較（同じ 540 試行評価）

| 候補 | 総合完走 | 階段登り（段内） | 階段降り（段内） | 平地 0.7 ロール |
|---|---|---|---|---|
| `s2_v1/it1400` | 457/540 | 81 (82.1%) | 37 (64.1%) | 1.00° |
| `s2_v2/it1400` | 460/540 | 52 (86.6%) | 63 (88.2%) | 0.98° |
| `s2_v3/it0600` | 502/540 | 81 (88.7%) | 67 (86.4%) | 0.75° |
| `s2_v3/it0800` | 506/540 | 86 (88.3%) | 70 (92.5%) | 0.91° |
| **`s2_v3/it0900`（採用）** | **524/540** | **85 (91.1%)** | **86 (97.0%)** | **0.91°** |
| `s2_v3/it1000` | 511/540 | 84 (87.9%) | 74 (95.1%) | 1.05° |

## 注意点・今後の課題（正直な記載）

- **平地 0.7 m/s の速度がやや遅い**: 実測 0.657 m/s（誤差 −0.043 m/s）。Stage 1 の 0.723 m/s より指令より遅くなっています。0.4 m/s は 0.396（−0.004）、1.0 m/s は 0.974（−0.026）。
- **地形はシミュレーションの真値を直接読んでいる**: 高さマップ・安全着地エリアマップは、シミュレータが持つ地形の高さデータ（特権情報）から計算しています。
  頭部カメラなどの映像処理はしていません。学習時のみアクタの高さスキャンに ±5 mm のノイズを加えています。
  実機で動かすには、頭部深度カメラや腰 LiDAR などから同じ 17×7 グリッドのローカル標高マップを推定し、センサーのノイズ・遅延・死角（足元の陰など）を含めて学習し直す Sim-to-Real の作業が別途必要です。
  → このうちセンサーからの標高マップ推定は **Stage 3**（下記）でシミュレーション上に実装しました。センサー観測での再学習（ファインチューニング）はまだ行っていません。
- 上り斜面は Stage 1 の 90/90 から 89/90 に 1 試行減っています。
- 地形の上での外乱（押し）や旋回指令、バランス方策（F14S）との統合はまだ行っていません。
- デモ動画（約 109 秒）はリポジトリには含めていません（`code/vid_demo_s2.py` で再生成できます）。

## 地形

7 種 × 難易度 10 段階（L0〜L9）。評価は平地を除く 6 種。

| 地形 | L0 → L9 |
|---|---|
| `rough` ランダム起伏 | 半振幅 ±1.5 → ±8.0 cm |
| `slope_up` / `slope_down` 斜面 | 2° → 16° |
| `stairs_up` / `stairs_down` 階段（踏面 30 cm、20 段） | 蹴上 4.0 → 17.5 cm |
| `discrete` ランダム段差ブロック | ±2.0 → ±11.0 cm |

各地形・各レベルに 9 通りの外乱（開始時の横ずれ ±0.25 m まで、ヨー ±4°）を与えます。階段の指令速度は 0.55 m/s、その他は 0.65 m/s。

## 再現方法

```bash
pip install -r requirements.txt          # リポジトリ直下。Python 3.13 / CPU
cd k1_terrain_heightscan
scripts/run_terrain_s2_eval.sh --quick   # 動作確認: 静止立ち + 平地 0.4/0.7/1.0 m/s（約 10 秒）
scripts/run_terrain_s2_eval.sh           # フル評価 540 試行（約 2 分）→ results/repro/s2_v3_it0900.{json,log}
scripts/run_terrain_s2_eval.sh --s1      # 比較用 Stage 1 方策の同じ評価 → results/repro/s1_best_unified.{json,log}
```

- コードはリポジトリ内の相対位置から `k1_mp_gait56_ankle_spring/`（環境の基礎）と `k1_balance_jump/jump/code/maker_lim.py`（メーカートルク上限）を読みます。
  リポジトリをどこに置いても動きます（`K1_GAIT_SRC` / `K1_MAKER_SRC` で上書き可）。
- 学習済みチェックポイントのパスは、元の作業環境での記録がファイル内部の `args` に残っていますが、読み込みには使いません。

学習（`configs/s2*.env` は `KEY=VALUE` 形式。`PATH` / `HOME` は除いてあります）:

```bash
cd k1_terrain_heightscan/code
set -a; . ../configs/s2.env;  set +a   # s2_v1: F1 から転移
python3 ppo_terrain_s2.py --iters 1400 --n 128 --out ../runs/s2_v1 --seed 31
set -a; . ../configs/s2b.env; set +a   # s2_v2: F1 から転移
python3 ppo_terrain_s2.py --iters 1400 --n 128 --out ../runs/s2_v2 --seed 32
set -a; . ../configs/s2c.env; set +a   # s2_v3: s2_v1/it1400 から階段降り重点
python3 ppo_terrain_s2.py --iters 1000 --n 128 --init ../policies/s2_v1_it1400.pt --out ../runs/s2_v3 \
    --lr 6e-5 --lr_min 2e-5 --lr_max 1.5e-4 --seed 33 --freeze_actor_its 0 --reset_std -1.15
```

デモ動画（描画には `MUJOCO_GL=egl` か `osmesa`、日本語フォント Noto Sans CJK が必要）:

```bash
cd k1_terrain_heightscan/code
MUJOCO_GL=egl python3 vid_demo_s2.py --ckpt ../policies/best_it0900.pt --out ../demo_s2.mp4 \
  --clips '[[0,0,0.7,7.0,2.0,"平地: 静止立ち → 歩行 0.70 m/s"],[1,9,0.65,11.0,0,"不整地 L9"],[4,9,0.55,12.0,0,"階段登り L9"],[5,9,0.55,12.0,0,"階段降り L9"]]'
```
`--clips` は `[地形番号, レベル, 指令速度, 秒数, 開始時の静止秒数, 見出し]` のリストです（地形番号 0 flat, 1 rough, 2 slope_up, 3 slope_down, 4 stairs_up, 5 stairs_down, 6 discrete）。

## ファイル

| パス | 内容 |
|---|---|
| `code/terrain_gen.py`, `code/terrain_gen_s2.py` | 地形生成（Stage 1 / Stage 2）。`terrain_gen_s2.py` が足裏サンプル点と安全着地エリアを追加 |
| `code/k1env_terrain.py`, `code/ppo_terrain.py` | Stage 1 の環境・学習（Stage 1 方策の比較評価に使用） |
| `code/k1env_terrain_s2.py`, `code/ppo_terrain_s2.py` | Stage 2 の環境（17×7×2 観測、報酬）と PPO 学習 |
| `code/eval_terrain_s2.py` | Stage 1 / Stage 2 共通の統一評価（`--mode s1\|s2`） |
| `code/vid_demo_s2.py` | Stage 2 デモ動画の描画 |
| `configs/s2.env`, `s2b.env`, `s2c.env` | `s2_v1`, `s2_v2`, `s2_v3` の学習設定 |
| `policies/best_it0900.pt` | **Stage 2 採用方策** |
| `policies/s2_v1_it1400.pt` | `s2_v3` の初期値 |
| `policies/s1_v2_best_it0600.pt` | Stage 1 採用方策（比較用） |
| `results/` | 評価結果と学習ログ（Stage 3 の結果も含む） |
| `scripts/run_terrain_s2_eval.sh` | 再現評価 |
| `code/onboard_sensor.py` | **Stage 3** オンボード深度カメラ／3D LiDAR（MuJoCo レイキャスト、自機遮蔽込み）と 2 cm ローリング標高マップ、17×7 再構成。IMU 姿勢誤差・取付ズレ・オドメトリドリフト（`pose_error`）と認識側対策（`mitigation`） |
| `code/eval_terrain_sensor.py` | Stage 3 センサー入力のみの 540 試行評価（`--sensor`, `--noisy`, `--pose_error`, `--mitigation`） |
| `code/test_sensor_agreement.py` | センサー再構成マップと真値スキャンの一致テスト |
| `code/test_pose_error_sensitivity.py`, `code/test_pose_mitigation_sensitivity.py` | 姿勢誤差などの感度分析（対策前／対策後） |
| `code/vid_demo_s3_sensor.py` | Stage 3 デモ動画の描画（センサー点群とセンサー復元マップの表示付き） |

## Stage 3: オンボード深度カメラ／3D LiDAR による推論（真値参照ゼロ）

Stage 2 採用方策 **`policies/best_it0900.pt` を再学習せずそのまま使い**、方策入力の 17×7 相対高さマップ＋17×7 安全着地エリアマップを、
ロボットに搭載したセンサーの点群から再構成したマップだけで与えました（**地形の真値テーブルは方策にもマップ再構成にも使わず**、真値は誤差 RMSE の計測にのみ使用）。
センサーはシミュレーション上にのみ配置し（MuJoCo のレイキャスト、ロボット自身の体による遮蔽込み）、**K1 の XML・物理モデルは変更していません**。**実機では未検証**です。

- **センサー配置**（`code/onboard_sensor.py` の `SENSOR_PRESETS`）:

  | プリセット | 取付ボディ | 位置（ボディ座標） | 向き | 視野 | 光線数 |
  |---|---|---|---|---|---|
  | `chest_depth` 胸部深度カメラ（RealSense D435i/D455 相当） | `torso_link` | 前方 +9.8 cm、高さ +26.0 cm | 下向き 54° | 水平 87° × 垂直 58° | 48×32 = 1,536 |
  | `chest_lidar` 胸部 3D LiDAR（Livox Mid-360 風） | `torso_link` | 前方 +10.0 cm、高さ +23.0 cm | 下向き 50° | 水平 136° × 垂直 68° | 56×28 = 1,568 |
  | `head_depth` 頭部深度カメラ | `head_link` | 前方 +7.5 cm、高さ +12.0 cm | 下向き 56° | 水平 87° × 垂直 58° | 48×32 = 1,536 |

- **ノイズ条件**: `--noisy` で距離ノイズ・欠損（1%）・更新 25 Hz（制御 50 Hz の 2 ステップに 1 回）・点群処理遅延 20 ms を加えます。`--noisy` なし（clean）は理想光線・50 Hz・遅延なしです。
- **認識処理**: 点群をワールド座標の 2 cm 格子ローリング局所標高マップに蓄積し、そこから胴体ヨー座標系の 17×7 マップを切り出します。
  v2 以降で、レイの可視性を使った階段降りの死角（陰）補完、オドメトリによる 20 ms 遅延補償、マップ端の外挿を入れ、v3.1 で階段エッジ検出の閾値を `edge_dz = 4 mm` にしました。
- **注意（正直な記載）**: 点群をワールド座標の標高マップへ貼り合わせるときのカメラ姿勢・ロボット位置には、この段階では**シミュレーションの正確な姿勢・自己位置**を使っています。
  実機で言えば「誤差のない理想的な IMU＋オドメトリで傾き補正・移動補償ができている状態」です。誤差を入れた検証は下の「実機寄り厳しめテスト」です。

### 真値との一致テスト（`results/sensor_agreement_v1.json`, `results/sensor_agreement_v2.json`）

Stage 2 方策の 9 軌道（flat L0、rough / slope_up / slope_down / stairs_up / stairs_down / discrete L6、stairs_up / stairs_down L8）で、センサー再構成マップと真値スキャンを比較。

| センサー / 条件 | 自機遮蔽率 | 有効セル率 | 高さ RMSE | 高さ p95 | 安全エリア一致率 |
|---|---:|---:|---:|---:|---:|
| v1 頭部深度 rolling noisy | 12.97% | 80.97% | 2.35 cm | 1.90 cm | 94.57% |
| v1 胸部深度 rolling noisy | 4.09% | 88.34% | 2.26 cm | 1.68 cm | 95.01% |
| v1 胸部 LiDAR rolling noisy | 5.86% | 86.72% | 2.30 cm | 1.82 cm | 95.00% |
| v2 頭部深度 noisy | 12.97% | 80.83% | 1.45 cm | 1.31 cm | 96.86% |
| **v2 胸部深度 clean** | 4.10% | 89.34% | **0.67 cm** | 0.18 cm | 98.26% |
| **v2 胸部深度 noisy** | 4.09% | 88.21% | **1.32 cm** | 0.97 cm | **97.46%** |
| v2 胸部 LiDAR noisy | 5.86% | 86.50% | 1.40 cm | 1.18 cm | 97.15% |

- 頭部は自分の胸・脚で足元が約 13% 隠れるのに対し、胸部深度は約 4.1%、胸部 LiDAR は約 5.9% で、胸部搭載が有利でした。
- 認識処理の改善で、胸部深度 noisy の RMSE は **2.26 → 1.32 cm**、安全エリア一致率は 95.0 → 97.5% になりました。

### v3 センサー 4 条件の比較（各 540 試行、真値参照ゼロ）

| 条件 | 総合 | rough | slope_up | slope_down | stairs_up（段内） | stairs_down（段内） | discrete（段内） | 平均 RMSE |
|---|---|---:|---:|---:|---|---|---|---:|
| 胸部深度 clean（理想光線・50 Hz） | **515/540 (95.4%)** | 83 | 90 | 81 | 87 (91.1%) | 86 (96.2%) | 88 (90.0%) | 0.36 cm |
| 胸部深度 noisy（25 Hz・20 ms） | 509/540 (94.3%) | 86 | 90 | 81 | 80 (89.5%) | 83 (95.1%) | 89 (89.9%) | 0.78 cm |
| 胸部 3D LiDAR noisy | 505/540 (93.5%) | 87 | 90 | 81 | 83 (91.3%) | 77 (93.6%) | 87 (89.2%) | 0.94 cm |
| 頭部深度 noisy | 498/540 (92.2%) | 87 | 90 | 81 | 79 (91.4%) | 73 (93.7%) | 88 (89.8%) | 0.96 cm |

4 条件ともトルク超過 0、静止立ち 0 歩。この v3 比較では、並列ワーカーが同じシードで環境を作っていたため各外乱条件の初期関節ノイズが同一になり、slope_down L0 が全条件 0/9 でした。
v3.1 ではワーカーごとに独立シード（環境 `seed + pert_idx*101`、センサー `seed + 1000 + pert_idx*17`）に修正しています。

### v3.1 最終結果（胸部深度カメラ noisy・25 Hz・20 ms 遅延・真値参照ゼロ、`results/s2_zs_v31_chest_depth_noisy.json`）

**総合 510/540 (94.4%)**、**トルク超過 0**（QC080 最大 72.6 Nm、受動足首ロール QC060 0.0 Nm）、**静止立ち 0 歩**（膝 0.480 rad、ドリフト 1.0 cm、14.2 W）、全地形平均の認識 RMSE **0.80 cm**。
参考: Stage 2 真値入力は 524/540 (97.0%)。

| 地形 | v3.1 センサー推論 | 段内収まり | 平均 RMSE | 参考: Stage 2 真値入力 |
|---|---:|---:|---:|---|
| rough | **90/90** | — | 0.31 cm | 89/90 |
| slope_up | **89/90** | — | 0.29 cm | 89/90 |
| slope_down | **88/90** | — | 0.44 cm | 89/90 |
| stairs_up | **82/90** | 91.4% | 1.50 cm | 85/90 (91.1%) |
| stairs_down | **77/90** | 95.4% | 1.58 cm | 86/90 (97.0%) |
| discrete | **84/90** | 90.1% | 0.69 cm | 86/90 (89.2%) |

- 独立シード化で各外乱条件の初期状態が v3 から変わるため、v3 noisy（509/540）との差は +1 です。階段降りは 83 → 77、段差は 89 → 84 と下がり、rough は 86 → 90、下り坂は 81 → 88 になりました。
- 残る弱点は階段降り（77/90）と階段登り L9（5/9）です。
- デモ動画（86 秒、胸部深度カメラ noisy、真値参照ゼロ、7 シーン）はリポジトリには含めていません（`code/vid_demo_s3_sensor.py` で再生成できます）。

### 実機寄り厳しめテスト: IMU 姿勢誤差＋カメラ取付ズレ＋オドメトリドリフト

胸部深度カメラ noisy（25 Hz・20 ms 遅延）で、レイは「真の胴体姿勢＋ずれた取付」から撃ち、点群の復元は「真の姿勢 × IMU ロール/ピッチ誤差」「公称の取付位置・向き」「ドリフトした推定自己位置・推定ヨー」で行います。

| 項目 | `realistic`（実機標準） | `harsh`（厳しめ） |
|---|---:|---:|
| IMU ロール/ピッチ バイアス（試行中一定） | ±0.8° | ±1.8° |
| IMU ロール/ピッチ 白色雑音（50 Hz 毎） | σ 0.3° | σ 0.5° |
| IMU 低周波ランダムウォーク（1 ステップ増分） | σ 0.02° | σ 0.04° |
| カメラ取付角ズレ（ロール/ピッチ/ヨー各軸、試行中一定） | ±1.0° | ±2.0° |
| カメラ取付位置ズレ（各軸、試行中一定） | ±5 mm | ±10 mm |
| オドメトリ XY スケール誤差 | ±1.5% | ±3.0% |
| オドメトリ Z ドリフト | ±0.8 cm/m | ±2.0 cm/m |
| オドメトリ ヨー ドリフト | ±1.0°/m | ±2.0°/m |

範囲は対称一様分布、雑音は正規分布。オドメトリには系統誤差に加えて、各レートの 1/3 × √(移動距離) のランダムウォークを加えます。

**感度分析**（`results/pose_error_sensitivity.json`、Stage 2 参照軌道上の真値一致）:

| 条件 | RMSE | p95 | 安全エリア一致率 |
|---|---:|---:|---:|
| 誤差なし（v3.1 noisy） | 1.30 cm | 0.84 cm | 97.1% |
| IMU のみ realistic | 1.84 cm | 1.75 cm | 96.2% |
| 取付ズレのみ realistic | 1.84 cm | 1.58 cm | 96.0% |
| オドメトリのみ realistic | 1.53 cm | 0.93 cm | 97.4% |
| realistic 全部 | 2.67 cm | 2.50 cm | 93.6% |
| IMU のみ harsh | 2.85 cm | 3.43 cm | 93.4% |
| 取付ズレのみ harsh | 2.77 cm | 3.29 cm | 93.0% |
| オドメトリのみ harsh | 1.67 cm | 1.47 cm | 97.1% |
| harsh 全部 | 4.20 cm | 9.71 cm | 87.1% |

- 一番効くのは **IMU の姿勢誤差とカメラ取付角のズレ**です（傾きのズレは遠くを見るほど高さ誤差として大きくなる）。オドメトリのドリフトの影響は小さめです。
- 最も厳しいのは階段降り L8 で、RMSE 2.08 → 5.75 cm（realistic 全部）/ 8.64 cm（harsh 全部）、安全エリア一致率 95.4 → 79.9% / 60.8%。

**認識側の対策**: `zanchor` = 接地中の足裏（接地力 > 5 N、足裏サイトの順運動学）の高さとマップ高さの差から Z オフセットを推定して相対高さマップを補正（安全着地エリアマップは補正しない）。
`decayXX` = 標高マップの重みの毎更新減衰を既定 0.97 から 0.90 / 0.85 に強め、古い観測を早く忘れる。
対策後の一致度（`results/pose_error_mitigation_sensitivity.json`）: realistic+zanchor+decay90 2.55 cm / 93.7%、harsh+zanchor+decay85 3.78 cm / 87.4%。

**540 試行評価**:

| 条件 | 合計 | rough | slope_up | slope_down | stairs_up | stairs_down | discrete | 平均 RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v3.1 ベースライン（理想姿勢・オドメトリ） | **510/540 (94.4%)** | 90 | 89 | 88 | 82 | 77 | 84 | 0.80 cm |
| ベースライン再確認（コード変更後、`s3_pose_baseline_recheck`） | 510/540 (94.4%) | 90 | 89 | 88 | 82 | 77 | 84 | 0.80 cm |
| `realistic` 対策前 | 504/540 (93.3%) | 89 | 89 | 88 | 82 | 73 | 83 | 1.54 cm |
| `realistic` 対策後（`zanchor+decay90`） | **508/540 (94.1%)** | 89 | 89 | 88 | 84 | 74 | 84 | 1.55 cm |
| `harsh` 対策前 | 477/540 (88.3%) | 89 | 88 | 88 | 77 | 57 | 78 | 2.55 cm |
| `harsh` 対策後（`zanchor+decay85`） | **489/540 (90.6%)** | 89 | 89 | 88 | 78 | 62 | 83 | 2.17 cm |

- **全条件でトルク超過 0**（QC080 最大 72.6 Nm、QC060 足首ロール 0.0 Nm）、**静止立ち 0 歩**。
- 段内収まり率（stairs_up / stairs_down / discrete）: ベースライン 91.4 / 95.4 / 90.1%、realistic 対策後 91.7 / 92.7 / 89.2%、harsh 対策後 87.9 / 84.9 / 89.5%。
- `harsh` は対策で +12 試行（477 → 489）、RMSE 2.55 → 2.17 cm。`realistic` は +4 試行（504 → 508）。
- `zanchor` は高さ全体の一定オフセットしか直せないため、傾き誤差による距離依存のズレと安全エリアの崩れは残り、階段降りは harsh 対策後でも 62/90（L9 は 2/9）です。
- 今後: カメラ取付角のキャリブレーションを ±1° 未満に追い込むこと、接地足や足元平面から傾きバイアス自体を推定する補正、誤差込みのセンサー観測でのファインチューニング。

### Stage 3 の再現方法

```bash
cd k1_terrain_heightscan
set -a; . configs/s2c.env; set +a          # Stage 2 と同じ物理設定（足首ロール受動ばね K=20/D=0.3、メーカートルク上限）
export MUJOCO_GL=${MUJOCO_GL:-egl}
cd code
# 真値との一致テスト → ../results/repro/sensor_agreement.json
#   現在のコードは v3.1 の認識処理なので、rolling 条件は v2 の記録に近い値（胸部深度 noisy で RMSE 約 1.30 cm）になり、v1 の記録は再現しません。
python3 test_sensor_agreement.py
# v3.1 最終評価（胸部深度 noisy）→ ../results/repro/s2_zs_v31_chest_depth_noisy.json
python3 eval_terrain_sensor.py --ckpt ../policies/best_it0900.pt --sensor chest_depth --noisy \
    --out ../results/repro/s2_zs_v31_chest_depth_noisy.json
# 他のセンサー条件: --sensor chest_lidar --noisy / --sensor head_depth --noisy / --sensor chest_depth（--noisy なし = clean）
# 厳しめテスト（--pose_error realistic|harsh、--mitigation zanchor+decay90|zanchor+decay85）
python3 eval_terrain_sensor.py --ckpt ../policies/best_it0900.pt --sensor chest_depth --noisy \
    --pose_error realistic --mitigation zanchor+decay90 --out ../results/repro/s3_pose_realistic_mit.json
python3 eval_terrain_sensor.py --ckpt ../policies/best_it0900.pt --sensor chest_depth --noisy \
    --pose_error harsh --mitigation zanchor+decay85 --out ../results/repro/s3_pose_harsh_mit.json
# 対策前は --mitigation を省略。ベースライン再確認は --pose_error none。
# 感度分析
mkdir -p ../results/repro
python3 test_pose_error_sensitivity.py --out ../results/repro/pose_error_sensitivity.json
python3 test_pose_mitigation_sensitivity.py ../results/repro/pose_error_mitigation_sensitivity.json \
    '[["realistic + zanchor+decay90","realistic","zanchor+decay90"],["harsh + zanchor+decay85","harsh","zanchor+decay85"]]'
```

540 試行評価は 1 条件あたり約 10 分（workers=4、CPU）です。デモ動画（描画には `MUJOCO_GL=egl` か `osmesa`、日本語フォント Noto Sans CJK が必要）:

```bash
MUJOCO_GL=egl python3 vid_demo_s3_sensor.py --ckpt ../policies/best_it0900.pt --sensor chest_depth --noisy \
  --out ../demo_s3_sensor.mp4 --clips '[[0,0,0.7,9,2,"平地: 静止立ち → 歩行 0.70 m/s"],[1,8,0.65,11,0,"不整地 L8"],[2,8,0.65,11,0,"上り斜面 L8"],[3,8,0.65,11,0,"下り斜面 L8"],[6,8,0.65,11,0,"ランダム段差 L8"],[4,8,0.55,12,0,"階段登り L8"],[5,8,0.55,12,0,"階段降り L8"]]'
```
