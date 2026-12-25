#!/bin/bash
# K1 階段・不整地歩行 Stage 2 (採用方策 policies/best_it0900.pt = s2_v3/it0900) の再現評価。
# 使い方:
#   scripts/run_terrain_s2_eval.sh            # フル評価: 静止立ち + 平地 0.4/0.7/1.0 m/s + 6 地形 x 10 レベル x 9 外乱 = 540 試行
#   scripts/run_terrain_s2_eval.sh --quick    # 動作確認: 静止立ち + 平地のみ (eval_flat)
#   scripts/run_terrain_s2_eval.sh --s1       # 比較用に Stage 1 採用方策 (policies/s1_v2_best_it0600.pt) を同じ評価で測る
#   CKPT=... OUT=... で方策・出力先を変更できる。PY=... で Python を指定できる。
# 結果: results/repro/<name>.json と <name>.log （既定では公開済みの results/*.json を上書きしない）
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}
MODE=s2; QUICK=0
for a in "$@"; do
  case "$a" in
    --quick) QUICK=1 ;;
    --s1) MODE=s1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done
if [ "$MODE" = s1 ]; then CKPT=${CKPT:-$ROOT/policies/s1_v2_best_it0600.pt}; NAME=s1_best_unified
else CKPT=${CKPT:-$ROOT/policies/best_it0900.pt}; NAME=s2_v3_it0900; fi
[ "$QUICK" = 1 ] && NAME=${NAME}_quick
OUT=${OUT:-$ROOT/results/repro/$NAME}
mkdir -p "$(dirname "$OUT")"
# 評価は F1 と同じ物理設定（足首ロール受動ばね K=20/D=0.3、メーカートルク上限）で行う
set -a; . "$ROOT/configs/s2c.env"; set +a
export MUJOCO_GL=${MUJOCO_GL:-egl}   # 評価は描画しないが、mujoco の import 時に GL バックエンドを読むため
cd "$ROOT/code"
if [ "$QUICK" = 1 ]; then
  "$PY" - "$MODE" "$CKPT" "$OUT.json" <<'PYEOF' 2>&1 | tee "$OUT.log"
import sys, json
import eval_terrain_s2 as E
mode, ckpt, out = sys.argv[1:4]
flat = E.eval_flat(mode, ckpt, nthread=2)
json.dump(dict(mode=mode, ckpt=ckpt, flat=flat), open(out, 'w'), indent=1, ensure_ascii=False)
q = flat['quiet_stand']
print(f"STAND: steps={q['steps']} knee={q['mean_knee_rad']:.3f} drift={q['drift_m']*100:.1f}cm P={q['power_W']:.1f}W over={q['tau_violations']}")
for f in flat['flat_walk']:
    print("FLAT:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items() if k in ('v_cmd', 'survived', 'mean_vx', 'roll_std_deg', 'pitch_std_deg', 'tau_violations')})
PYEOF
else
  "$PY" eval_terrain_s2.py --mode "$MODE" --ckpt "$CKPT" --out "$OUT.json" 2>&1 | tee "$OUT.log"
fi
echo "saved: $OUT.json / $OUT.log"
