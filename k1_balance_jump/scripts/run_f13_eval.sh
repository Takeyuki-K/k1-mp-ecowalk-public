#!/bin/bash
# F13 バランス方策の押し評価 (クリーン環境で実行)。
# 使い方: scripts/run_f13_eval.sh NAME [rec13.py の引数...]   例: scripts/run_f13_eval.sh myrun --n 128 --dv 0.6 0.8 1.0 1.2 1.4
# 結果: balance/code/stage13/res/NAME.out と res/NAME/{res.json,rec_*.npz}   (PSEED=5 を付けると seed 5)
ROOT=$(cd "$(dirname "$0")/.." && pwd); N=$1; shift
E=$(grep -v '^#' "$ROOT/balance/configs/F13_env.txt" | tr '\n' ' ')
cd "$ROOT/balance/code/stage13" && ./r13.sh "$N" rec13.py "$E ${EXTRA_ENV}" "res/$N" "$@"
