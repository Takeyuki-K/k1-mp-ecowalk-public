#!/bin/bash
# F14S バランス方策の押し評価 (クリーン環境で実行)。F14S = F13 のネット + legsel 早期トリガー + 早期トリガー時のみの踏み出し上限。
# 使い方: scripts/run_f14s_eval.sh NAME [rec13.py の引数...]   例: scripts/run_f14s_eval.sh myrun --n 128 --dv 0.6 0.8 1.0 1.2 1.4
# 結果: balance/code/stage14/res/NAME.out と res/NAME/{res.json,rec_*.npz}   (PSEED=5 を付けると seed 5)
# 標準チェック一式: balance/code/stage14/evalall.sh NAME "$(grep -v '^#' balance/configs/F14S_env.txt | tr '\n' ' ')"
ROOT=$(cd "$(dirname "$0")/.." && pwd); N=$1; shift
E=$(grep -v '^#' "$ROOT/balance/configs/F14S_env.txt" | tr '\n' ' ')
# PSEED は EXTRA_ENV 経由で渡す（r13.sh が env -i で環境変数を消すため）
[ -n "${PSEED:-}" ] && E="$E PSEED=$PSEED"
cd "$ROOT/balance/code/stage14" && ./r13.sh "$N" rec13.py "$E ${EXTRA_ENV}" "res/$N" "$@"
