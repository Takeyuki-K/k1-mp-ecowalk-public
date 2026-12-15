#!/bin/bash
# ジャンプ/段差ジャンプの評価。使い方: scripts/run_jump_eval.sh flat|up|down OUTDIR [--D d] [--H h] [--n 32]
#   flat: 平地 (mb1, 既定 D=1.0)   up: 段差登り (mu1)   down: 段差降り (md2)
ROOT=$(cd "$(dirname "$0")/.." && pwd); MODE=$1; OUT=$2; shift 2
exec env -i PATH=/workspace/k1-mp-venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$HOME bash -c "
export ANKLE_SPRING=1 ANK_K=20 ANK_D=0.3 JUMP_V6=1 JW_TW=1 JW_KV=2 JUMP_ARM=1 JARM_LIM=1 MAKER_LIM=1 JW_IMP=2
cd $ROOT/jump/code
case $MODE in
 flat) python eval_flat_maker.py $ROOT/jump/policies/flat_jump_mb1.pt $OUT $* ;;
 up)   export CT_ALL=1; cd step; python eval_step.py $ROOT/jump/policies/step_up_mu1.pt $OUT --mode up $* ;;
 down) export CT_ALL=1; cd step; python eval_step.py $ROOT/jump/policies/step_down_md2.pt $OUT --mode down $* ;;
esac"
