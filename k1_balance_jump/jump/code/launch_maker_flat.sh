#!/bin/bash
# launch_maker_flat.sh NAME SEED INIT [ITERS]
cd /workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code
export PATH=/workspace/k1-mp-venv/bin:$PATH
export ANKLE_SPRING=1 ANK_K=20 ANK_D=0.3 JUMP_V6=1 JW_TW=1 JW_KV=2 JUMP_ARM=1 JARM_LIM=1
export MAKER_LIM=1 JW_IMP=2
NAME=$1; SEED=$2; INIT=$3; ITERS=${4:-300}; RESUME=""
if [ "${5:-}" = "--resume" ]; then RESUME="--resume"; fi
mkdir -p runs/$NAME
setsid nohup python ppo_jump.py --out runs/$NAME --iters $ITERS --seed $SEED --init "$INIT" \
  --d0 0.80 --dmax 1.10 --sym 1.0 --aug 1 --stag0 0.10 --kv0 1.0 --kvstep 0 \
  --imp0 0.2 --impstep 0.1 $RESUME \
  > runs/${NAME}.log 2>&1 &
echo started flat $NAME pid $! log runs/${NAME}.log
