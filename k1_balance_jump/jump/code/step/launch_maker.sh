#!/bin/bash
# launch_maker.sh NAME SEED MODE INIT [ITERS] [H0] [HMAX] [D0] [DMAX]
# MAKER_LIM=1 (QC080 72.6 / QC060 30 Nm) + JW_IMP=2 landing-impact terms.
# Resume: launch_maker.sh NAME SEED MODE INIT --resume
cd /workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code/step
export PATH=/workspace/k1-mp-venv/bin:$PATH
export ANKLE_SPRING=1 ANK_K=20 ANK_D=0.3 JUMP_V6=1 JW_TW=1 JW_KV=2 JUMP_ARM=1 JARM_LIM=1
export MAKER_LIM=1 JW_IMP=2
NAME=$1; SEED=$2; MODE=$3; INIT=$4; shift 4
ITERS=300; H0=0.20; HMAX=0.30; D0=0.50; DMAX=0.80; RESUME=""
if [ "$MODE" = "down" ]; then H0=0.20; HMAX=0.40; fi
if [ "$MODE" = "up" ]; then H0=0.15; HMAX=0.30; fi
while [ $# -gt 0 ]; do
  case "$1" in
    --resume) RESUME="--resume"; shift ;;
    [0-9]*) ITERS=$1; shift
            if [ $# -gt 0 ] && [[ $1 != --* ]]; then H0=$1; shift; fi
            if [ $# -gt 0 ] && [[ $1 != --* ]]; then HMAX=$1; shift; fi
            if [ $# -gt 0 ] && [[ $1 != --* ]]; then D0=$1; shift; fi
            if [ $# -gt 0 ] && [[ $1 != --* ]]; then DMAX=$1; shift; fi
            ;;
    *) echo "unknown arg $1"; exit 1 ;;
  esac
done
mkdir -p runs/$NAME
setsid nohup python ppo_step.py --out runs/$NAME --iters $ITERS --seed $SEED --init "$INIT" \
  --mode $MODE --h0 $H0 --hmax $HMAX --d0 $D0 --dmax $DMAX \
  --sym 1.0 --aug 1 --stag0 0.10 --kv0 1.0 --kvstep 0 \
  --imp0 0.2 --impstep 0.1 $RESUME \
  > runs/${NAME}.log 2>&1 &
echo started $NAME pid $! log runs/${NAME}.log mode=$MODE h0=$H0 hmax=$HMAX d0=$D0 dmax=$DMAX resume=${RESUME:-no}
