#!/bin/bash
# r13.sh NAME SCRIPT "EXTRA K=V" [args] : run a stage6 script on the BGF2c stack in a CLEAN env (env -i); log to stage13/out/NAME.out
S3=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage3; S4=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage13; N=$1; SC=$2; E=$3; shift 3; mkdir -p $S4/res
exec env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$HOME bash -c "cd /workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/omni; source envset.sh; source ../stage2/fin_env.sh; export SKILL FIN_STACK
export CAT=1 CAT_OBS=1 CAT_TRIGANY=1 CAT_THR=.7 CAT_GAIN=1.3 CAT_POST=2.5 CAT_SKILL=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/policies/catch_back_G1.pt CAT_SKILL_BIG=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/policies/catch_back_big_TB2.pt LEGCOL=0 $E
\$PY -u $S3/runp3.py $S4/$SC $* > $S4/res/$N.out 2>&1"
