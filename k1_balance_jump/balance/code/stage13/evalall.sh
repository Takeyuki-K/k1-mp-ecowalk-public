#!/bin/bash
# evalall.sh NAME "ENV" : full stage-6 evaluation of one config, as two sequential chains (= 2 jobs). Outputs out/NAME_*.
cd /workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage13; N=$1; E=$2; F=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/omni/eval_f1omni.py; W=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage3/walkoff.py
( ./r13.sh ${N}_p rec13.py "$E" res/${N}_p --n 128 --dv 0.6 0.8 1.0 1.2 1.4
  ./r13.sh ${N}_p12 rec13.py "$E" res/${N}_p12 --n 128 --dv 0.8 1.0 --T 12
  ./r13.sh ${N}_trq trq5.py "$E TRQ_OUT=$PWD/res/${N}_trq.json" rec13.py res/${N}_trq --n 128 --dv 1.0 1.2 1.4 ) &
( ./r13.sh ${N}_track evw5.py "$E" $F '$SKILL' $PWD/res/ev/${N} --only track --stack '$FIN_STACK'
  ./r13.sh ${N}_long evw5.py "$E" $F '$SKILL' $PWD/res/ev/${N}_long --only track --long 1 --stack '$FIN_STACK'
  ./r13.sh ${N}_plong evw5.py "$E" $F '$SKILL' $PWD/res/ev/${N}_plong --only push --T 10 --dv 0.4 0.6 0.8 --stack '$FIN_STACK'
  ./r13.sh ${N}_wo evw5.py "$E" $W $PWD/res/wo/${N} --dv 1.0 --n 64 ) &
wait; echo done > res/${N}.alldone
