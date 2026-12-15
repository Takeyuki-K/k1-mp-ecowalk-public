# FIN = straight-knee stand (step 2 final). source me (after omni/envset.sh)
export BAL_NEEDR=1 OM_UMIN=0.05 OM_HYB=1 OM_SEL=policy OM_SIDEIC=0.03 OM_SIDEST=0.5 STAND_OBS=blend STAND_KNEE=10
export STAND_CR=1 STAND_CR_IC=0.02 STAND_CR_UP=0.05 STAND_FAST=1 STAND_ANK=-1.5 STAND_CR_HOLD=1 STAND_CR_EX=9 STAND_CR_EY=0.025 STAND_CR_DN=1
export RUNP_OMNI=1
B=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code; FIN_STACK=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/policies/stand_stack_R1.pt; SKILL=/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/policies/omni_step_skill_O4.pt; PY=/workspace/k1-mp-venv/bin/python3; RUNP=$B/straight/runp.py
