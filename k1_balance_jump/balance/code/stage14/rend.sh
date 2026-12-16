#!/bin/bash
# rend.sh VID.npz ROBOT VIEW OUT.mp4 TITLE REC.npz : vid13.py (vid4 + GRF line) in a clean env
exec env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$HOME MUJOCO_GL=egl GRF_REC="$6" HUD_TH=60 bash -c "cd /workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/omni; source envset.sh; /workspace/k1-mp-venv/bin/python3 /workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage14/vid13.py \"\$@\"" _ "$1" "$2" "$3" "$4" "$5"
