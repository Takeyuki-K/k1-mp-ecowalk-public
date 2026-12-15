#!/bin/bash
# Formal 32-robot evals for maker-limit policies. Writes only to eval_maker/.
set -e
cd /workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code/step
export PATH=/workspace/k1-mp-venv/bin:$PATH
export ANKLE_SPRING=1 ANK_K=20 ANK_D=0.3 JUMP_V6=1 JW_TW=1 JW_KV=2 JUMP_ARM=1 JARM_LIM=1
export MAKER_LIM=1 JW_IMP=2 CT_ALL=1
mkdir -p eval_maker
run() {
  echo "[$(date +%H:%M:%S)] START $2"
  python eval_step.py "$1" "eval_maker/$2" --mode "$3" --H "$4" --D "$5" --n 32 > "eval_maker/${2}.log" 2>&1
  python3 - << PY || true
import json
s=json.load(open("eval_maker/$2/eval.json"))["summary"]
fz=s.get("Fz_peak_land_bw") or {}
er=s.get("rear_err_mm") or {}
print(f"[$(date +%H:%M:%S)] DONE  $2  ok={s['n_success']}/{s['n']} Fz={fz.get('mean',float('nan')):.2f} derr={er.get('mean',float('nan')):.1f}")
PY
}
pair() { run "$1" "$2" "$3" "$4" "$5" & run "$6" "$7" "$8" "$9" "${10}" & wait; }

# 1) hardest seed compare
pair runs/md1/model.pt md1_H040_D070 down 0.40 0.70  runs/md2/model.pt md2_H040_D070 down 0.40 0.70
pair runs/mu1/model.pt mu1_H030_D070 up 0.30 0.70    runs/mu2/model.pt mu2_H030_D070 up 0.30 0.70
pair runs/mu1/model.pt mu1_H030_D050 up 0.30 0.50    runs/mu2/model.pt mu2_H030_D050 up 0.30 0.50

# 2) remaining down grid for md2 (H040 D070 already done)
pair runs/md2/model.pt md2_H010_D050 down 0.10 0.50  runs/md2/model.pt md2_H020_D050 down 0.20 0.50
pair runs/md2/model.pt md2_H030_D050 down 0.30 0.50  runs/md2/model.pt md2_H040_D050 down 0.40 0.50
pair runs/md2/model.pt md2_H010_D070 down 0.10 0.70  runs/md2/model.pt md2_H020_D070 down 0.20 0.70
run  runs/md2/model.pt md2_H030_D070 down 0.30 0.70

# 3) remaining up grid for mu1 (H030 D050 and H030 D070 already done)
pair runs/mu1/model.pt mu1_H010_D050 up 0.10 0.50    runs/mu1/model.pt mu1_H020_D050 up 0.20 0.50
pair runs/mu1/model.pt mu1_H010_D070 up 0.10 0.70    runs/mu1/model.pt mu1_H020_D070 up 0.20 0.70

echo ALL_EVALS_DONE
