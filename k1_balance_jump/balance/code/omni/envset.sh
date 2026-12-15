# F1 training environment (phase4/launch4.sh defaults = F1/Qup075 setting), + stage-1b overrides. source me.
export ANKLE_SPRING=1 ANK_K=20 ANK_D=0.3 SYM_REF=1 UP_K=100
export KP_STAND_MIN=0.3 KD_STAND_MIN=0.5 LONG_INPLACE=1 WALK_BRAKE=1 IP_WIDE=1 PLACE_FF=1 PLACE_GAIN=1.5 \
  RESTANCE_ENV=1 IP_RHYTHM=1 P_STAGGER=0.5 W_LIFT=1.0 LIFT_PEN=1.0 W_PIVOT=0.15 TURN_POS_P=0.5 P_FAST_IP=0.3 P_STOP=0.4
export ARM_KPM=0.25 FOOT_Y=0.055 P_BRAKE_WALK=0.4 REF_LIB=ref_lib_56_w11_sym.npz REF_W=0.11 ROLL_DEADBAND=0 SPD_DB=0.015 SPD_SYM=1 UP_ROLL_DB=0 \
  W_ARMCLR=3.0 W_ARMP=0.004 W_ARMROLL=5.0 W_BOUNCE=0.5 W_FOOTPL=0.5 W_HIPROLL=0.001 W_KPHR=0.3 W_LEVEL=1.0 W_ROLLRATE=1.0 W_SWING=0.005 \
  W_UNDER=5.0 W_UPRIGHT=0.075
# stage 1b: no run hand-over starts, env's own random pushes off (pushes come from f1bal_env), maker torque caps
export P_RUN=0.0 PUSH_P=0.0 MAKER_LIM=${MAKER_LIM:-1} OMP_NUM_THREADS=1
export RS_MAX=0 PUSH_P=0.0
