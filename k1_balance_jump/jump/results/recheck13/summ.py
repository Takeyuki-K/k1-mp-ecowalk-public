import json, glob, os
for f in sorted(glob.glob('/workspace/k1-ankle-spring/jump/recheck13/*/eval.json')):
    s = json.load(open(f))['summary']
    m = lambda k: (s[k]['mean'] if isinstance(s.get(k), dict) else float('nan'))
    tm = max(s['motor_land']['worst_tau_frac_maker']['max'], s['motor_push']['worst_tau_frac_maker']['max'])
    qd = max(s['motor_land']['worst_qd_frac']['max'], s['motor_push']['worst_qd_frac']['max'])
    print(f"{os.path.basename(os.path.dirname(f)):16s} success {s['n_success']}/{s['n']} fell {s['n_fell']} foul {s['n_foul']} dist_td {m('dist_td'):.3f} rear_err {m('rear_err_mm'):.0f}mm landBW {m('Fz_peak_land_bw'):.2f} tau/maker_max {tm:.3f} qd/lim_max {qd:.2f}")
