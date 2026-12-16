import numpy as np, sys, json
for d in sys.argv[1:]:
    z = np.load(f'{d}_robot.npz'); a = np.ones(128, bool)
    for dv in ('1.0', '1.2', '1.4'): a &= np.load(f'{d}/rec_{dv}.npz')['alive'][-1].astype(bool)
    pk = z['peak'][a].max(0); sf = z['satfrac'][a].mean(0) * 100; sfm = z['satfrac'][a].max(0) * 100
    J = ['LhipP', 'LhipR', 'LhipY', 'Lknee', 'LankP', 'LankR', 'RhipP', 'RhipR', 'RhipY', 'Rknee', 'RankP', 'RankR']
    print(d, 'survivors(all of 1.0/1.2/1.4)', a.sum())
    print('  peak   ', ' '.join(f'{j}:{p:.1f}' for j, p in zip(J, pk)))
    print('  %t@cap mean', ' '.join(f'{j}:{p:.2f}' for j, p in zip(J, sf)))
    print('  %t@cap max ', ' '.join(f'{j}:{p:.1f}' for j, p in zip(J, sfm)))
