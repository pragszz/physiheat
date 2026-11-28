import json, glob, os
os.chdir(os.path.expanduser('~/physiheat-runs'))
rows = []
for f in sorted(glob.glob('*/metrics_*.json')) + glob.glob('lightgbm-*/metrics.json'):
    if f.startswith('smoke'):
        continue
    d = json.load(open(f))
    if d.get('model') == 'lightgbm':
        for cell, r in d['eval'].items():
            for t in ('tmrt', 'utci'):
                a = r['targets'][t]['all']
                rows.append(('lightgbm-' + t, cell, a['n'], a['mae'], a['rmse']))
    else:
        m = d.get('model', '?') + '-' + d.get('target', '?')
        for cell, r in d['eval'].items():
            a = r['all']
            rows.append((m, cell, a['n'], a['mae'], a['rmse']))
print('%-18s %-11s %10s %7s %7s' % ('model', 'cell', 'n', 'MAE', 'RMSE'))
for m, c, n, mae, rmse in rows:
    print('%-18s %-11s %10d %7.3f %7.3f' % (m, c, n, mae, rmse))