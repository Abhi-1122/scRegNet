"""W26 report: swap-test accuracy (mean over seeds, with min-max) per cell x fraction for every model and baseline.
Inputs: analysis/out/w26_swap_{lap,ada}.csv (W24 runs), analysis/out/w26_swap_perm.csv (shuffle controls), w26s_*.json (W25 models
rerun with --save_pred), analysis/out/w26_base.csv (untrained baselines). Output: analysis/out/w26_report.txt."""
import glob, json, re
import pandas as pd

TAGS = ['full', 'f60', 'f40', 'f20', 'f10']
CELLS = ['hESC', 'hHEP', 'mESC', 'mHSC-E']
rows = []
for f in ['analysis/out/w26_swap_lap.csv', 'analysis/out/w26_swap_ada.csv', 'analysis/out/w26_swap_perm.csv']:
    try:
        d = pd.read_csv(f)
    except FileNotFoundError:
        continue
    rows += d[['cell', 'frac', 'arm', 'seed', 'accuracy']].to_dict('records')
for f in glob.glob('analysis/out/pair/w26s_*.json'):
    j = json.load(open(f))
    c, t, _, s = re.match(r'w26s_(.+)_(full|f\d\d)_(\w+)_(s\d)$', j['name']).groups()
    for arm, r in j['arms'].items():
        rows.append(dict(cell=c, frac=t, arm=arm, seed=s, accuracy=r['swap']['accuracy']))
b = pd.read_csv('analysis/out/w26_base.csv').rename(columns={'baseline': 'arm'})
rows += b[['cell', 'frac', 'arm', 'seed', 'accuracy']].to_dict('records')
D = pd.DataFrame(rows).drop_duplicates(['cell', 'frac', 'arm', 'seed'])

ORDER = ['popularity', 'degprod', 'motif_max', 'pearson', 'spearman', 'sc', 'scgfonly', 'scperm',
         'hero', 'herogf', 'herogfpf', 'herogfpfcx', 'hgpfpermn', 'hgpfperm', 'mlppf', 'mlppfperm', 'mlpnox',
         'maineff', 'dcsbm', 'hpf', 'lsm', 'lr_base', 'lr_pf', 'gbt_nox', 'gbt_pf', 'gbt_pfgf', 'ease_gene', 'ease_tf',
         'aehead', 'vaehead', 'pcahead', 'randhead', 'basehead']
out = ['W26 swap-test accuracy (0.5 = no TF x gene interaction). Cells: mean over seeds [min, max] (n). Label-free baselines are fraction-independent (full only).', '']
for c in CELLS:
    out.append(f'== {c}')
    out.append(f'{"arm":12s}' + ''.join(f'{t:>22s}' for t in TAGS))
    for a in ORDER:
        line, any_ = f'{a:12s}', False
        for t in TAGS:
            v = D[(D.cell == c) & (D.frac == t) & (D.arm == a)].accuracy
            if len(v):
                any_ = True
                line += f'{v.mean():8.3f} [{v.min():.3f},{v.max():.3f}]({len(v)})'.rjust(22)
            else:
                line += ' ' * 22
        if any_:
            out.append(line)
    out.append('')
open('analysis/out/w26_report.txt', 'w').write('\n'.join(out) + '\n')
D.to_csv('analysis/out/w26_swap_all.csv', index=False)
print('\n'.join(out))
