"""W24 report: scRegNet vs our models at reduced label fractions (runs from analysis/w24_jobs.py).
Per cell x fraction x arm: refit test AUROC / AUPRC / within-TF AUROC, mean over the finished seeds (n shown).
Expression reliance: sc - scperm, sc - scrand (scRegNet); mlppf - mlpnox (ours). Paired two-sided Wilcoxon over TFs
(per-TF test AUROC averaged over seeds; the test set is the same at every fraction) for each of our arms vs sc.
Popularity rows come from analysis/w24_step0.py. Output analysis/out/w24_report.txt."""
import glob, json, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CELLS = ['hESC', 'hHEP', 'mESC', 'mHSC-E']
TAGS = ['full', 'f60', 'f40', 'f20', 'f10']
SC = ['sc', 'scnogf', 'scperm', 'scrand', 'scgfonly']
OURS = ['hero', 'herogf', 'herogfpf', 'herogfpfcx', 'mlppf', 'mlpnox']
rows = []
for f in glob.glob('analysis/out/pair/w24_*_s[0-9].json'):
    m = re.match(r'w24_(.+)_(full|f\d\d)_([a-z]+)_s(\d)$', f.split('/')[-1][:-5])
    if not m: continue
    r = json.load(open(f))['refit']
    rows.append(dict(cell=m[1], tag=m[2], arm=m[3], seed=int(m[4]), auc=r['auc'], aupr=r['aupr'], within=r['within']))
df = pd.DataFrame(rows)
agg = df.groupby(['cell', 'tag', 'arm']).agg(auc=('auc', 'mean'), aupr=('aupr', 'mean'), within=('within', 'mean'), sd=('within', 'std'), n=('seed', 'count')).reset_index()


PT = pd.concat([pd.read_csv(f) for f in glob.glob('analysis/out/w24_pertf_*.csv')]).drop_duplicates(['name', 'tf'])


def per_tf(cell, tag, arm):
    """per-TF test AUROC averaged over the finished seeds (from analysis/w24_pertf.py, run on each machine)"""
    s = PT[PT.name.str.fullmatch(f'w24_{re.escape(cell)}_{tag}_{arm}_s[0-9]')]
    return s.groupby('tf').auc.mean() if len(s) else None


L = [__doc__.split('\n')[0], 'Cells: within-TF AUROC (n seeds); full = 0.743 of labelled pairs (scRegNet Train_set), fNN = NN% of labelled pairs.', '']
get = lambda c, t, a: agg[(agg.cell == c) & (agg.tag == t) & (agg.arm == a)]
for metric in ['within', 'auc', 'aupr']:
    L.append(f'######## {metric}')
    for c in CELLS:
        L.append(f'== {c}')
        L.append(f'{"arm":<12}' + ''.join(f'{t:>12}' for t in TAGS))
        for a in SC + OURS:
            cells = []
            for t in TAGS:
                r = get(c, t, a)
                cells.append(f'{r[metric].iloc[0]:8.3f} ({r.n.iloc[0]})' if len(r) else ' ' * 12)
            L.append(f'{a:<12}' + ''.join(cells))
        L.append('')

L.append('######## expression reliance (within-TF difference)')
for c in CELLS:
    for lab, a, b in (('scRegNet: sc - scperm', 'sc', 'scperm'), ('scRegNet: sc - scrand', 'sc', 'scrand'), ('scRegNet: sc - scnogf', 'sc', 'scnogf'), ('ours: mlppf - mlpnox', 'mlppf', 'mlpnox')):
        vals = []
        for t in TAGS:
            x, y = get(c, t, a), get(c, t, b)
            vals.append(f'{x.within.iloc[0] - y.within.iloc[0]:+12.3f}' if len(x) and len(y) else ' ' * 12)
        L.append(f'{c:<7}{lab:<26}' + ''.join(vals))
L.append('')

L.append('######## our arms vs scRegNet (sc), paired Wilcoxon over TFs on within-TF AUROC: diff (p)')
for c in CELLS:
    L.append(f'== {c}')
    for a in OURS:
        vals = []
        for t in TAGS:
            A, B = per_tf(c, t, a), per_tf(c, t, 'sc')
            if A is None or B is None: vals.append(' ' * 18); continue
            k = A.index.intersection(B.index)
            vals.append(f'{(A[k] - B[k]).mean():+8.3f} ({wilcoxon(A[k], B[k]).pvalue:.2g})'.rjust(18))
        L.append(f'{a:<12}' + ''.join(vals))
L.append('')
try:
    L += ['######## step 0 (popularity etc.)', open('analysis/out/w24_step0.txt').read()]
except FileNotFoundError:
    pass
open('analysis/out/w24_report.txt', 'w').write('\n'.join(L))
print('\n'.join(L[:60]))
