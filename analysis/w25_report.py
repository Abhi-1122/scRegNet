"""W25 report: simple models (src/w25_models.py, jobs from analysis/w25_jobs.py) at reduced label fractions.
Tables: within-TF AUROC / AUROC / AUPRC per cell x fraction x arm (mean over finished seeds, n shown), next to the W24 reference arms
(sc = scRegNet, herogfpf, mlppf). Expression/Geneformer effects inside the simple models. Paired two-sided Wilcoxon over TFs
(per-TF test AUROC averaged over seeds) of each W25 arm vs sc, vs mlppf and vs herogfpf. Output analysis/out/w25_report.txt."""
import glob, json, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CELLS, TAGS = ['hESC', 'hHEP', 'mESC', 'mHSC-E'], ['full', 'f60', 'f40', 'f20', 'f10']
FAM = {'stat': ['dcsbm', 'hpf', 'lsm', 'maineff'], 'feat': ['lr_base', 'lr_pf', 'gbt_nox', 'gbt_pf', 'gbt_pfgf'], 'ease': ['ease_gene', 'ease_tf'], 'ae': ['aehead', 'vaehead', 'pcahead', 'randhead', 'basehead']}
ARMS = [a for f in FAM.values() for a in f]
REF = ['sc', 'herogfpf', 'mlppf']
rows, pt = [], {}
for f in glob.glob('analysis/out/pair/w25_*_s[0-9].json'):
    m = re.match(r'w25_(.+)_(full|f\d\d)_(stat|feat|ease|ae)_s(\d)$', f.split('/')[-1][:-5])
    for arm, r in json.load(open(f))['arms'].items():
        rows.append(dict(cell=m[1], tag=m[2], arm=arm, seed=int(m[4]), **{k: r['test'][k] for k in ('auc', 'aupr', 'within')}))
        pt[(m[1], m[2], arm, int(m[4]))] = r['pertf']
for f in glob.glob('analysis/out/pair/w24_*_s[0-9].json'):
    m = re.match(r'w24_(.+)_(full|f\d\d)_([a-z]+)_s(\d)$', f.split('/')[-1][:-5])
    if m and m[3] in REF:
        r = json.load(open(f))['refit']
        rows.append(dict(cell=m[1], tag=m[2], arm=m[3], seed=int(m[4]), auc=r['auc'], aupr=r['aupr'], within=r['within']))
df = pd.DataFrame(rows)
agg = df.groupby(['cell', 'tag', 'arm']).agg(auc=('auc', 'mean'), aupr=('aupr', 'mean'), within=('within', 'mean'), n=('seed', 'count')).reset_index()
get = lambda c, t, a: agg[(agg.cell == c) & (agg.tag == t) & (agg.arm == a)]
PT24 = pd.concat([pd.read_csv(f) for f in glob.glob('analysis/out/w24_pertf_*.csv')]).drop_duplicates(['name', 'tf'])


def per_tf(c, t, a):
    if a in REF:
        s = PT24[PT24.name.str.fullmatch(f'w24_{re.escape(c)}_{t}_{a}_s[0-9]')]
        return s.groupby('tf').auc.mean() if len(s) else None
    ds = [pd.Series(v) for (cc, tt, aa, sd), v in pt.items() if (cc, tt, aa) == (c, t, a)]
    if not ds: return None
    s = pd.concat(ds, axis=1).mean(axis=1); s.index = s.index.astype(int); return s


L = [__doc__.split('\n')[0], 'full = 0.743 of labelled pairs (scRegNet Train_set), fNN = NN%. Cells: mean over seeds (n). Reference arms from W24: ' + ', '.join(REF), '']
for metric in ('within', 'auc', 'aupr'):
    L.append(f'######## {metric}')
    for c in CELLS:
        L += [f'== {c}', f'{"arm":<11}' + ''.join(f'{t:>12}' for t in TAGS)]
        for a in REF + ARMS:
            cs = []
            for t in TAGS:
                r = get(c, t, a)
                cs.append(f'{r[metric].iloc[0]:8.3f} ({r.n.iloc[0]})' if len(r) else ' ' * 12)
            L.append(f'{a:<11}' + ''.join(cs))
        L.append('')
L.append('######## inside the simple models (within-TF AUROC difference)')
for c in CELLS:
    for lab, a, b in (('gbt_pf - gbt_nox (Pearson/Spearman)', 'gbt_pf', 'gbt_nox'), ('gbt_pfgf - gbt_pf (Geneformer)', 'gbt_pfgf', 'gbt_pf'), ('lr_pf - lr_base (expr+motif)', 'lr_pf', 'lr_base'),
                      ('aehead - randhead (AE embedding)', 'aehead', 'randhead'), ('vaehead - randhead', 'vaehead', 'randhead'), ('pcahead - randhead', 'pcahead', 'randhead'), ('aehead - basehead (embedding added)', 'aehead', 'basehead')):
        v = []
        for t in TAGS:
            x, y = get(c, t, a), get(c, t, b)
            v.append(f'{x.within.iloc[0] - y.within.iloc[0]:+12.3f}' if len(x) and len(y) else ' ' * 12)
        L.append(f'{c:<7}{lab:<40}' + ''.join(v))
L.append('')
for ref in REF:
    L.append(f'######## W25 arms vs {ref}: paired Wilcoxon over TFs, within-TF AUROC difference (p)')
    for c in CELLS:
        L.append(f'== {c}')
        for a in ARMS:
            v = []
            for t in TAGS:
                A, B = per_tf(c, t, a), per_tf(c, t, ref)
                if A is None or B is None: v.append(' ' * 18); continue
                k = A.index.intersection(B.index)
                v.append(f'{(A[k] - B[k]).mean():+8.3f} ({wilcoxon(A[k], B[k]).pvalue:.2g})'.rjust(18) if len(k) > 5 else ' ' * 18)
            L.append(f'{a:<11}' + ''.join(v))
        L.append('')
open('analysis/out/w25_report.txt', 'w').write('\n'.join(L))
print('\n'.join(L[:70]))
