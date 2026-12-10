"""W24 step 0: no-model baselines at reduced label fractions, scored on scRegNet's fixed Test_set.
Label-using: gene popularity = log1p(number of training positives of the target gene); TF rate = training positive
rate of the TF; logistic regression on both (training rows use popularity without their own edge).
Label-free (same at every fraction): Pearson, |Pearson|, GENIE3 (W22 ExtraTrees grid), motif_max (NaN -> min).
Output analysis/out/w24_step0.txt. CPU, ~1 min."""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, '.')
from src.pair_gnn import subsample, metrics

CELLS, FRACS = ['hESC', 'hHEP', 'mESC', 'mHSC-E'], [0, 0.6, 0.4, 0.2, 0.1]
rows = []
for c in CELLS:
    p = f'data/{c}/TFs+500/'
    tr0, te = pd.read_csv(p + 'Train_set.csv', index_col=0), pd.read_csv(p + 'Test_set.csv', index_col=0)
    ex = pd.read_csv(p + 'BL--ExpressionData.csv', index_col=0).values
    n = len(ex)
    R = np.nan_to_num(np.corrcoef(StandardScaler().fit_transform(ex.T).T))
    g3 = np.load(f'analysis/out/xcell_base/w22_genie3-et_{c}.npz')
    G = np.full((n, n), np.nan); G[g3['grid_tf']] = g3['grid']
    Mx = np.load(p + 'motif/motif_max.npy'); Mx = np.where(np.isnan(Mx), np.nanmin(Mx), Mx)
    t, g, y = te.TF.values, te.Target.values, te.Label.values
    free = {'Pearson': R[t, g], '|Pearson|': np.abs(R[t, g]), 'GENIE3': np.nan_to_num(G[t, g], nan=-1), 'motif_max': Mx[t, g]}
    for f in FRACS:
        for s in range(3):
            tr = subsample(tr0, te, f, s)
            pos = tr[tr.Label == 1]
            deg = np.bincount(pos.Target.values, minlength=n).astype(float)
            rate = tr.groupby('TF').Label.mean().reindex(range(n)).fillna(0).values
            sc = {'popularity': np.log1p(deg[g]), 'TF rate': rate[t]}
            dtr = deg[tr.Target.values] - tr.Label.values  # own edge left out
            Xtr = np.c_[rate[tr.TF.values], np.log1p(dtr)]
            lr = LogisticRegression(max_iter=1000).fit(Xtr, tr.Label.values)
            sc['logreg(TF rate, popularity)'] = lr.decision_function(np.c_[rate[t], np.log1p(deg[g])])
            sc.update(free if s == 0 else {})
            for k, v in sc.items():
                rows.append(dict(cell=c, frac=f or 0.743, seed=s, method=k, n_train=len(tr), **metrics(y, v, t)))
df = pd.DataFrame(rows)
agg = df.groupby(['method', 'cell', 'frac'])[['auc', 'aupr', 'within']].mean().reset_index()
out = ['W24 step 0: no-model baselines on the fixed scRegNet Test_set; label-using methods averaged over 3 subsamples.',
       'frac = share of all labelled pairs used for training (0.743 = scRegNet full Train_set). Cells show AUROC / AUPRC / within-TF AUROC.', '']
for m in ['popularity', 'TF rate', 'logreg(TF rate, popularity)', 'Pearson', '|Pearson|', 'GENIE3', 'motif_max']:
    out.append(f'== {m}')
    out.append('frac    ' + ''.join(f'{c:>24}' for c in CELLS))
    for f in sorted(agg.frac.unique(), reverse=True):
        r = agg[(agg.method == m) & (agg.frac == f)].set_index('cell')
        if len(r):
            out.append(f'{f:<8}' + ''.join(f'{r.loc[c].auc:8.3f}/{r.loc[c].aupr:.3f}/{r.loc[c].within:.3f}' if c in r.index else ' ' * 24 for c in CELLS))
    out.append('')
open('analysis/out/w24_step0.txt', 'w').write('\n'.join(out))
print('\n'.join(out))
