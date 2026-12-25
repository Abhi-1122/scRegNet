"""W26 swap-test baselines without a trained model, on the same subsets as W24/W25.
  degprod   : (known positives of the TF + 1) x (known positives of the gene + 1), training subset only (not additive, so not 0.5 by construction)
  popularity: known positives of the gene (additive -> 0.5, sanity check)
  pearson, abs_pearson, spearman, motif_max : label-free pair inputs on their own (same for every fraction)
Writes analysis/out/w26_base.csv (cell, frac, seed, baseline, accuracy, micro, rank_acc)."""
import sys
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
sys.path.insert(0, '.')
from src.pair_gnn import prepare, pair_feats
from analysis.w26_swap import swap

rows = []
for cell in ['hESC', 'hHEP', 'mESC', 'mHSC-E']:
    for f in [0, 0.6, 0.4, 0.2, 0.1]:
        for s in range(3):
            if f == 0 and s > 0:
                continue  # the full Train_set does not depend on the seed
            D = prepare(NS(cell_type=cell, num_TF='500', scfm_folder='scFM', data_folder='data', protocol='random', fold=0, split_seed=s, emb_feat='none',
                           feat='full', label_frac=f, frac_seed=s, scfm=0, val_frac=0.0), 'cpu')
            tr, te, n = D['tr'], D['te'][['TF', 'Target', 'Label']].reset_index(drop=True), D['n']
            pos = tr[tr.Label == 1]
            out, inn = np.bincount(pos.TF, minlength=n), np.bincount(pos.Target, minlength=n)
            tag = f'f{int(f * 100):02d}' if f else 'full'
            sc = {'degprod': (out[te.TF] + 1.0) * (inn[te.Target] + 1.0), 'popularity': inn[te.Target].astype(float)}
            if f == 0:
                PF = pair_feats('pearson,spearman,motif', D['x0'], D['path'])
                t, g = te.TF.values, te.Target.values
                sc.update(pearson=PF[t, g, 0], abs_pearson=np.abs(PF[t, g, 0]), spearman=PF[t, g, 1], motif_max=PF[t, g, 2])
            for b, v in sc.items():
                rows.append(dict(cell=cell, frac=tag, seed=f's{s}', baseline=b, **swap(te, v)))
            print(cell, tag, s, flush=True)
df = pd.DataFrame(rows)
df.to_csv('analysis/out/w26_base.csv', index=False)
print(df.pivot_table(index=['cell', 'baseline'], columns='frac', values='accuracy').round(3).to_string())
