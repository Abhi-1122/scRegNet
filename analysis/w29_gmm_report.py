"""W29 GMM paired descriptive summaries against the W28 fixed model."""
import pandas as pd
from pathlib import Path
import numpy as np
p=Path('analysis/out/w29gmm')
d=pd.read_csv(p/'scores.csv')
idx=['cell','budget','split']
met=['auc','ap','within']
arm=d.set_index(idx+['arm'])[met].unstack()
assert len(arm)==40 and not arm.isna().any().any()
assert np.allclose(arm.xs('fixed',axis=1,level=1),arm.xs('calibrated',axis=1,level=1))
avg=d.groupby(['budget','arm'])[met].mean()
avg.to_csv(p/'means.csv')
print(avg.round(6))
cell=d.groupby(['cell','budget','arm'])[met].mean()
cell.to_csv(p/'cells.csv')
rows=[]
for a in ['feature_stack','masked_stack','both_stack']:
    diff=arm.xs(a,axis=1,level=1)-arm.xs('fixed',axis=1,level=1)
    for b,x in diff.groupby(level='budget'):
        for k in met:
            rows.append(dict(arm=a,budget=b,metric=k,delta=x[k].mean(),positive_cells=(x[k].groupby(level='cell').mean()>0).sum(),positive_splits=(x[k]>0).sum()))
out=pd.DataFrame(rows)
out.to_csv(p/'contrasts.csv',index=False)
print(out.round(6).to_string(index=False))
