from pathlib import Path
import numpy as np
import pandas as pd
import hashlib,json
root=Path('analysis/out/w28check')
cells=['hESC','hHEP','mESC','mHSC-E']
def data(c):
    p=Path('data')/c/'TFs+500'
    return [pd.read_csv(p/(f+'_set.csv'),index_col=0).reset_index(drop=True) for f in ('Train','Test')]
def split(c,i):
    a,b=data(c)
    d=pd.concat([a,b],ignore_index=True)
    assert not d.duplicated(['TF','Target']).any()
    perm=np.random.default_rng(28101+i).permutation(len(d))
    return d.iloc[perm[:len(a)]].reset_index(drop=True),d.iloc[perm[len(a):]].reset_index(drop=True)
def subset(tr,te,b):
    return tr if b==74 else tr.iloc[:round((len(tr)+len(te))*b/100)].copy()
def digest(d):
    return hashlib.sha256(d[['TF','Target','Label']].to_numpy('<i8').tobytes()).hexdigest()
def save(c,i,b,arm,tr,te,s,**extra):
    assert np.isfinite(s).all() and len(s)==len(te)
    path=root/f'{c}_{i}_{b}_{arm}.json'
    root.mkdir(exist_ok=True,parents=True)
    row=dict(cell=c,split=i,budget=b,arm=arm,n=len(tr),train=digest(tr),test=digest(te),**extra)
    path.with_suffix('.tmp').write_text(json.dumps(row))
    path.with_suffix('.tmp').replace(path)
def score(te,s):
    from sklearn.metrics import roc_auc_score,average_precision_score
    bytf={int(t):roc_auc_score(g.Label,g.s) for t,g in te.assign(s=s).groupby('TF') if g.Label.nunique()==2}
    return dict(auc=roc_auc_score(te.Label,s),ap=average_precision_score(te.Label,s),within=np.mean(list(bytf.values())),bytf=bytf)
