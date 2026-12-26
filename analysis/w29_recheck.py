"""Independently rerun both target models with the query labels removed and reversed row order."""
from w29_target import views, kernels, fit, pair_feats, dest, Pool
from w28_common import *
def check(c):
    tr,te=split(c,0)
    path=Path('data')/c/'TFs+500'
    x=pd.read_csv(path/'BL--ExpressionData.csv',index_col=0)
    pf=pair_feats('pearson,spearman,motif',x.values,str(path)+'/')
    F=np.column_stack(list(views(c,x,path).values()))
    K=kernels(c,np.unique(tr.TF),x.index)
    for b in (20,30):
        rows=subset(tr,te,b)
        for arm in ['target','combined']:
            q=te[['TF','Target']].iloc[::-1].copy()
            z,W=fit(rows,q,pf,.35,.25,arm='joint',priors=K,target=(F,.40,.18),nonlinear=arm=='combined')
            r=score(te,z[::-1])
            old=json.loads((dest/f'{c}_0_{b}_{arm}.json').read_text())
            assert all(abs(r[k]-old[k])<1e-9 for k in ('auc','ap','within'))
            assert (np.diag(W)==0).all()
    print(c,'checks passed',flush=True)
if __name__=='__main__':
    with Pool(2) as pool:pool.map(check,cells)
