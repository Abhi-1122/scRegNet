"""Audit label access, coverage and chance controls without modifying model settings."""
from w28_common import *
from w28_astra import predict,pair_feats,torch
torch.set_num_threads(1)
rows=[]
for c in cells:
    p=f'data/{c}/TFs+500/'
    x=pd.read_csv(p+'BL--ExpressionData.csv',index_col=0).values
    pf=pair_feats('pearson,spearman,motif',x,p)
    for i in range(5):
        train,te=split(c,i)
        q=te[['TF','Target']]
        for b in [20,30,40]:
            tr=subset(train,te,b)
            assert len(tr)==round((len(train)+len(te))*b/100)
            assert not pd.MultiIndex.from_frame(tr[['TF','Target']]).isin(pd.MultiIndex.from_frame(q)).any()
            assert set(te.TF)<=set(tr.TF)
            zero=tr.groupby('TF').Label.sum().eq(0)
            rev=pd.MultiIndex.from_frame(q[['Target','TF']]).isin(pd.MultiIndex.from_frame(tr.loc[tr.Label==1,['TF','Target']]))
            rows.append(dict(cell=c,split=i,budget=b,n=len(tr),tf_count=len(zero),zero=zero.sum(),reverse=rev.sum(),digest=digest(tr)))
        tr=subset(train,te,40)
        rng=np.random.default_rng(990+i)
        shuffled=tr.assign(Label=rng.permutation(tr.Label.values))
        s=predict(shuffled,q,pf,.35)
        m=score(te,s)
        rows[-1].update({k:m[k] for k in ('auc','ap','within')})
        if i==0:
            z=predict(tr,q,pf,.35)
            assert np.array_equal(z,predict(tr,te.assign(Label=1-te.Label),pf,.35))
            # A queried training edge must trigger the guard.
            try: predict(tr,tr.iloc[:1],pf,.35)
            except AssertionError: pass
            else: raise ValueError('overlap guard failed')
    print(c,'passed',flush=True)
pd.DataFrame(rows).to_csv(root/'audit.csv',index=False)
