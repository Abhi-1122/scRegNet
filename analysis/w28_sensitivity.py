"""Fixed-model sensitivities. Never use held-out labels to form degree strata."""
from w28_common import *
from w28_astra import predict,pair_feats,torch
torch.set_num_threads(1)
def matched(te,tr,s):
    degree=tr[tr.Label==1].groupby('Target').size()
    d=te.assign(deg=te.Target.map(degree).fillna(0),score=s)
    g=d.groupby(['TF','deg'])
    d['rank']=g.score.rank()*d.Label
    m=g.agg(n=('Label','size'),p=('Label','sum'),r=('rank','sum'))
    m['pairs']=m.p*(m.n-m.p)
    m['wins']=m.r-.5*m.p*(m.p+1)
    m=m[m.pairs>0]
    sums=m.groupby(level=0).sum()
    return (sums.wins/sums.pairs).mean(),m.p.sum()/d.Label.sum(),len(sums)
rows=[]
for c in cells:
    p=f'data/{c}/TFs+500/'
    pf=pair_feats('pearson,spearman,motif',pd.read_csv(p+'BL--ExpressionData.csv',index_col=0).values,p)
    for i in range(5):
        train,te=split(c,i)
        for b in (20,30,40):
            tr=subset(train,te,b)
            z=np.load(root/f'{c}_{i}_{b}.npz')['scores']
            nov=~pd.MultiIndex.from_frame(te[['Target','TF']]).isin(pd.MultiIndex.from_frame(tr[['TF','Target']]))
            zero=tr.groupby('TF').Label.sum()
            low=te.TF.map(zero).eq(0)
            m,coverage,n=matched(te,tr,z)
            control=predict(tr,te[['TF','Target']],pf,0)
            rows.append(dict(cell=c,split=i,budget=b,matched=m,matched_no_matrix=matched(te,tr,control)[0],coverage=coverage,tfs=n,
               no_reverse=score(te[nov],z[nov])['within'],zero_tf_count=(zero==0).sum(),
               zero_within=score(te[low],z[low])['within'] if low.any() and te[low].Label.nunique()==2 else None))
d=pd.DataFrame(rows)
d.to_csv(root/'sensitivity.csv',index=False)
print(d.groupby('budget').mean(numeric_only=True).round(4).to_string())
