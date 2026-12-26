"""Paired inference for frozen model. Splits overlap in genes and edges."""
from w28_common import *
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from itertools import product
metrics=['auc','ap','within']
budgets=[20,30,40]
def read():
    records=[json.loads(f.read_text()) for f in root.glob('*.json')]
    d=pd.DataFrame(records)
    assert len(d)==620 and not d.duplicated(['cell','split','arm','budget']).any()
    assert np.isfinite(d[metrics]).all().all()
    for (c,i),g in d.groupby(['cell','split']):
        tr,te=split(c,i)
        assert g.test.eq(digest(te)).all() and len(g)==31
        assert len(set(tuple(sorted(x.keys())) for x in g.bytf))==1
        for b,sub in g.groupby('budget'):
            assert sub.train.eq(digest(subset(tr,te,b))).all()
        for b in budgets:
            s=np.load(root/f'{c}_{i}_{b}.npz')['scores']
            m=score(te,s)
            a=g[(g.arm=='fixed')&(g.budget==b)].iloc[0]
            assert all(abs(m[k]-a[k])<1e-9 for k in metrics)
    return d
def compare(d):
    rng=np.random.default_rng(28)
    boot=rng.integers(0,4,(20000,4))
    signs=np.array(list(product([-1,1],repeat=4)))
    tests=[]; tf_tests=[]
    fixed=d[d.arm=='fixed']
    for ref in ['sc','sage','tuned','no_matrix','no_expression','no_motif','no_counts','positive_context','shared','no_pairs']:
        for b in budgets:
            def get(arm,budget):
                q=d[(d.arm==arm)&(d.budget==budget)].set_index(['cell','split']).sort_index()
                assert len(q)==20
                return q
            a=get('fixed',b)
            r=get(ref,74 if ref=='sc' else b)
            for k in metrics:
                paired=a[k]-r[k]
                v=paired.groupby(level=0).mean().values
                low,high=np.quantile(v[boot].mean(1),[.025,.975])
                p=(abs(signs@v)>=abs(v.sum())-1e-12).mean()
                tests.append(dict(ref=ref,budget=b,metric=k,delta=v.mean(),lo=low,hi=high,p=p,cells_won=(v>0).sum(),splits_won=(paired>0).sum()))
            if ref not in ('sc','sage'): continue
            for c in cells:
                # Same TF and same split, then one mean per TF across available splits.
                u=pd.DataFrame(a.loc[c].bytf.to_list())-pd.DataFrame(r.loc[c].bytf.to_list())
                means=u.mean(0).dropna()
                tf_tests.append(dict(cell=c,budget=b,ref=ref,n=len(means),won=sum(means>0),delta=means.mean(),p=wilcoxon(means).pvalue))
    t=pd.DataFrame(tests)
    t['family']=np.where(t.ref.isin(['sc','sage']),'primary','secondary')
    t['holm']=t.groupby('family').p.transform(lambda x:multipletests(x,method='holm')[1])
    t.to_csv(root/'paired.csv',index=False)
    f=pd.DataFrame(tf_tests)
    f['holm']=multipletests(f.p,method='holm')[1]
    f.to_csv(root/'paired_tf.csv',index=False)
    print(t[t.family=='primary'].round(4).to_string(index=False))
if __name__=='__main__':
    d=read()
    d.drop(columns='bytf').to_csv(root/'seeds.csv',index=False)
    d.groupby(['cell','arm','budget'])[metrics].mean().to_csv(root/'cells.csv')
    avg=d.groupby(['arm','budget'])[metrics].mean()
    avg.to_csv(root/'means.csv')
    print(avg.round(4))
    compare(d)
