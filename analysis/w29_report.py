"""Paired evaluation of the W29 prior extensions on the five W28 masks."""
from w28_common import *
from itertools import product
from statsmodels.stats.multitest import multipletests
from scipy.stats import wilcoxon
out=Path('analysis/out/w29prior')
data=pd.DataFrame([json.loads(p.read_text()) for p in sorted(out.glob('*.json'))])
keys=['cell','split','budget']
metrics=['auc','ap','within']
assert len(data)==540 and not data.duplicated(keys+['arm']).any()
assert data.groupby(keys).size().eq(9).all()
assert np.isfinite(data[metrics]).all().all()
old=pd.read_csv(root/'seeds.csv')
def select(d,arm):return d[d.arm==arm].set_index(keys).sort_index()
f=select(data,'fixed')
assert np.allclose(f[metrics],select(old,'fixed')[metrics],rtol=0,atol=1e-10)
sc=select(old,'sc')
means=data.groupby(['budget','arm'])[metrics].mean()
means.to_csv(out/'means.csv')
data.groupby(['budget','cell','arm'])[metrics].mean().to_csv(out/'cells.csv')
data.drop(columns='bytf').to_csv(out/'seeds.csv',index=False)
print(means.round(5))
print('scRegNet',sc[metrics].mean().to_dict())
rng=np.random.default_rng(2903)
boots=rng.integers(4,size=(20000,4))
signs=np.array(list(product([-1,1],repeat=4)))
pairs=[]; tfs=[]
for arm in sorted(set(data.arm)-{'fixed'}):
    a=select(data,arm)
    for b in [20,30,40]:
        test=a.xs(b,level=2)
        for ref in ['fixed','sc','shuffled','shrink_only']:
            if ref in ('shuffled','shrink_only') and arm not in ('joint','adaptive'):continue
            base=sc.droplevel(2) if ref=='sc' else select(data,ref).xs(b,level=2)
            diff=test[metrics]-base[metrics]
            assert diff.shape==(20,3) and not diff.isna().any().any()
            for m in metrics:
                v=diff[m].groupby(level=0).mean().values
                low,high=np.quantile(v[boots].mean(1),[.025,.975])
                p=(np.abs(signs@v)>=abs(v.sum())-1e-12).mean()
                pairs.append(dict(arm=arm,budget=b,ref=ref,metric=m,delta=v.mean(),low=low,high=high,p=p,positive_cells=(v>0).sum(),positive_splits=(diff[m]>0).sum()))
            if arm=='joint' and ref=='fixed':
                for c in cells:
                    delta=(pd.DataFrame(test.loc[c].bytf.tolist())-pd.DataFrame(base.loc[c].bytf.tolist())).mean()
                    tfs.append(dict(cell=c,budget=b,delta=delta.mean(),n=len(delta),wins=(delta>0).sum(),p=wilcoxon(delta).pvalue))
for rows,file in [(pairs,'contrasts'),(tfs,'tf')]:
    table=pd.DataFrame(rows)
    table['holm']=multipletests(table.p,method='holm')[1]
    table.to_csv(out/f'{file}.csv',index=False)
print(pd.DataFrame(pairs).query('arm=="joint" and ref=="fixed"').round(5).to_string(index=False))
for arm in ['joint','adaptive','shuffled']:
    x=select(data,arm)
    print(arm,pd.DataFrame(x.alpha.tolist(),index=x.index,columns=['motif','STRING','GF']).groupby(level=2).mean().round(3))
