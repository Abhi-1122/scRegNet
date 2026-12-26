from w28_common import *
from itertools import product
from statsmodels.stats.multitest import multipletests
out=Path('analysis/out/w29target')
def read(path,n):
    x=pd.DataFrame(json.loads(p.read_text()) for p in path.glob('*.json'))
    assert len(x)==n
    return x
m=['auc','ap','within']
keys=['cell','split','budget','arm']
prior=pd.read_csv(root/'seeds.csv')
sc=prior[prior.arm=='sc'].set_index(['cell','split']).sort_index()
g=pd.read_csv(out.parent/'w29gmm/scores.csv')
target=read(out,360)
d=[g,target,prior[(prior.arm=='sage')&(prior.budget!=40)]]
hybrid=out.parent/'w29hybrid'
if len(list(hybrid.glob('*.json')))==80:d.append(read(hybrid,80))
d=pd.concat([x[keys+m] for x in d],ignore_index=True)
assert not d.duplicated(keys).any() and d.groupby(['arm','budget']).size().eq(20).all()
assert d[m].notna().all().all()
d.to_csv(out/'scores.csv',index=False)
d.groupby(['cell','budget','arm'])[m].mean().to_csv(out/'cells.csv')
means=d.groupby(['budget','arm'])[m].mean()
means.to_csv(out/'means.csv')
print(means.round(6).to_string())
print('scRegNet',sc[m].mean().round(6).to_dict())
rows=[]
signs=np.array(list(product([-1,1],repeat=4)))
for b,v in d.groupby('budget'):
    for name,group in v.groupby('arm'):
        a=group.set_index(['cell','split']).sort_index()
        for ref in ['fixed','sc']:
            base=sc if ref=='sc' else v[v.arm==ref].set_index(['cell','split']).sort_index()
            if name==ref:continue
            delta=a[m]-base[m]
            assert delta.shape==(20,3) and delta.notna().all().all()
            for metric in m:
                e=delta[metric].groupby(level=0).mean().values
                rows.append(dict(arm=name,budget=b,ref=ref,metric=metric,delta=e.mean(),splits=(delta[metric]>0).sum(),cells=(e>0).sum(),p=(np.abs(signs@e)>=abs(e.sum())-1e-12).mean()))
r=pd.DataFrame(rows)
r['holm']=multipletests(r.p,method='holm')[1]
r.to_csv(out/'paired.csv',index=False)
