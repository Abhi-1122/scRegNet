"""W27 conventional metrics and transfer sensitivity to shared source pairs."""
import os
prefix=os.getenv("W27_PREFIX","w27")
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from w27 import sources,out

def data(c,split):
    root=Path('data')/c/'TFs+500'
    names=pd.read_csv(root/'BL--ExpressionData.csv',index_col=0,usecols=[0]).index.to_numpy()
    d=pd.read_csv(root/(split+'_set.csv'),index_col=0)
    return d,pd.MultiIndex.from_arrays([names[d.TF],names[d.Target]])

def scores(d,x):
    df=d.assign(score=x)
    within=[roc_auc_score(g.Label,g.score) for _,g in df.groupby('TF') if g.Label.nunique()==2]
    return dict(auc=roc_auc_score(d.Label,x),aupr=average_precision_score(d.Label,x),within=np.mean(within))

rows=[]
for c,source in sources.items():
    te,index=data(c,'Test')
    tr,train=data(c,'Train')
    assert not index.isin(train).any()
    src,known=data(source,'Train')
    novel=~index.isin(known)
    print(c,'target test pairs seen in source training',sum(~novel),'/',len(te),'positive in both',sum((te.Label==1)&index.isin(known[src.Label==1])))
    for s in range(3):
        def add(arm,f,m):
            rows.append(dict(cell=c,arm=arm,frac=f,seed=s,**{k:m[k] for k in ('auc','aupr','within')}))
        def read(stem):
            return json.loads((out/(stem+'.json')).read_text())
        add('scRegNet','full',read(f'w24_{c}_full_sc_s{s}')['refit'])
        for model,family in [('ease_gene','ease'),('dcsbm','stat'),('lr_pf','feat')]:
            add(model,'full',read(f'w25_{c}_full_{family}_s{s}')['arms'][model]['test'])
        for f in os.getenv('W27_FRACS','f10,f20').split(','):
            add('W24_SAGE',f,read(f'w24_{c}_{f}_herogfpf_s{s}')['refit'])
            for arm in ['transfer','scratch']:
                stem=f'{prefix}_{c}_{f}_{arm}_s{s}'
                if not (out/(stem+'.json')).exists(): continue
                j=read(stem)
                with np.load(out/(stem+'.npz')) as z:
                    for key,col in zip(['tf','tgt','y'],['TF','Target','Label']):
                        assert np.array_equal(z[key],te[col])
                    x=z['logit']
                m=scores(te,x)
                assert all(abs(v-j['refit'][k])<1e-7 for k,v in m.items())
                add(arm,f,m)
                add(arm+'_unshared',f,scores(te[novel],x[novel]))
d=pd.DataFrame(rows)
suffix=os.getenv('W27_SUFFIX','')
d.to_csv(f'analysis/out/{prefix}{suffix}_scores.csv',index=False)
print(d.groupby(['cell','frac','arm']).agg({'seed':'size','auc':'mean','aupr':'mean','within':'mean'}).round(4).to_string())
