"""Combine independently rescored W27 results and validate the paired design."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from w27 import sources,out

metrics=['auc','aupr','within']
extension=(Path('analysis/out/w27_40_scores.csv').exists())
fractions=['f10','f20']+(['f40'] if extension else [])
frames=[]
keys=['cell','frac','seed','arm']
for prefix,graph in [('w27','label'),('w27m','motif')]:
    d=pd.read_csv(f'analysis/out/{prefix}_scores.csv').set_index(keys).sort_index()
    assert len(d)==168 and d.index.is_unique
    if extension:
        extra=pd.read_csv(f'analysis/out/{prefix}_40_scores.csv')
        extra=extra[extra.frac=='f40'].set_index(keys)
        assert len(extra)==60 and extra.index.is_unique
        d=pd.concat([d,extra]).sort_index()
    for c in sources:
        for f in fractions:
            for s in range(3):
                for a in ['scratch','transfer']:
                    j=json.loads((out/f'{prefix}_{c}_{f}_{a}_s{s}.json').read_text())
                    assert j['source']==(sources[c] if a=='transfer' else None)
                    cfg=j['args']
                    assert cfg.get('motif_graph',False)==(graph=='motif')
                    assert cfg['frac_seed']==s==cfg['split_seed'] and cfg['label_frac']==int(f[1:])/100
                    key=(c,f,s,a)
                    assert np.allclose(d.loc[key,metrics],[j['refit'][m] for m in metrics])
                    d.loc[key,'swap']=j['refit']['swap']
                    d.loc[key,'rows']=j['n']
    if frames:
        refs=d.index.get_level_values('arm').isin(['scRegNet','ease_gene','dcsbm','lr_pf','W24_SAGE'])
        assert np.allclose(frames[0].loc[d.index[refs],metrics],d.loc[refs,metrics])
        d=d[~refs]
    frames.append(d.assign(graph=graph))
raw=pd.concat(frames).reset_index()
assert raw.groupby(['cell','frac','seed']).rows.nunique().max()==1
raw.loc[raw.arm.isin(['scRegNet','ease_gene','dcsbm','lr_pf','W24_SAGE']),'graph']='reference'
raw['method']=raw.graph+'_'+raw.arm
summary=raw.groupby(['cell','frac','method'])[metrics+['swap']].mean()
summary.to_csv('analysis/out/w27_summary.csv')
print(summary.round(4).to_string())
for graph in ['label','motif']:
    for suffix in ['','_unshared']:
        delta=summary.xs(graph+'_transfer'+suffix,level='method')-summary.xs(graph+'_scratch'+suffix,level='method')
        print(graph,suffix,'transfer minus scratch',delta.round(4).to_string())
