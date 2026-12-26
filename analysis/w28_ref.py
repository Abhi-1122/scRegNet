import sys
sys.path.insert(0,'.')
from w28_common import *
from types import SimpleNamespace as NS
import torch,w28_pair as p
c,i=sys.argv[1],int(sys.argv[2])
full,te=split(c,i)
for b in [74,40,30,20]:
    arm='sc' if b==74 else 'sage'
    if (root/f'{c}_{i}_{b}_{arm}.json').exists(): continue
    base='full_sc' if b==74 else 'f40_herogfpf'
    cfg=json.loads(Path(f'analysis/out/pair/w24_{c}_{base}_s0.json').read_text())['args']
    cfg.update(seed=28101+i,split_seed=28101+i,label_frac=0,pair_x='raw')
    a=NS(**cfg)
    tr=subset(full,te,b)
    D=p.prepare(a,'cuda',(tr,te))
    _,best=p.fit(a,D,'cuda',a.epochs,True,validation_only=True)
    a.val_frac=0
    D=p.prepare(a,'cuda',(tr,te))
    m,(s,_,_)=p.fit(a,D,'cuda',best['epoch'],False)
    result=score(te,s)
    assert np.allclose([m['auc'],m['aupr'],m['within']],[result[k] for k in ['auc','ap','within']])
    root.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(root/f'{c}_{i}_{b}_{arm}.npz',scores=s)
    save(c,i,b,arm,tr,te,s,epoch=best['epoch'],**result)
    print(c,i,b,best['epoch'],m,flush=True)
