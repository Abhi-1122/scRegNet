"""Same-species W27 transfer, one process per target and seed."""
from pathlib import Path
import sys, json, time, concurrent.futures, subprocess, os
out=Path('analysis/out/pair')
sources={'hESC':'hHEP','hHEP':'hESC','mHSC-E':'mESC','mESC':'mHSC-E'}
def worker(c,s):
    motif = os.getenv("W27_MOTIF") == "1"
    prefix = "w27m" if motif else "w27"
    fractions = os.getenv("W27_FRACS", "f20,f10").split(",")
    if all((out/f"{prefix}_{c}_{f}_{arm}_s{s}.json").exists() for f in fractions for arm in ("transfer","scratch")): return
    sys.path.insert(0,'.')
    if os.getenv('W27_ADA'):
        import w27_pair as p
    else:
        from src import pair_gnn as p
    from w26_swap import swap
    import torch, numpy as np
    from argparse import Namespace
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src=sources[c]
    def args(cell,f):
        j=json.loads((out/f'w24_{cell}_{f}_herogfpf_s{s}.json').read_text())
        # Use only the archived protocol, never its fitted epochs or metrics.
        return Namespace(**{**j['args'],'feat':'stats','pair_x':'raw','motif_graph':motif})
    start=time.time()
    a=args(src,'full')
    a.val_frac=0
    ds=p.prepare(a,dev)
    initial=p.fit(a,ds,dev,15,False,pretrain=True)
    print(c,s,'pretrained',time.time()-start,flush=True)
    for f in fractions:
        a=args(c,f)
        d=p.prepare(a,dev)
        b=Namespace(**{**vars(a),'val_frac':0})
        full=p.prepare(b,dev)
        for arm,state in [('transfer',initial),('scratch',None)]:
            name=f'{prefix}_{c}_{f}_{arm}_s{s}'
            path=out/(name+'.json')
            if path.exists(): continue
            _,best=p.fit(a,d,dev,a.epochs,True,initial=state,validation_only=True)
            metrics,(scores,_,_)=p.fit(b,full,dev,best['epoch'],False,initial=state)
            te=full['te']
            np.savez_compressed(out/(name+'.npz'),logit=scores,tf=te.TF,tgt=te.Target,y=te.Label)
            metrics['swap']=swap(te,scores)['accuracy']
            row=dict(name=name,source=src if state else None,args=vars(a),epoch=best['epoch'],n=len(full['tr']),refit=metrics)
            path.with_suffix('.tmp').write_text(json.dumps(row))
            path.with_suffix('.tmp').replace(path)
            print(name,metrics,flush=True)
def launch(job):
    c,s=job
    return subprocess.call([sys.executable,__file__,c,str(s)])
if __name__=='__main__':
    if len(sys.argv)>1: worker(sys.argv[1],int(sys.argv[2]))
    else:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            sys.exit(any(list(pool.map(launch,[(c,s) for s in range(3) for c in sources]))))
