from w28_common import *
from w28_astra import predict,pair_feats,subsample,torch
from w26_swap import swap
import sys
torch.set_num_threads(1)
c=sys.argv[1]
p=f'data/{c}/TFs+500/'
x=pd.read_csv(p+'BL--ExpressionData.csv',index_col=0).values
pf=pair_feats('pearson,spearman,motif',x,p)
a,t=data(c)
pilot=pd.read_csv('analysis/out/w28_astra.csv')
root.mkdir(parents=True,exist_ok=True)
def query(d):
    return d[['TF','Target']]
for r in pilot[pilot.cell==c].itertuples():
    tr=subsample(a,t,r.frac,r.seed)
    z=predict(tr,query(t),pf,.35 if r.arm=='conditional' else 0)
    m=score(t,z)
    from src.pair_gnn import within_tf8
    assert len(tr)==r.n and np.allclose([r.auc,r.aupr,r.within,r.within8,r.swap],
        [m['auc'],m['ap'],m['within'],within_tf8(t.Label.values,z,t.TF.values),swap(t,z)['accuracy']],atol=1e-9,rtol=0)
print(c,'pilot reproduced',flush=True)
(root/f'{c}.audit').write_text('24')
from w28_variant import fit
for i in range(5):
    train,te=split(c,i)
    for b in [40,30,20]:
        tr=subset(train,te,b)
        assert set(tr.TF)==set(te.TF)
        n=int(.9*len(tr))
        inner,val=tr.iloc[:n],tr.iloc[n:]
        # Validation criterion and deterministic tie order fixed across all cells.
        grid=[(w,h) for w in (.35,0,.15,.7) for h in (.25,.05,.6)]
        vals=[score(val,fit(inner,query(val),pf,w,h)[0])['within'] for w,h in grid]
        best=grid[int(np.argmax(vals))]
        arms={'fixed':(.35,.25),'tuned':best,'no_matrix':(0,.25),'shared':(.35,0),
              'no_expression':(.35,.25),'no_motif':(.35,.25),'no_counts':(.35,.25),
              'positive_context':(.35,.25),'no_pairs':(.35,.25)}
        for arm,(w,h) in arms.items():
            s,W=fit(tr,query(te),pf,w,h,arm)
            if arm=='fixed':
                assert np.allclose(s,predict(tr,query(te),pf,.35),rtol=0,atol=1e-10)
                np.savez_compressed(root/f'{c}_{i}_{b}.npz',scores=s,W=W,ids=np.unique(tr.TF))
            save(c,i,b,arm,tr,te,s,w=w,h=h,zero=int((tr.groupby('TF').Label.sum()==0).sum()),**score(te,s))
        print(c,i,b,best,flush=True)
