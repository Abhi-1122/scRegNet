"""Biological partial pooling for W28. Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1."""
from w28_common import *
import torch, sys
from w28_variant import fit,pair_feats
from sklearn.preprocessing import normalize
from multiprocessing import Pool
torch.set_num_threads(1)
dest=Path('analysis/out/w29prior')
arms=['joint','adaptive','smooth','motif','string','geneformer','shrink_only','shuffled','fixed']
def kernels(c,ids,genes):
    p=Path('data')/c/'TFs+500'
    # Pairwise correlation of promoter score profiles. Absent profiles give no edges.
    m=np.load(p/'motif/motif_max.npy')[ids].astype(float)
    valid=np.isfinite(m)
    m=np.nan_to_num(m-np.nansum(m,1,keepdims=True)/valid.sum(1,keepdims=True).clip(1))
    m=normalize(m)
    symbols={genes[t].upper():j for j,t in enumerate(ids)}
    e=pd.read_csv(next((p/'STRING').glob('*.weighted_edges.csv')))
    A=np.zeros((len(ids),len(ids)))
    for u,v,x in e[['node_u','node_v','score']].itertuples(index=False):
        i,j=symbols.get(u.upper()),symbols.get(v.upper())
        if i is not None and j is not None:
            A[i,j]=A[j,i]=max(A[i,j],x)
    f=f'scFM/Geneformer/{c}_500'
    g=pd.read_csv(f+'.csv')
    assert np.array_equal(g.gene.str.upper(),genes.str.upper())
    emb=pd.read_csv(f+'_gene_embeddings.csv',index_col=0)
    emb=emb[~emb.index.duplicated()].reindex(g.ensembl_id).to_numpy()
    ok=np.isfinite(emb).all(1)&(np.nan_to_num(emb)!=0).any(1)
    gf=normalize(np.where(ok[:,None],emb-emb[ok].mean(0),0))[ids]
    K=np.stack([m@m.T,A,gf@gf.T])
    K*=1-np.eye(len(ids))
    # Retain positive similarities. Emphasize stronger similarities without amplifying tiny rows.
    K=np.maximum(K,0)**2
    K/=np.maximum(np.linalg.norm(K,axis=2,keepdims=True),.1)
    assert np.isfinite(K).all()
    return K
def worker(job):
    c,i=job
    tr,te=split(c,i)
    path=f'data/{c}/TFs+500/'
    x=pd.read_csv(path+'BL--ExpressionData.csv',index_col=0)
    pf=pair_feats('pearson,spearman,motif',x.values,path)
    ids=np.unique(tr.TF)
    K=kernels(c,ids,x.index)
    perm=np.random.default_rng(29030+i).permutation(len(ids))
    for b in [20,30,40]:
        supplied=subset(tr,te,b)
        assert np.array_equal(ids,np.unique(supplied.TF))
        ref=json.loads((root/f'{c}_{i}_{b}_fixed.json').read_text())
        assert ref['train']==digest(supplied) and ref['test']==digest(te)
        for arm in ['fixed']+arms[:-1]:
            target=dest/f'{c}_{i}_{b}_{arm}.json'
            if target.exists(): continue
            detail={}
            k=K[:,perm,:][:,:,perm] if arm=='shuffled' else K
            s,W=fit(supplied,te[['TF','Target']],pf,.35,.25,arm=arm,priors=k,detail=detail)
            assert not np.diag(W).any()
            if arm=='fixed':
                assert np.allclose(s,np.load(root/f'{c}_{i}_{b}.npz')['scores'],rtol=0,atol=1e-9)
            metrics=score(te,s)
            row=dict(cell=c,split=i,budget=b,arm=arm,**detail,**metrics)
            target.with_suffix('.tmp').write_text(json.dumps(row))
            target.with_suffix('.tmp').replace(target)
        print(c,i,b,flush=True)
if __name__=='__main__':
    dest.mkdir(exist_ok=True,parents=True)
    with Pool(6) as pool:
        pool.map(worker,[(c,i) for c in ['mESC','hESC','hHEP','mHSC-E'] for i in range(5)],chunksize=1)
