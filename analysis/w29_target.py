"""Hierarchical target regression. Same masks and benchmarks as W28."""
from w29_prior import kernels,fit,pair_feats,Pool,torch
from w28_common import *
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler,normalize
dest=Path('analysis/out/w29target')
arms=['target','shared_target','expression','motifs','gf','permuted','nonlinear','combined','no_tf_prior']
def z(X):
    return StandardScaler().fit_transform(np.nan_to_num(X)).clip(-3,3)
def pc(X):
    return z(PCA(12,svd_solver='randomized',random_state=29).fit_transform(X))
def views(c,x,p):
    X=x.values
    avg=X.mean(1)
    expr=np.c_[z(np.c_[avg,X.std(1),(X!=0).mean(1),np.quantile(X,[.1,.5,.9,.99],axis=1).T]),pc(z(X.T).T)]
    def profile(k):
        m=np.load(p/f'motif/{k}.npy').astype(float)
        m=m[np.isfinite(m).any(axis=1)].T
        if k=='motif_hits':m=np.log1p(m)
        missing=~np.isfinite(m).any(1)
        m=np.where(np.isfinite(m),m,np.nanmean(m,axis=0))
        return np.c_[z(np.c_[m.mean(1),m.std(1),missing]),pc(z(m))]
    mo=np.c_[profile('motif_max'),profile('motif_hits')]
    f=f'scFM/Geneformer/{c}_500'
    em=pd.read_csv(f+'_gene_embeddings.csv',index_col=0)
    g=em[~em.index.duplicated()].reindex(pd.read_csv(f+'.csv').ensembl_id).to_numpy()
    gf=pc(normalize(np.nan_to_num(g)))
    return {k:v/np.sqrt(v.shape[1]) for k,v in zip(arms[2:5],[expr,mo,gf])}
def worker(c):
    p=Path('data')/c/'TFs+500'
    x=pd.read_csv(p/'BL--ExpressionData.csv',index_col=0)
    pf=pair_feats('pearson,spearman,motif',x.values,str(p)+'/')
    V=views(c,x,p)
    allf=np.column_stack(list(V.values()))
    K=kernels(c,np.unique(split(c,0)[0].TF),x.index)
    for i in range(5):
        tr,te=split(c,i)
        for b in [20,30]:
            t=subset(tr,te,b)
            ref=json.loads((root/f'{c}_{i}_{b}_fixed.json').read_text())
            assert ref['train']==digest(t) and ref['test']==digest(te)
            for arm in arms:
                file=dest/f'{c}_{i}_{b}_{arm}.json'
                if file.exists():continue
                F=V.get(arm,allf)
                if arm=='permuted': F=F[np.random.default_rng(2904+i).permutation(len(F))]
                target=(F,.40,0 if arm=='shared_target' else .18)
                s,_=fit(t,te[['TF','Target']],pf,.35,.25,arm='joint',priors=None if arm=='no_tf_prior' else K,
                        target=None if arm=='nonlinear' else target,nonlinear=arm in ('nonlinear','combined'))
                r=dict(cell=c,split=i,budget=b,arm=arm,**score(te,s))
                file.with_suffix('.tmp').write_text(json.dumps(r))
                file.with_suffix('.tmp').replace(file)
            print(c,i,b,flush=True)
if __name__=='__main__':
    dest.mkdir(parents=True,exist_ok=True)
    with Pool(4) as pool:pool.map(worker,cells)
