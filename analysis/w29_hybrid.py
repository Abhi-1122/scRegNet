"""Cross-fitted combination of a target-augmented conditional model and the two GMM predictions."""
from w29_gmm import biological,mixture_features,KFold,LogisticRegression
from w29_target import views,kernels,Pool,pair_feats,fit
from w28_common import *
dest=Path('analysis/out/w29hybrid')
arms=['hybrid','hybrid_plus']
def worker(job):
    c,i=job
    p=Path('data')/c/'TFs+500'
    x=pd.read_csv(p/'BL--ExpressionData.csv',index_col=0)
    pf=pair_feats('pearson,spearman,motif',x.values,str(p)+'/')
    F=np.column_stack(list(views(c,x,p).values()))
    resp=biological(c,x)
    train,test=split(c,i)
    ids=np.unique(train.TF)
    K=kernels(c,ids,x.index)
    def features(t,q):
        assert np.array_equal(np.unique(t.TF),ids)
        q=q[['TF','Target']]
        h,_=fit(t,q,pf,.35,.25,arm='joint',priors=K,target=(F,.40,.18),nonlinear=True)
        base,_=fit(t,q,pf,.35,.25)
        return np.c_[h,mixture_features(t,q,resp),base]
    for b in (20,30):
        t=subset(train,test,b)
        X=np.full((len(t),4),np.nan)
        for tr,v in KFold(n_splits=3,shuffle=True,random_state=29030+i).split(t):
            X[v]=features(t.iloc[tr],t.iloc[v])
        assert np.isfinite(X).all()
        V=features(t,test)
        assert np.allclose(V[:,3],np.load(root/f'{c}_{i}_{b}.npz')['scores'],atol=1e-9,rtol=0)
        for j,arm in enumerate(arms):
            model=LogisticRegression(C=1,max_iter=300).fit(X[:,:3+j],t.Label)
            assert model.n_iter_[0]<300
            z=model.decision_function(V[:,:3+j])
            r=dict(cell=c,split=i,budget=b,arm=arm,coeff=model.coef_.tolist(),**score(test,z))
            file=dest/f'{c}_{i}_{b}_{arm}.json'
            file.with_suffix('.tmp').write_text(json.dumps(r))
            file.with_suffix('.tmp').replace(file)
        print(c,i,b,flush=True)
if __name__=='__main__':
    with Pool(6) as pool:pool.map(worker,[(c,i) for c in ['mESC','hESC','hHEP','mHSC-E'] for i in range(5)],chunksize=1)
