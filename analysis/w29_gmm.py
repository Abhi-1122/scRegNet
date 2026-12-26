"""Exploratory GMM variants on frozen W28 masks, only at 20/30%.
Run from repo root with python3.12 analysis/w29_gmm.py.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from w28_common import cells, root, split, digest, subset, score
from w28_variant import fit,pair_feats
from pathlib import Path
import json
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.special import softmax, logit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from src.pair_gnn import feat_variant
import torch
torch.set_num_threads(1)
OUT=Path('analysis/out/w29gmm')
OUT.mkdir(parents=True,exist_ok=True)
ARMS=['fixed','feature_gmm','masked_gmm','calibrated','feature_stack','masked_stack','both_stack']
def biological(c,x):
    # Preserve all genes regardless of missing embeddings. PCA fits label-free input only.
    f=f'scFM/Geneformer/{c}_500'
    g=pd.read_csv(f+'.csv')
    assert np.array_equal(g.gene.str.upper(),x.index.str.upper())
    m=pd.read_csv(f+'_gene_embeddings.csv',index_col=0)
    gf=m[~m.index.duplicated()].reindex(g.ensembl_id).to_numpy()
    gf=np.where(np.isfinite(gf),gf,np.nanmean(gf,axis=0))
    def pc(M,k):
        return StandardScaler().fit_transform(PCA(n_components=k,random_state=290).fit_transform(M))
    raw=x.values.astype(float)
    ex=StandardScaler().fit_transform(raw.T).T
    stats=feat_variant('stats',ex,raw)
    features=np.c_[pc(stats,4),pc(ex,6),pc(gf,8)]
    resp=[]
    for k in [5,12]:
        mix=GaussianMixture(k,covariance_type='diag',reg_covar=.1,n_init=3,random_state=290,max_iter=200)
        mix.fit(features)
        assert mix.converged_
        resp.append(mix.predict_proba(features))
    return resp

def mixture_features(train,query,resp):
    # Rows are target genes, columns are TFs. Unobserved entries never enter the likelihood.
    ids,t=np.unique(train.TF,return_inverse=True)
    pos=np.searchsorted(ids,query.TF)
    assert np.array_equal(ids[pos],query.TF)
    Y=np.zeros((len(resp[0]),len(ids)))
    M=np.zeros_like(Y)
    Y[train.Target,t]=train.Label
    M[train.Target,t]=1
    assert M.sum()==len(train) and not M[query.Target,pos].any()
    p=(Y.sum(0)+.5)/(M.sum(0)+1)
    r=Y-M*p
    # Fixed diagonal Gaussian noise. Shared mean prior equivalent to 5 extra observations.
    variance=np.maximum(.09,p*(1-p))
    feature_scores=[]; masked_scores=[]
    def predict(q):
        mu=(q.T@r)/(q.T@M+5)
        return logit(np.clip(p[pos]+(q@mu)[query.Target,pos],1.e-5,1-1.e-5))
    for bio in resp:
        feature_scores.append(predict(bio))
        k=bio.shape[1]
        for start in [0,1,2]:
            if start==0: q=bio.copy()
            else: q=np.eye(k)[np.random.default_rng(2900+start).integers(k,size=len(Y))]
            for _ in range(40):
                mu=(q.T@r)/(q.T@M+5)
                # EM posterior on available labels. The class-constant squared residual cancels.
                logits=np.log(q.sum(0)+1)+r@(mu/variance).T-.5*M@(mu**2/variance).T
                new=softmax(logits,axis=1)
                if np.max(np.abs(new-q))<1.e-5:
                    q=new; break
                q=new
            masked_scores.append(predict(q))
    return np.column_stack((np.mean(feature_scores,axis=0),np.mean(masked_scores,axis=0)))

def worker(job):
    c,i=job
    tr,te=split(c,i)
    q=te[['TF','Target']]
    path=f'data/{c}/TFs+500/'
    x=pd.read_csv(path+'BL--ExpressionData.csv',index_col=0)
    resp=biological(c,x)
    pf=pair_feats('pearson,spearman,motif',x.values,path)
    for b in [20,30]:
        out=OUT/f'{c}_{i}_{b}.csv'
        if out.exists(): continue
        t=subset(tr,te,b)
        ref=json.loads((root/f'{c}_{i}_{b}_fixed.json').read_text())
        assert ref['train']==digest(t) and ref['test']==digest(te)
        base=np.load(root/f'{c}_{i}_{b}.npz')['scores']
        Xte=np.c_[base,mixture_features(t,q,resp)]
        X=np.full((len(t),3),np.nan)
        for train_idx,valid_idx in KFold(n_splits=3,shuffle=True,random_state=29030+i).split(t):
            sub=t.iloc[train_idx]
            valid=t.iloc[valid_idx][['TF','Target']]
            pred,_=fit(sub,valid,pf,.35,.25)
            X[valid_idx]=np.c_[pred,mixture_features(sub,valid,resp)]
        assert np.isfinite(X).all()
        models=[base,Xte[:,1],Xte[:,2]]
        for cols in [[0],[0,1],[0,2],[0,1,2]]:
            m=LogisticRegression(C=1,max_iter=300).fit(X[:,cols],t.Label)
            models.append(m.decision_function(Xte[:,cols]))
        rows=[]
        for arm,pred in zip(ARMS,models):
            met=score(te,pred)
            met.pop('bytf')
            if arm=='fixed':
                assert max(abs(v-ref[k]) for k,v in met.items())<1e-9
            rows.append(dict(cell=c,split=i,budget=b,arm=arm,n=len(t),**met))
        pd.DataFrame(rows).to_csv(out.with_suffix('.tmp'),index=False)
        out.with_suffix('.tmp').replace(out)
        print(c,i,b,'complete',flush=True)
if __name__=='__main__':
    with Pool(3) as pool:
        pool.map(worker,[(c,i) for i in range(5) for c in ['mESC','hESC','hHEP','mHSC-E']],chunksize=1)
    d=pd.concat([pd.read_csv(OUT/f'{c}_{i}_{b}.csv') for c in cells for i in range(5) for b in [20,30]],ignore_index=True)
    assert len(d)==280 and not d.duplicated(['cell','split','budget','arm']).any()
    d.to_csv(OUT/'scores.csv',index=False)
    print(d.groupby(['budget','arm'])[['auc','ap','within']].mean().round(6))
