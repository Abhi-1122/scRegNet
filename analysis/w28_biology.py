"""TF pair associations at fixed 40%. Permute TF identities jointly across all five fits."""
from w28_common import *
import re,sys
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
meta=pd.read_csv(sys.argv[1],sep='\t',low_memory=False)
meta=meta[(meta.tax_group=='vertebrates') & meta.family.notna() & ~meta.name.str.contains('::')].copy()
meta['symbol']=meta.name.str.upper().str.replace(r'\(VAR\.\d+\)','',regex=True)
family=meta.groupby('symbol').family.apply(set).to_dict()
rng=np.random.default_rng(2801)
rows=[]
for c in cells:
    p=Path('data')/c/'TFs+500'
    names=pd.read_csv(p/'BL--ExpressionData.csv',index_col=0,usecols=[0]).index.to_numpy()
    genes=pd.read_csv(p/'TF.csv')
    assert np.array_equal([s.upper() for s in names[genes["index"]]],genes.TF.str.upper())
    ws=[]; phis=[]
    for i in range(5):
        z=np.load(root/f'{c}_{i}_40.npz')
        ids=z['ids']
        w=z['W']
        assert (np.diag(w)==0).all()
        ws.append((w+w.T)/2)
        _,te=split(c,i)
        # Only use the held-out targets observed for both TFs.
        phis.append(te.pivot(index='Target',columns='TF',values='Label')[ids].corr(min_periods=20).values)
    symbols=[x.upper() for x in names[ids]]
    fam=[family.get(x,set()) for x in symbols]
    fam_mat=np.array([[float(bool(a&b)) if len(a)==len(b)==1 else np.nan for b in fam] for a in fam])
    e=pd.read_csv(next((p/'STRING').glob('*.weighted_edges.csv')))
    mapping=pd.read_csv(next((p/'STRING').glob('*.gene_to_string_mapping.csv')))
    mapped=set(mapping.queryItem.str.upper())
    idx={s:k for k,s in enumerate(symbols) if s in mapped}
    def string_mat(column,threshold):
        m=np.full_like(w,np.nan)
        ix=list(idx.values())
        m[np.ix_(ix,ix)]=0
        for a,b in e.loc[e[column]>=threshold,['node_u','node_v']].itertuples(index=False):
            if a.upper() in idx and b.upper() in idx:
                j,k=idx[a.upper()],idx[b.upper()]
                m[j,k]=m[k,j]=1
        return m
    for kind,mats in [('family',[fam_mat]),('STRING700',[string_mat('score',.7)]),
                      ('experimental',[string_mat('escore',.0001)]),('heldout_phi',phis)]:
        I=np.where(np.isfinite(mats[0]).any(axis=1))[0] if len(mats)==1 else np.arange(len(w))
        u,v=np.triu_indices(len(I),1)
        def norm(x):
            x=x-x.mean()
            return x/np.linalg.norm(x)
        models=[np.mean(ws,axis=0)] if len(mats)==1 else ws
        terms=[]; coverage=[]
        for M,W in zip(mats,models):
            x=M[I[u],I[v]]
            ok=np.isfinite(x)
            if np.unique(x[ok]).size<2: continue
            # Spearman correlation for phi, rank-biserial difference (2*AUC-1) for binary annotations.
            y=x[ok]
            if len(mats)==1:
                terms.append((W,u[ok],v[ok],y))
            else: terms.append((W,u[ok],v[ok],norm(rankdata(y))))
            coverage.append(ok.sum())
        if not terms:
            rows.append(dict(cell=c,test=kind,tfs=len(I),pairs=len(u),positive=0))
            continue
        def stat(perm):
            vals=[]
            for W,a,b,y in terms:
                r=rankdata(W[perm[a],perm[b]])
                if len(mats)==1:
                    vals.append((r[y==1].mean()-r[y==0].mean())*2/len(r))
                else: vals.append(norm(r)@y)
            return np.mean(vals)
        obs=stat(I)
        null=np.array([stat(rng.permutation(I)) for _ in range(1999)])
        rows.append(dict(cell=c,test=kind,tfs=len(I),pairs=np.mean(coverage),positive=int(y.sum()) if len(mats)==1 else None,effect=obs,p=(1+(abs(null)>=abs(obs)).sum())/2000))
d=pd.DataFrame(rows)
d['holm']=multipletests(d.p.fillna(1),method='holm')[1]
print(d.round(4).to_string(index=False))
d.to_csv(root/'biology.csv',index=False)
