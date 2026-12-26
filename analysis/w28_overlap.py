"""Compare TF weight and direct empirical TF correlation, using identical eligible pairs."""
from w28_common import *
from scipy.stats import spearmanr
rows=[]
for c in cells:
    for i in range(5):
        tr,te=split(c,i)
        tr=subset(tr,te,40)
        z=np.load(root/f'{c}_{i}_40.npz')
        def phi(d):
            return d.pivot(index='Target',columns='TF',values='Label')[z['ids']].corr(min_periods=20).to_numpy()
        W=z['W']
        S=(W+W.T)/2
        t,e=phi(tr),phi(te)
        mask=np.triu(np.isfinite(t)&np.isfinite(e),1)
        def rho(x,y):return spearmanr(x[mask],y[mask]).statistic
        rows.append(dict(cell=c,split=i,n=mask.sum(),weight=rho(S,e),train_phi=rho(t,e),agreement=rho(S,t)))
d=pd.DataFrame(rows)
d.to_csv(root/'overlap.csv',index=False)
print(d.groupby('cell').mean().round(4))
