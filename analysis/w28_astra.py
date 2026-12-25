"""Fixed-prior conditional logistic model. Run from project root with python3.12."""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
import torch
from src.pair_gnn import pair_feats, subsample, metrics
from w26_swap import swap



def predict(train, test, pf, interaction):
    # Compute every conditional on the TF by gene matrix at once.
    ids, ix = np.unique(train.TF, return_inverse=True)
    jx = np.searchsorted(ids, test.TF)
    assert np.array_equal(ids[jx], test.TF)
    n = len(ids)
    Y = torch.zeros(n, len(pf), dtype=torch.float64)
    M = torch.zeros_like(Y)
    train_index = ix, train.Target.to_numpy()
    Y[train_index] = torch.tensor(train.Label.to_numpy(), dtype=Y.dtype)
    M[train_index] = 1
    assert M.sum() == len(train) and not M[jx, test.Target.to_numpy()].any()
    rate = (Y.sum(1, keepdim=True)+.5)/(M.sum(1, keepdim=True)+1)
    R = Y - rate*M
    # Never include the queried TF's observations in its own predictors.
    other = 1-torch.eye(n,dtype=Y.dtype)
    residual = (other@R)/(1+other@(M*(rate*(1-rate)))).sqrt()
    degree = torch.log1p(other@Y)
    neg = torch.log1p(other@(M-Y))
    pair = torch.tensor(pf[ids], dtype=Y.dtype)
    X = torch.cat([torch.stack([residual, degree, neg], 2), pair], 2)
    X = X - X.mean(1, keepdim=True)
    k = X.shape[2]
    # Fixed Gaussian priors, TF-specific intercepts and partially pooled slopes.
    beta = torch.zeros(1,k, dtype=Y.dtype, requires_grad=True)
    delta = torch.zeros(n,k, dtype=Y.dtype, requires_grad=True)
    a = torch.zeros(n,1, dtype=Y.dtype, requires_grad=True)
    w = torch.zeros(n,n, dtype=Y.dtype, requires_grad=True)
    pars = [beta,delta,a,w]
    opt = torch.optim.LBFGS(pars, max_iter=65, line_search_fn="strong_wolfe")
    def logits():
        return (torch.logit(rate) + 1.5*a +
                (X*(beta+0.25*delta)[:,None,:]).sum(2) +
                interaction*((w*other)@R))
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits(),Y,weight=M,reduction='sum') + .5*sum(p.square().sum() for p in pars)
        loss.backward()
        return loss
    opt.step(closure)
    return logits().detach().numpy()[jx, test.Target.to_numpy()]


def run():
    torch.set_num_threads(1)
    rows = []
    for cell in ['hESC','hHEP','mHSC-E','mESC']:
        path = f'data/{cell}/TFs+500/'
        train = pd.read_csv(path+'Train_set.csv', index_col=0)
        test = pd.read_csv(path+'Test_set.csv', index_col=0)
        x = pd.read_csv(path+'BL--ExpressionData.csv', index_col=0).values
        pf = pair_feats('pearson,spearman,motif', x, path)
        for frac in [.4,.3,.2,.1]:
            for seed in range(3):
                tr = subsample(train,test,frac,seed)
                for arm, interaction in [('conditional',.35),('no_interaction_matrix',0)]:
                    s = predict(tr,test,pf,interaction)
                    rows.append(dict(cell=cell,frac=frac,seed=seed,arm=arm,n=len(tr),
                        **metrics(test.Label.values,s,test.TF.values),swap=swap(test,s)['accuracy']))
            df = pd.DataFrame(rows)
            df.to_csv('analysis/out/w28_astra.csv',index=False)
            print(cell,frac,df.tail(6).groupby('arm')[['auc','aupr','within','swap']].mean(),flush=True)
    print(df.groupby(['frac','arm'])[['auc','aupr','within','swap']].mean())


if __name__ == '__main__':
    run()
