"""Fixed-prior conditional logistic model. Run from project root with python3.12."""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
import torch
from src.pair_gnn import pair_feats, subsample, metrics
from w26_swap import swap



def fit(train, test, pf, interaction, slope, arm='fixed', *, priors=None, detail=None, target=None, nonlinear=False):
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
    if arm=='positive_context':
        R=Y
        neg=torch.zeros_like(neg)
        residual=torch.zeros_like(residual)
    if arm=='no_counts':
        residual,degree,neg=[torch.zeros_like(Y) for _ in range(3)]
    pair = torch.tensor(pf[ids], dtype=Y.dtype)
    if arm in ('no_expression','no_pairs'): pair[:,:,:2]=0
    if arm in ('no_motif','no_pairs'): pair[:,:,2:]=0
    X = torch.cat([torch.stack([residual, degree, neg], 2), pair], 2)
    X = X - X.mean(1, keepdim=True)
    k = X.shape[2]
    # Fixed Gaussian priors, TF-specific intercepts and partially pooled slopes.
    beta = torch.zeros(1,k, dtype=Y.dtype, requires_grad=True)
    delta = torch.zeros(n,k, dtype=Y.dtype, requires_grad=True)
    a = torch.zeros(n,1, dtype=Y.dtype, requires_grad=True)
    w = torch.zeros(n,n, dtype=Y.dtype, requires_grad=True)
    pars = [beta,delta,a,w]
    use_prior = priors is not None and arm != 'fixed'
    if use_prior:
        K=torch.as_tensor(priors,dtype=Y.dtype)
        assert K.shape==(3,n,n)
        single={'motif':0,'string':1,'geneformer':2}
        if arm in single:
            K=K[single[arm]:single[arm]+1]
        # Learned mean of the Gaussian prior on the directed interaction matrix.
        alpha=torch.zeros(len(K),dtype=Y.dtype,requires_grad=True)
        pars.append(alpha)
        info=M.sum(1)*rate[:,0]*(1-rate[:,0])
        reliability=(info/(info+12)).sqrt()
        strength=reliability[:,None]*reliability[None,:]
        adaptive=arm in ('adaptive','shrink_only')
        scale=interaction*strength.sqrt() if adaptive else interaction
        L=K.mean(0)
        L=(L+L.T)/2
        L=torch.diag(L.sum(1))-L
        def weights():
            mean=(alpha[:,None,None]*K).sum(0)*.5
            if arm in ('shrink_only','smooth'): mean=0
            if arm=='adaptive': mean=mean*(2-strength)
            return (scale*w+mean)*other
    if target is not None:
        F,common,local=target
        F=torch.as_tensor(F,dtype=Y.dtype)
        b0=torch.zeros(1,F.shape[1],dtype=Y.dtype,requires_grad=True)
        bi=torch.zeros(n,F.shape[1],dtype=Y.dtype,requires_grad=True)
        pars.extend([b0,bi])
    if nonlinear:
        # Population-level corrections to the evidence from other regulators.
        pos,neg=other@Y,other@(M-Y)
        info=other@(M*(rate*(1-rate)))
        Z=torch.stack([(pos==0).double(),(neg==0).double(),
            torch.log1p(pos+neg),torch.sqrt(1+info),residual.abs(),
            residual/(1+info),torch.tanh(residual),residual.square().clip(max=9)],2)
        Z=Z-Z.mean(1,keepdim=True)
        gamma=torch.zeros(Z.shape[2],dtype=Y.dtype,requires_grad=True)
        pars.append(gamma)
    opt = torch.optim.LBFGS(pars, max_iter=65, line_search_fn="strong_wolfe")
    def logits():
        extra=(common*b0+local*bi)@F.T if target is not None else 0
        if nonlinear: extra=extra+Z@gamma
        return (torch.logit(rate) + 1.5*a + extra +
                (X*(beta+slope*delta)[:,None,:]).sum(2) +
                (weights()@R if use_prior else interaction*((w*other)@R)))
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits(),Y,weight=M,reduction='sum') + .5*sum(p.square().sum() for p in pars)
        if use_prior and arm=='smooth':
            # Adjacent regulators should use similar conditional coefficients.
            z=w*other
            loss=loss+.25*(z*(L@z)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    if use_prior and detail is not None:
        detail['alpha']=alpha.detach().tolist()
    W=weights() if use_prior else interaction*w*other
    return logits().detach().numpy()[jx, test.Target.to_numpy()], W.detach().numpy()
