"""W25: simple models at reduced label fractions, on the same data, subsets, validation split and Test_set as W24.
One job = one (cell, label fraction, seed, family); output analysis/out/pair/<name>.json (test metrics and per-TF AUROC of every arm).
  python -m src.w25_models --name N --cell_type hESC --seed 42 --split_seed 0 --label_frac 0.2 --frac_seed 0 --family stat
Families (arms):
  stat : dcsbm (learned gene blocks), hpf (Poisson factorisation), lsm (latent space), maineff (TF + gene terms only, K=1)  [W12 models]
  feat : lr_base, lr_pf, gbt_nox, gbt_pf, gbt_pfgf  (logistic regression / gradient-boosted trees on a feature table)
  ease : ease_gene, ease_tf  (closed-form linear autoencoder on the TF x gene positive matrix, Steck 2019)
  ae   : aehead, vaehead, pcahead, randhead, basehead  (gene embedding from expression + small MLP head)
Hyperparameters are chosen on the validation slice (within-TF AUROC), then the model is refit on all training rows of the subset;
the test set is scored once. Label-derived features of training rows are out-of-fold (5 folds), those of validation/test rows use all training rows."""
import argparse, json, os, sys, time, warnings
from types import SimpleNamespace as NS
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, '.')
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from src.pair_gnn import prepare, metrics, within_tf, pair_feats
from analysis import w12_stat as W
from analysis.w26_swap import swap

warnings.filterwarnings('ignore')
torch.set_num_threads(2)
FAMILIES = {'stat': ['dcsbm', 'hpf', 'lsm', 'maineff'], 'feat': ['lr_base', 'lr_pf', 'gbt_nox', 'gbt_pf', 'gbt_pfgf'],
            'ease': ['ease_gene', 'ease_tf'], 'ae': ['aehead', 'vaehead', 'pcahead', 'randhead', 'basehead']}


# ---------------------------------------------------------------- data
def context(a, need_gf):
    base = dict(cell_type=a.cell_type, num_TF='500', scfm_folder='scFM', data_folder='data', protocol='random', fold=0, split_seed=a.split_seed,
                emb_feat='none', feat='full', label_frac=a.label_frac, frac_seed=a.frac_seed)
    D = prepare(NS(**base, scfm=int(need_gf), val_frac=0.1), 'cpu')   # training rows minus a 10% stratified validation slice
    D2 = prepare(NS(**base, scfm=0, val_frac=0.0), 'cpu')             # all training rows of the subset (refit)
    tr, te, n = D['tr'], D['te'], D['n']
    assert D2['tr'].equals(tr)
    tfids = np.unique(tr.TF.values)
    assert set(te.TF.values) <= set(tfids)
    tr_in, tr_val = tr.iloc[D['tri']].reset_index(drop=True), tr.iloc[D['vai']].reset_index(drop=True)
    return dict(D=D, n=n, te=te, tr_all=tr, tr_in=tr_in, tr_val=tr_val, val=W.Split(tr_in, tr_val, tfids, n), full=W.Split(tr, te, tfids, n))


def vscore(S, s):
    """validation score used to choose hyperparameters: within-TF AUROC (pooled AUROC if no TF has both classes)"""
    v = within_tf(S.ev_y, s, S.ev_ti)
    return v if np.isfinite(v) else float(roc_auc_score(S.ev_y, s))


# ---------------------------------------------------------------- feature table
def counts(rows, mask, n):
    r = rows[mask]
    return (np.bincount(r.Target.values, weights=r.Label.values, minlength=n), np.bincount(r.Target.values, minlength=n),
            np.bincount(r.TF.values, weights=r.Label.values, minlength=n), np.bincount(r.TF.values, minlength=n))


def label_feats(c, tf, g, m, scale=1.0):
    """TF positive rate, log1p gene in-degree, gene positive rate (smoothed) from count vectors c = (P, L, Pt, Lt)"""
    P, L, Pt, Lt = c
    return np.c_[(Pt[tf] + 5 * m) / (Lt[tf] + 5), np.log1p(P[g] * scale), (P[g] + 5 * m) / (L[g] + 5)]


class Pairs:
    """label-free pair inputs: Pearson/Spearman (ex), motif max / hits / missing flag (mo), Geneformer cosine + gene PCA-8 (gf)"""
    def __init__(s, D, gf):
        s.pf = pair_feats('pearson,spearman,motif', D['x0'], D['path'])
        if gf:
            f = D['f']
            s.fn = f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-9)
            s.gp = StandardScaler().fit_transform(PCA(8, random_state=0).fit_transform(f))

    def __call__(s, rows, groups):
        tf, g = rows.TF.values, rows.Target.values
        out = []
        if 'ex' in groups: out.append(s.pf[tf, g, :2])
        if 'mo' in groups: out.append(s.pf[tf, g, 2:])
        if 'gf' in groups: out += [(s.fn[tf] * s.fn[g]).sum(1)[:, None], s.gp[g]]
        return np.concatenate(out, 1) if out else np.zeros((len(rows), 0))


def design(pairs, tr_rows, ev_rows, groups, seed, n):
    """feature matrices: training rows use out-of-fold label features (5 folds), evaluation rows use all training rows"""
    m = tr_rows.Label.mean()
    fold = np.random.RandomState(seed).randint(0, 5, len(tr_rows))
    Xl = np.zeros((len(tr_rows), 3))
    for k in range(5):
        i = fold == k
        Xl[i] = label_feats(counts(tr_rows, ~i, n), tr_rows.TF.values[i], tr_rows.Target.values[i], m, scale=5 / 4)
    Xe = label_feats(counts(tr_rows, np.ones(len(tr_rows), bool), n), ev_rows.TF.values, ev_rows.Target.values, m)
    return np.c_[Xl, pairs(tr_rows, groups)], np.c_[Xe, pairs(ev_rows, groups)]


def lr_model():
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def hgb(it, seed):
    return HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_depth=4, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=seed)


def fam_feat(c, a):
    pairs, n, seed = Pairs(c['D'], gf=True), c['n'], a.seed
    arms = {'lr_base': ('lr', ''), 'lr_pf': ('lr', 'ex,mo'), 'gbt_nox': ('gbt', 'mo'), 'gbt_pf': ('gbt', 'ex,mo'), 'gbt_pfgf': ('gbt', 'ex,mo,gf')}
    out = {}
    for arm, (kind, groups) in arms.items():
        g = [x for x in groups.split(',') if x]
        Xt, Xv = design(pairs, c['tr_in'], c['tr_val'], g, seed, n)
        Xa, Xe = design(pairs, c['tr_all'], c['te'], g, seed, n)
        if kind == 'lr':
            v = vscore(c['val'], lr_model().fit(Xt, c['tr_in'].Label.values).decision_function(Xv))
            out[arm] = dict(test=lr_model().fit(Xa, c['tr_all'].Label.values).decision_function(Xe), cfg=dict(C=1.0), val=v)
        else:
            mdl = hgb(300, seed).fit(Xt, c['tr_in'].Label.values)
            vs = [vscore(c['val'], p[:, 1]) for p in mdl.staged_predict_proba(Xv)]
            it = 10 * (int(np.argmax(vs[9::10])) + 1)   # best of 10, 20, ..., 300 trees
            out[arm] = dict(test=hgb(it, seed).fit(Xa, c['tr_all'].Label.values).predict_proba(Xe)[:, 1], cfg=dict(trees=it), val=max(vs[9::10]))
    return out


# ---------------------------------------------------------------- W12 statistical network models
def fam_stat(c, a):
    models = [('dcsbm', 'sbm', (5, 10, 20), (1, 3, 10, 30, 100), range(50, 651, 50)), ('hpf', 'hpf', (4, 8, 16), (0.03, 0.1, 0.3, 1), range(50, 1001, 50)),
              ('lsm', 'lsm', (2, 4, 8), (1, 3, 10, 30, 100), range(50, 651, 50)), ('maineff', 'sbm', (1,), (1, 3, 10, 30, 100), range(50, 651, 50))]
    out = {}
    for name, kind, ks, l2s, steps in models:
        best = None
        for k in ks:
            for l2 in l2s:
                for st, g in W.fit_torch(kind, c['val'], dict(k=k, l2=l2, ra=None), a.seed, list(steps)).items():
                    v = vscore(c['val'], c['val'].score(g))
                    if best is None or v > best[0]: best = (v, k, l2, st)
        v, k, l2, st = best
        g = W.fit_torch(kind, c['full'], dict(k=k, l2=l2, ra=None), a.seed, [st])[st]
        out[name] = dict(test=c['full'].score(g), cfg=dict(k=k, l2=l2, steps=st), val=v)
    return out


# ---------------------------------------------------------------- EASE
def ease(Y, lam, mode):
    X = Y.astype(np.float64)
    Xi = X if mode == 'gene' else X.T          # items are the columns of Xi
    P = np.linalg.inv(Xi.T @ Xi + lam * np.eye(Xi.shape[1]))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0)
    return X @ B if mode == 'gene' else B.T @ X


def fam_ease(c, a):
    out = {}
    for mode in ('gene', 'tf'):
        best = max(((vscore(c['val'], c['val'].score(ease(c['val'].Y, lam, mode))), lam) for lam in (1, 10, 100, 1e3, 1e4)), key=lambda z: z[0])
        out[f'ease_{mode}'] = dict(test=c['full'].score(ease(c['full'].Y, best[1], mode)), cfg=dict(lam=best[1]), val=best[0])
    return out


# ---------------------------------------------------------------- expression embeddings + MLP head
def embed(x, kind, d, seed):
    n, C = x.shape
    if kind == 'pca': Z = PCA(d, random_state=seed).fit_transform(x)
    elif kind == 'rand': Z = np.random.RandomState(seed).randn(n, d)
    else:
        torch.manual_seed(seed)
        X = torch.tensor(x, dtype=torch.float32)
        enc = nn.Sequential(nn.Linear(C, 256), nn.ReLU(), nn.Linear(256, d * (2 if kind == 'vae' else 1)))
        dec = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, C))
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3, weight_decay=1e-5)
        for _ in range(300):
            opt.zero_grad()
            h = enc(X)
            if kind == 'vae':
                mu, lv = h[:, :d], h[:, d:]
                z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
                kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
                loss = ((dec(z) - X) ** 2).sum(1).mean() + kl
            else:
                loss = ((dec(h) - X) ** 2).sum(1).mean()
            loss.backward(); opt.step()
        with torch.no_grad():
            h = enc(X)
            Z = (h[:, :d] if kind == 'vae' else h).numpy()
    return StandardScaler().fit_transform(Z).astype(np.float32)


def head_x(Xl, Z, rows):
    if Z is None: return Xl
    zt, zg = Z[rows.TF.values], Z[rows.Target.values]
    return np.c_[Xl, zt * zg, np.abs(zt - zg), zg, zt]


def train_head(Xtr, ytr, Xev, seed, epochs, ev_fn=None):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, yt, Xe = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32), torch.tensor(Xev, dtype=torch.float32)
    hist = []
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(1), yt[b]).backward()
            opt.step()
        if ev_fn is not None:
            net.eval()
            with torch.no_grad(): hist.append(ev_fn(net(Xe).squeeze(1).numpy()))
    net.eval()
    with torch.no_grad(): return net(Xe).squeeze(1).numpy(), hist


def fam_ae(c, a):
    x, n, d = c['D']['x0'], c['n'], 16
    pairs = Pairs(c['D'], gf=False)
    Xt, Xv = design(pairs, c['tr_in'], c['tr_val'], [], a.seed, n)
    Xa, Xe = design(pairs, c['tr_all'], c['te'], [], a.seed, n)
    sc_in, sc_all = StandardScaler().fit(Xt), StandardScaler().fit(Xa)
    out = {}
    for arm, kind in (('aehead', 'ae'), ('vaehead', 'vae'), ('pcahead', 'pca'), ('randhead', 'rand'), ('basehead', None)):
        Z = embed(x, kind, d, a.seed) if kind else None
        _, hist = train_head(head_x(sc_in.transform(Xt), Z, c['tr_in']), c['tr_in'].Label.values, head_x(sc_in.transform(Xv), Z, c['tr_val']), a.seed, 60,
                             lambda s: vscore(c['val'], s))
        ep = int(np.argmax(hist)) + 1
        s, _ = train_head(head_x(sc_all.transform(Xa), Z, c['tr_all']), c['tr_all'].Label.values, head_x(sc_all.transform(Xe), Z, c['te']), a.seed, ep)
        out[arm] = dict(test=s, cfg=dict(epochs=ep, d=d), val=float(max(hist)))
    return out


# ---------------------------------------------------------------- driver
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--cell_type', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split_seed', type=int, default=0)
    p.add_argument('--label_frac', type=float, default=0.0)
    p.add_argument('--frac_seed', type=int, default=0)
    p.add_argument('--family', required=True, choices=list(FAMILIES))
    p.add_argument('--out', default='analysis/out/pair')
    p.add_argument('--save_pred', type=int, default=0, help='W26: 1 = also score the swap test per arm and save test scores to <out>/<name>.npz')
    a = p.parse_args()
    t0 = time.time()
    c = context(a, need_gf=a.family == 'feat')
    res = dict(name=a.name, args=vars(a), arms={})
    y, tf = c['te'].Label.values, c['te'].TF.values
    preds = {}
    for arm, r in {'stat': fam_stat, 'feat': fam_feat, 'ease': fam_ease, 'ae': fam_ae}[a.family](c, a).items():
        s = np.asarray(r['test'], dtype=np.float64)
        pt = {int(t): float(roc_auc_score(y[tf == t], s[tf == t])) for t in np.unique(tf) if 0 < y[tf == t].sum() < (tf == t).sum()}
        res['arms'][arm] = dict(test=metrics(y, s, tf), pertf=pt, cfg=r['cfg'], val=float(r['val']), n_train=len(c['tr_all']))
        if a.save_pred:
            res['arms'][arm]['swap'] = swap(c['te'][['TF', 'Target', 'Label']].reset_index(drop=True), s)
            preds[arm] = s.astype(np.float32)
    res['minutes'] = (time.time() - t0) / 60
    os.makedirs(a.out, exist_ok=True)
    if a.save_pred:
        np.savez_compressed(f'{a.out}/{a.name}.npz', tf=tf, tgt=c['te'].Target.values, y=y, **preds)
    json.dump(res, open(f'{a.out}/{a.name}.json', 'w'))
    print(a.name, ' '.join(f"{k}={v['test']['within']:.3f}" for k, v in res['arms'].items()), f"{res['minutes']:.1f}min")


if __name__ == '__main__':
    main()
