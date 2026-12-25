"""W26 swap test: paired TF-gene assignment accuracy on the fixed Test_set.
For TFs i, j and target genes x, y with test labels i->x = 1, j->x = 0, i->y = 0, j->y = 1, the model is right when
s(i,x) + s(j,y) > s(i,y) + s(j,x) (ties, |margin| <= 1e-6 x max |score|, count half). Any score a(TF) + b(gene) gives exactly 0.5, so gene popularity and
TF activity cannot solve it; it measures TF x gene interaction.
  accuracy = mean over TF pairs (macro), micro = weighted by number of swaps, rank_acc = same on per-TF percentile ranks.
CLI: python3.12 analysis/w26_swap.py OUT.csv [GLOB ...]   (default glob: analysis/out/pair/w24_*_s[0-9].npz)"""
import glob, sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

_PAIRS = {}


def tf_pairs(test):
    """(TF index i, j, genes x, genes y) for every TF pair with at least one swap; test = Test_set rows (TF, Target, Label)"""
    key = (len(test), int(test.TF.sum()), int(test.Target.sum()), int(test.Label.sum()))
    if key not in _PAIRS:
        labels = test.pivot(index='TF', columns='Target', values='Label').to_numpy()
        out = []
        for i, j in combinations(range(len(labels)), 2):
            x = np.flatnonzero((labels[i] == 1) & (labels[j] == 0))
            y = np.flatnonzero((labels[i] == 0) & (labels[j] == 1))
            if len(x) * len(y):
                out.append((i, j, x, y))
        _PAIRS[key] = out
    return _PAIRS[key]


def swap(test, score):
    """test: DataFrame with TF, Target, Label (no duplicate pairs); score: array aligned with its rows -> dict(accuracy, micro, rank_acc)"""
    assert not test.duplicated(['TF', 'Target']).any()
    S = test.assign(score=np.asarray(score, dtype=float)).pivot(index='TF', columns='Target', values='score').to_numpy()
    R = pd.DataFrame(S).rank(axis=1, pct=True).to_numpy()
    tol = 1e-6 * np.nanmax(np.abs(S))   # float32 rounding of an additive score is not a real preference: count it as a tie
    acc, rank_acc, w = [], [], []
    for i, j, x, y in tf_pairs(test):
        d = S[i] - S[j]
        m = d[x, None] - d[y]
        assert np.isfinite(m).all()
        rd = R[i] - R[j]
        g = rd[x, None] - rd[y]
        acc.append(((m > tol).mean() + (m >= -tol).mean()) / 2)
        rank_acc.append(((g > 1e-12).mean() + (g >= -1e-12).mean()) / 2)
        w.append(m.size)
    return dict(accuracy=float(np.mean(acc)), micro=float(np.average(acc, weights=w)), rank_acc=float(np.mean(rank_acc)))


def evaluate(paths):
    tests = {}
    for path in sorted(paths):
        stem = Path(path).stem
        if stem.endswith('_sel'):
            continue
        p = stem.split('_')
        exp, cell, frac, arm, seed = p[0], p[1], p[2], '_'.join(p[3:-1]), p[-1]
        if cell not in tests:
            tests[cell] = pd.read_csv(f'data/{cell}/TFs+500/Test_set.csv')
        test = tests[cell]
        with np.load(path) as z:
            for key, col in zip(['tf', 'tgt', 'y'], ['TF', 'Target', 'Label']):
                assert np.array_equal(z[key], test[col]), (path, key)
            r = swap(test, z['logit'])
        yield dict(exp=exp, cell=cell, frac=frac, arm=arm, seed=seed, **r)


def _selfcheck():
    """an additive score gives exactly 0.5; the true labels give 1.0"""
    t = pd.DataFrame([(a, b, int((a + b) % 2 == 0)) for a in range(4) for b in range(10, 16)], columns=['TF', 'Target', 'Label'])
    rng = np.random.RandomState(0)
    add = rng.randn(4)[t.TF.values] + rng.randn(16)[t.Target.values]
    assert abs(swap(t, add)['accuracy'] - 0.5) < 1e-12
    assert swap(t, t.Label.values)['accuracy'] == 1.0


if __name__ == '__main__':
    _selfcheck()
    out = sys.argv[1] if len(sys.argv) > 1 else 'analysis/out/w26_swap.csv'
    pats = sys.argv[2:] or ['analysis/out/pair/w24_*_s[0-9].npz']
    df = pd.DataFrame(list(evaluate([f for p in pats for f in glob.glob(p)])))
    df.to_csv(out, index=False)
    print(len(df), 'runs ->', out)
    print(df.pivot_table(index=['cell', 'arm'], columns='frac', values='accuracy').round(3).to_string())
