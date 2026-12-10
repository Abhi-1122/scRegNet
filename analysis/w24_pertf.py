"""W24: per-TF test AUROC of every finished w24 run (from its npz) -> analysis/out/w24_pertf_<host>.csv (name, tf, auc).
Run on ada as well, so only this small file crosses the VPN instead of the npz grids."""
import glob, socket
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
rows = []
for f in sorted(glob.glob('analysis/out/pair/w24_*_s[0-9].npz')):
    z = np.load(f); y, l, t = z['y'], z['logit'], z['tf']; nm = f.split('/')[-1][:-4]
    rows += [(nm, int(u), roc_auc_score(y[t == u], l[t == u])) for u in np.unique(t) if 0 < y[t == u].sum() < (t == u).sum()]
host = 'ada' if 'gnode' in socket.gethostname() or 'ada' in socket.gethostname() else 'lap'
pd.DataFrame(rows, columns=['name', 'tf', 'auc']).to_csv(f'analysis/out/w24_pertf_{host}.csv', index=False)
print(host, len(rows), 'rows')
