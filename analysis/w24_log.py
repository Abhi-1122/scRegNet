"""W24: append one line per finished w24 run to results.txt (only runs not logged yet). Fields: name, refit test
AUROC / AUPRC / within-TF AUROC, best validation epoch, minutes."""
import glob, json, re
seen = set(re.findall(r'^ (w24_\S+_s\d) ', open('results.txt').read(), re.M))
new = []
for f in sorted(glob.glob('analysis/out/pair/w24_*_s[0-9].json')):
    nm = f.split('/')[-1][:-5]
    if nm in seen: continue
    d = json.load(open(f)); r = d['refit']
    new.append(f" {nm} {r['auc']:.4f} {r['aupr']:.4f} {r['within']:.4f} ep{d['best_val_epoch']} {d['minutes']:.1f}min")
if new:
    txt = open('results.txt').read()
    hdr = '2026-12-10 W24 per-run results (refit on the subset, fixed Test_set): name AUROC AUPRC within-TF best-val-epoch minutes'
    with open('results.txt', 'a') as fh:
        if hdr not in txt: fh.write('\n' + hdr + '\n')
        fh.write('\n'.join(new) + '\n')
print(len(new), 'new runs logged')
