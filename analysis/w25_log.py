"""W25: append one line per finished (job, arm) to results.txt (only those not logged yet): name, refit test AUROC / AUPRC / within-TF AUROC."""
import glob, json, re
txt = open('results.txt').read()
seen = set(re.findall(r'^ (w25_\S+_s\d) ', txt, re.M))
new = []
for f in sorted(glob.glob('analysis/out/pair/w25_*_s[0-9].json')):
    d = json.load(open(f)); stem = f.split('/')[-1][:-5]
    for arm, r in d['arms'].items():
        nm = re.sub(r'_(stat|feat|ease|ae)_s(\d)$', rf'_{arm}_s\2', stem)
        if nm not in seen:
            t = r['test']; new.append(f" {nm} {t['auc']:.4f} {t['aupr']:.4f} {t['within']:.4f}")
if new:
    hdr = '2026-12-18 W25 per-run results (simple models, fit on the subset, fixed Test_set): name AUROC AUPRC within-TF'
    with open('results.txt', 'a') as fh:
        if hdr not in txt: fh.write('\n' + hdr + '\n')
        fh.write('\n'.join(new) + '\n')
print(len(new), 'new arm results logged')
