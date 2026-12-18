"""W25 job files for src.w25_models: 4 families x 4 cells x 5 label fractions x 3 seeds = 240 jobs.
Seeds s = 0, 1, 2: model seed 42+s, subsample seed s, validation split seed s (as W24). Fractions as W24 (0 = scRegNet's full Train_set, ~0.743).
Writes analysis/jobs/w25_ada1.txt (mESC), w25_ada2.txt (mHSC-E) for ada and w25_lap.txt (hESC, hHEP) for the laptop."""
FAMS = ['stat', 'feat', 'ease', 'ae']
FRACS = [0, 0.6, 0.4, 0.2, 0.1]


def lines(cell):
    out = []
    for f in FRACS:
        tag = f'f{int(f * 100):02d}' if f else 'full'
        for fam in FAMS:
            for s in range(3):
                out.append(f'w25_{cell}_{tag}_{fam}_s{s} --cell_type {cell} --seed {42 + s} --split_seed {s} --label_frac {f} --frac_seed {s} --family {fam}')
    return out


for nm, cells in (('w25_ada1', ['mESC']), ('w25_ada2', ['mHSC-E']), ('w25_lap', ['hHEP', 'hESC'])):
    ls = [l for c in cells for l in lines(c)]
    open(f'analysis/jobs/{nm}.txt', 'w').write('\n'.join(ls) + '\n')
    print(nm, len(ls), 'jobs')
