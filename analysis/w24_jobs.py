"""W24 job files: scRegNet and simpler models at reduced label fractions (src.pair_gnn --label_frac).
Fractions are of all labelled pairs (0 = scRegNet's full Train_set, ~0.743). Seeds s = 0, 1, 2: model seed 42+s,
subsample seed s, validation split seed s. Writes analysis/jobs/w24_ada{1..4}.txt (scRegNet arms, mESC/hHEP/mHSC-E),
w24_lap_ours.txt (our arms, all cells) and w24_lap_sc.txt (scRegNet arms, hESC)."""
CELLS = ['mESC', 'hHEP', 'mHSC-E', 'hESC']
FRACS = [0, 0.6, 0.4, 0.2, 0.1]
SC = '--epochs 600 --eval_interval 5 --refit 1'  # published scRegNet recipe = the src.pair_gnn defaults
SC_ARMS = {k: f'{SC} {v}'.strip() for k, v in {'sc': '', 'scnogf': '--scfm 0', 'scperm': '--feat cellperm', 'scrand': '--feat rand', 'scgfonly': '--encoder none --use_x 0'}.items()}
O = '--optimizer Adam --lr 0.0001 --wd 0.001 --epochs 300 --eval_interval 1 --refit 1 --decoder had'
H = O + ' --encoder sage --gnn_dims 256 --split batch'
PF = '--pair_feat pearson,spearman,motif'
OUR_ARMS = {'hero': H + ' --scfm 0', 'herogf': H + ' --scfm 1', 'herogfpf': f'{H} --scfm 1 {PF}',
            'herogfpfcx': f'{H} --scfm 1 {PF} --mp_graph grn_coexp',
            'mlppf': f'{O} --encoder none --split batch --scfm 1 {PF} --deg_feat 1',
            'mlpnox': f'{O} --encoder none --split batch --scfm 1 --use_x 0 --pair_feat motif --deg_feat 1'}
MIN = {'mESC': 70, 'hHEP': 16, 'mHSC-E': 15, 'hESC': 15}  # minutes of one full-data scRegNet run (W2/W4)


def lines(arms, cells):
    out = []
    for c in cells:
        for f in FRACS:
            for arm, args in arms.items():
                for s in range(3):
                    fr = f'--label_frac {f} --frac_seed {s}' if f else ''
                    tag = f'f{int(f * 100):02d}' if f else 'full'
                    cost = MIN[c] * (f / 0.743 if f else 1) * (0.3 if arm == 'scgfonly' else 1)
                    out.append((cost, f'w24_{c}_{tag}_{arm}_s{s} --cell_type {c} --seed {42 + s} --split_seed {s} {fr} {args}'.replace('  ', ' ')))
    return out


ada = sorted(lines(SC_ARMS, ['mESC', 'hHEP', 'mHSC-E']), key=lambda z: -z[0])
bins = [[0, []] for _ in range(4)]
for cost, ln in ada:  # greedy balance, heaviest first
    b = min(bins, key=lambda z: z[0]); b[0] += cost; b[1].append(ln)
for i, (cost, ls) in enumerate(bins, 1):
    open(f'analysis/jobs/w24_ada{i}.txt', 'w').write('\n'.join(ls) + '\n')
    print(f'w24_ada{i}.txt {len(ls)} runs, ~{cost / 60:.1f} process-hours')
for nm, arms, cells in (('w24_lap_ours', OUR_ARMS, CELLS), ('w24_lap_sc', SC_ARMS, ['hESC'])):
    ls = [z[1] for z in sorted(lines(arms, cells), key=lambda z: -z[0])]
    open(f'analysis/jobs/{nm}.txt', 'w').write('\n'.join(ls) + '\n')
    print(f'{nm}.txt {len(ls)} runs')
