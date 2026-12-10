# Winter work

Branch: `winter-work` (cut from `complete-grn-inference`). The earlier log is in
`PROGRESS-M26.md`.

New sections go at the bottom.

**Status (live):** 2026-12-10 21:25: steps 0-1 done; step 2 + 3 runs going (ada 4 GPUs: 225 scRegNet runs; laptop: 360 runs of our models, then 75 scRegNet hESC runs).

---

## 1. GRN inference from fewer ground-truth edges (started 2026-12-10)

**Goal.** Train on a smaller share of the cell's ChIP-seq edges (scRegNet's own split keeps
~74% of the labelled pairs for training; then 60%, 40%, 20%) and see how scRegNet holds up
and how much it relies on expression. Then build a simpler model that leans on expression and
beats scRegNet at 20-40%.

**Protocol (fixed for every model).**
- Test set: scRegNet's `Test_set.csv`, unchanged at every fraction.
- Training subsets: random edges per TF, drawn from `Train_set.csv`; positives and negatives
  kept in the same proportion; smaller subsets nested inside larger ones; every TF keeps at
  least one positive. Whole TFs are never dropped.
- Validation: 10% of each subset; epoch chosen on validation, then refit on the subset; the
  test set is scored once.
- Metrics: AUROC, AUPRC, within-TF AUROC.

**Plan.**
- Step 0: popularity and TF-gene correlation baselines at each fraction (CPU).
- Step 1: `--label_frac` in `src/pair_gnn.py`.
- Step 2: scRegNet at each fraction, plus ablations (no Geneformer, Geneformer only,
  expression shuffled across cells, random features) and GENIE3/correlation.
- Step 3: simpler models (pair MLP with correlation/MI/motif inputs; 1-layer SAGE with an
  interacting decoder; co-expression graph).

### Log
- 2026-12-10: section started.
- 2026-12-10 ~21:10: **Step 1 done.** `src/pair_gnn.py` gained `--label_frac F --frac_seed S`
  (training = F of all labelled pairs; random rows per (TF, label) stratum; nested across F for
  one S; every TF keeps a positive), `--pair_feat pearson,spearman,motif` (label-free pair inputs
  to the decoder), `--encoder none` and `--use_x 0` (no graph; Geneformer-only nodes), and
  `--mp_graph coexp|grn_coexp` (label-free co-expression kNN graph). Checks: defaults reproduce the
  hero (within-TF 0.7499 vs 0.7505, GPU noise); subsets nested, positive rate kept, min one positive
  per TF at 10%. Mutual information was left out (Spearman covers monotone non-linear links).
- 2026-12-10 21:20: **Runs launched** (`analysis/w24_jobs.py`). Fractions 0.743 (full), 0.6, 0.4,
  0.2, 0.1; seeds 0-2 (model seed 42+s, subsample s, validation split s).
  - scRegNet arms (published recipe, epoch on validation, refit): `sc` full, `scnogf` no
    Geneformer, `scperm` expression shuffled across cells, `scrand` random node features,
    `scgfonly` no graph and no expression (Geneformer only).
  - Our arms (Adam 1e-4, wd 1e-3, Hadamard decoder, refit): `hero` 1-layer SAGE + edge removal,
    `herogf` + Geneformer, `herogfpf` + pair inputs (Pearson, Spearman, motif), `herogfpfcx` +
    co-expression edges in the graph, `mlppf` no graph (expression + Geneformer nodes, pair inputs,
    log-degree popularity input), `mlpnox` same without any expression (motif + Geneformer + degree).
  - ada: `w24_ada1-4.txt` (scRegNet arms, mESC/hHEP/mHSC-E), one 2080 Ti each, 6 runs at once.
    Laptop: `w24_lap.txt` (our arms all cells, then scRegNet hESC), `analysis/queue.sh`, 4 at once.
- 2026-12-10 21:25: **Step 0 done** (`analysis/w24_step0.py` -> `analysis/out/w24_step0.txt`).
  Within-TF AUROC on the fixed test set, mean of 3 subsamples:

  | Method | frac | hESC | hHEP | mESC | mHSC-E |
  |---|---|---|---|---|---|
  | gene popularity | 0.743 | 0.707 | 0.784 | 0.761 | 0.713 |
  | | 0.4 | 0.685 | 0.754 | 0.745 | 0.685 |
  | | 0.2 | 0.648 | 0.713 | 0.723 | 0.648 |
  | | 0.1 | 0.597 | 0.650 | 0.696 | 0.615 |
  | Pearson (label-free) | any | 0.491 | 0.548 | 0.507 | 0.480 |
  | GENIE3 (label-free) | any | 0.469 | 0.545 | 0.501 | 0.499 |
  | motif_max (label-free) | any | 0.620 | 0.550 | 0.539 | 0.575 |

  Popularity loses 0.04-0.07 within-TF from 74% to 20% of labels and 0.07-0.13 at 10%, so
  "same score at 20%" is not trivial. Expression alone ranks targets at chance. Logistic
  regression on TF rate + popularity reproduces 0.872 AUROC on hESC at 0.743 (as in M26).
