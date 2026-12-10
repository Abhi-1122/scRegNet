# Winter work

Branch: `winter-work` (cut from `complete-grn-inference`). The earlier log is in
`PROGRESS-M26.md`.

New sections go at the bottom.

**Status (live):** 2026-12-11 01:00: steps 0-3 done, all 660 runs finished (no crashes). Waiting for the user's review before candidate 4 or a second round.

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
- 2026-12-11 00:50: **Steps 2-3 done.** 660 runs (11 arms x 4 cells x 5 fractions x 3 seeds;
  ada 225, laptop 435), with no crashes. Full tables: `analysis/out/w24_report.txt`, plus the
  summary in `results.txt`. Within-TF AUROC, mean of 3 seeds:

  | Model | frac | hESC | hHEP | mESC | mHSC-E |
  |---|---|---|---|---|---|
  | gene popularity (step 0) | 0.743 | 0.707 | 0.784 | 0.761 | 0.713 |
  | scRegNet (`sc`) | 0.743 | 0.684 | 0.787 | 0.766 | 0.721 |
  | SAGE + Geneformer + pair inputs (`herogfpf`) | 0.743 | **0.760** | 0.782 | **0.832** | **0.783** |
  | pair MLP, no graph (`mlppf`) | 0.743 | 0.738 | 0.783 | 0.814 | 0.748 |
  | scRegNet | 0.4 | 0.638 | 0.771 | 0.756 | 0.698 |
  | `herogfpf` | 0.4 | **0.722** | 0.762 | **0.800** | **0.734** |
  | `mlppf` | 0.4 | 0.713 | 0.761 | 0.798 | 0.725 |
  | gene popularity | 0.2 | 0.648 | 0.713 | 0.723 | 0.648 |
  | scRegNet | 0.2 | 0.621 | 0.717 | 0.739 | 0.640 |
  | `herogfpf` | 0.2 | 0.669 | **0.734** | **0.773** | **0.706** |
  | `mlppf` | 0.2 | **0.673** | 0.733 | 0.771 | 0.693 |
  | scRegNet | 0.1 | 0.583 | 0.654 | 0.700 | 0.634 |
  | `mlppf` | 0.1 | **0.628** | **0.711** | **0.741** | **0.689** |

  Findings:
  1. **scRegNet does no better than gene popularity at any fraction.** Its within-TF AUROC stays
     within 0.03 of the popularity baseline in every cell, from 0.743 down to 0.1 (e.g. at 0.2:
     0.621/0.717/0.739/0.640 vs 0.648/0.713/0.723/0.648). Its AUROC tracks logistic regression on
     TF rate + popularity (0.877/0.902/0.925/0.919 vs 0.872/0.897/0.922/0.915 at 0.743).
  2. **scRegNet puts almost no weight on expression.** Shuffling expression across cells
     (`scperm`) or replacing it with random features (`scrand`) changes within-TF AUROC by at most
     0.026 at every fraction and often raises it (hESC 0.743: 0.709/0.708 vs 0.684). Dropping the
     graph and expression entirely (`scgfonly`, Geneformer embedding only) matches `sc` (within
     0.04 at every point; better at 0.1 on hHEP and mHSC-E). Removing Geneformer (`scnogf`) costs
     0.01-0.03 on hHEP and mESC. On mHSC-E it fails to train (best validation epoch 5-75 in 11 of
     15 runs, within-TF 0.39-0.61), so the mHSC-E `sc - scnogf` gap measures a failure to train, not
     Geneformer's contribution.
  3. **Our models beat scRegNet at every fraction on hESC, mESC and mHSC-E.** `herogfpf` vs `sc`,
     paired Wilcoxon over TFs: +0.04 to +0.08 on hESC (p <= 0.016), +0.034 to +0.066 on mESC
     (p <= 4e-4) and +0.036 to +0.067 on mHSC-E (p <= 1.1e-4). On hHEP they tie from 0.743 to 0.4
     (-0.005 to -0.009, p >= 0.096) and win at 0.2 (+0.017, p = 0.011) and 0.1 (+0.050, p = 1.4e-4).
     The no-graph `mlppf` is within 0.035 of `herogfpf` and at 0.1 is best or within 0.001 of best
     in every cell.
  4. **Label efficiency.** With 40% of the labels, `herogfpf` beats scRegNet trained on the full
     74% on hESC (0.722 vs 0.684), mESC (0.800 vs 0.766) and mHSC-E (0.734 vs 0.721), but not on
     hHEP (0.762 vs 0.787). With 20% it does so only on mESC (0.773 vs 0.766). Our models also stay
     above popularity at 0.2 by +0.02 to +0.06 and at 0.1 by +0.02 to +0.08; scRegNet stays within 0.03 of it.
  5. **Expression helps our models mainly when labels are scarce.** `mlppf - mlpnox` (expression
     nodes + Pearson/Spearman inputs vs motif + Geneformer + degree only): mESC +0.020 to +0.032 at
     every fraction; hESC +0.001 down to 0.4, +0.011 at 0.2, +0.048 at 0.1; hHEP and mHSC-E -0.012
     to -0.003 down to 0.2, +0.006 and +0.017 at 0.1. Much of our models' lead over popularity at
     high fractions is therefore not expression (`mlpnox` at 0.743 on hESC is 0.738 vs popularity
     0.707). The graph models' own reliance on expression was not measured (no shuffled-expression
     arm for `hero*`).
  6. Seed variance of scRegNet is large on hESC (full: within-TF 0.627-0.725 across seeds, best
     epoch 100-535), which is why `sc` is higher at 0.6 than at 0.743 there.
