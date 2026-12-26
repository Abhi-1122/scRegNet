# Winter work

Branch: `winter-work` (cut from `complete-grn-inference`). The earlier log is in
`PROGRESS-M26.md`.

New sections go at the bottom.

**Status (live):** W29 step 3 complete. Target and mixture experiments logged (720 scores). Sampling and supervision checks remain paused.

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
    log-degree popularity input), `mlpnox` same without any expression (motif + Geneformer only; `--use_x 0` also drops the degree column).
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
  1. **scRegNet is indistinguishable from gene popularity.** It is above popularity at 14 of 20 points (by at most +0.019); no per-TF test was run. Its within-TF AUROC is
     within 0.03 of the popularity baseline at 19 of 20 cell/fraction points, from 0.743 down to 0.1; the
     exception is hESC at 0.4 (0.638 vs 0.685, 0.047 below popularity) (e.g. at 0.2:
     0.621/0.717/0.739/0.640 vs 0.648/0.713/0.723/0.648). Its AUROC tracks logistic regression on
     TF rate + popularity (0.877/0.902/0.925/0.919 vs 0.872/0.897/0.922/0.915 at 0.743). This is partly structural: `sc` uses the additive decoder (a TF term plus a gene term), so within one TF its ranking is a TF-independent gene score.
  2. **scRegNet puts almost no weight on expression.** Shuffling expression across cells
     (`scperm`) or replacing it with random features (`scrand`) changes within-TF AUROC by at most
     0.026 at every fraction and often raises it (hESC 0.743: 0.709/0.708 vs 0.684). Dropping the
     graph and expression entirely (`scgfonly`, Geneformer embedding only) matches `sc` (within
     0.04 at every point; better at 0.1 on hHEP and mHSC-E). Removing Geneformer (`scnogf`) costs
     0.007-0.032 on hHEP and mESC. On mHSC-E early stopping (pooled validation AUROC, patience 50 epochs) ends 11 of 15 runs at epochs 5-75
     during the initial plateau (pooled validation AUROC 0.85-0.88, within-TF 0.39-0.61); the 4 runs that kept training reached 0.70-0.72 at epochs 580-600.
     The mHSC-E `sc - scnogf` gap therefore reflects the stopping rule, not Geneformer's contribution. Since `scperm` and `scrand` give random-ID-like node
     features, "no weight on expression" here means that real expression is no better than random IDs.
  3. **Our models beat scRegNet at every fraction on hESC, mESC and mHSC-E.** `herogfpf` vs `sc`,
     paired Wilcoxon over TFs: +0.04 to +0.08 on hESC (p <= 0.016), +0.034 to +0.066 on mESC
     (p <= 4e-4) and +0.036 to +0.067 on mHSC-E (p <= 1.1e-4). On hHEP they tie from 0.743 to 0.4
     (-0.005 to -0.009, p >= 0.096) and win at 0.2 (+0.017, p = 0.011) and 0.1 (+0.050, p = 1.4e-4).
     The no-graph `mlppf` is within 0.036 of `herogfpf` and at 0.1 is best or within 0.0015 of best
     in every cell.
  4. **Label efficiency.** With 40% of the labels, `herogfpf` beats scRegNet trained on the full
     74% on hESC (0.722 vs 0.684), mESC (0.800 vs 0.766) and mHSC-E (0.734 vs 0.721), but not on
     hHEP (0.762 vs 0.787). Paired over TFs, `herogfpf` at 0.4 vs `sc` at full: hESC +0.038 (p = 0.015), mESC +0.034 (p = 0.020), mHSC-E +0.014 (p = 0.92, a tie), hHEP -0.025 (p = 0.013). With 20% it is higher only on mESC (0.773 vs 0.766, +0.007, p = 0.20, a tie). Our models also stay
     above popularity at 0.2 by +0.02 to +0.06 and at 0.1 by +0.02 to +0.08; scRegNet stays within 0.03 of it.
  5. **Expression helps our models mainly when labels are scarce.** `mlppf - mlpnox` (expression
     nodes + Pearson/Spearman inputs vs motif + Geneformer only, no degree input): mESC +0.020 to +0.032 at
     every fraction; hESC +0.001 down to 0.4, +0.011 at 0.2, +0.048 at 0.1; hHEP and mHSC-E -0.012
     to -0.003 down to 0.2, +0.006 and +0.017 at 0.1. Much of our models' lead over popularity at
     high fractions is therefore not expression (`mlpnox` at 0.743 on hESC is 0.738 vs popularity
     0.707). An audit re-ran `mlpnox` with the degree input restored (3 seeds for hESC, hHEP, mHSC-E at every fraction: -0.009 to +0.008; mESC only at full (3 seeds) and 0.6 (1 seed): +0.008 to +0.010; the re-run outputs are in a scratch directory, not in the repo), so the `mlppf - mlpnox` gap is not caused by the missing degree input. The mechanism differs from section 2 finding 4: here the expression enters as node profiles, there as pair correlations. The graph models' own reliance on expression was not measured (no shuffled-expression
     arm for `hero*`).
  6. Seed variance of scRegNet is large on hESC (full: within-TF 0.627-0.725 across seeds, best
     epoch 100-535), a likely reason (not tested) why `sc` is higher at 0.6 than at 0.743 there.

****** 13th dec ******

## 2. Simpler models at reduced label fractions (W25, started 2026-12-18)

**Goal.** Check how much of the W24 lead over scRegNet needs a neural network, and try new model types
(autoencoder/VAE embeddings of expression). Same protocol as section 1: fixed Test_set, random
edges per TF, fractions full (0.743), 0.6, 0.4, 0.2, 0.1, seeds 0-2, 4 cells; hyperparameters chosen on the
10% validation slice by within-TF AUROC, then refit on the subset.

**Models (`src/w25_models.py`, one job per cell/fraction/seed/family).**
- `stat` (W12 models): `dcsbm` learned gene blocks, `hpf` Poisson factorisation, `lsm` latent space, `maineff` TF + gene terms only.
- `feat`: `lr_base` logistic regression on TF rate + gene popularity/rate (control); `lr_pf` adds Pearson, Spearman, motif;
  `gbt_nox` gradient-boosted trees on base + motif (no expression); `gbt_pf` base + Pearson, Spearman, motif; `gbt_pfgf` adds Geneformer cosine + gene PCA-8.
- `ease`: closed-form linear autoencoder on the TF x gene positive matrix, gene-based (`ease_gene`) and TF-based (`ease_tf`).
- `ae`: gene embedding (16-d) from expression with an autoencoder (`aehead`), a VAE (`vaehead`), PCA (`pcahead`) or random vectors
  (`randhead`), plus a 64-unit MLP head on [base label features, z_t*z_g, |z_t-z_g|, z_g, z_t]; `basehead` = same head without embedding.

### Log
- 2026-12-18 ~22:00: **Runs launched** (`analysis/w25_jobs.py`): laptop `w25_lap.txt` (hHEP, hESC; 120 jobs), ada
  `w25_ada1.txt` (mESC) and `w25_ada2.txt` (mHSC-E), 60 jobs each. Smoke test on hESC at 0.2, seed 0 (within-TF): lr_base 0.681,
  lr_pf 0.708, gbt_pfgf 0.702, hpf 0.698, basehead 0.685, aehead 0.659, ease_gene 0.592 (W24 3-seed means at 0.2: sc 0.621, herogfpf 0.669, mlppf 0.673).
  First hHEP full runs match the W12 learned DC-SBM (0.801).
- 2026-12-18 ~23:20: **W25 done** (240 jobs: laptop 120, ada 120, no crashes). Full tables:
  `analysis/out/w25_report.txt`, summary in `results.txt`. Within-TF AUROC, mean of 3 seeds; W24 arms for reference:

  | Model | frac | hESC | hHEP | mESC | mHSC-E |
  |---|---|---|---|---|---|
  | scRegNet (`sc`) | 0.743 | 0.684 | 0.787 | 0.766 | 0.721 |
  | SAGE + Geneformer + pair (`herogfpf`) | 0.743 | 0.760 | 0.782 | 0.832 | 0.783 |
  | logistic regression, base + Pearson/Spearman/motif (`lr_pf`) | 0.743 | 0.730 | 0.794 | 0.767 | 0.727 |
  | learned DC-SBM (`dcsbm`) | 0.743 | 0.729 | 0.801 | 0.833 | 0.746 |
  | GBT with Geneformer (`gbt_pfgf`) | 0.743 | 0.722 | 0.792 | 0.781 | 0.787 |
  | `sc` | 0.2 | 0.621 | 0.717 | 0.739 | 0.640 |
  | `herogfpf` | 0.2 | 0.669 | 0.734 | 0.773 | 0.706 |
  | `lr_pf` | 0.2 | 0.689 | 0.744 | 0.727 | 0.682 |
  | `dcsbm` | 0.2 | 0.672 | 0.735 | 0.758 | 0.671 |
  | `gbt_pfgf` | 0.2 | 0.678 | 0.727 | 0.738 | 0.742 |
  | `sc` | 0.1 | 0.583 | 0.654 | 0.700 | 0.634 |
  | `herogfpf` | 0.1 | 0.621 | 0.704 | 0.735 | 0.690 |
  | `lr_pf` | 0.1 | 0.657 | 0.697 | 0.710 | 0.661 |
  | `maineff` (TF + gene terms only) | 0.1 | 0.625 | 0.698 | 0.719 | 0.659 |
  | `gbt_pfgf` | 0.1 | 0.633 | 0.697 | 0.718 | 0.697 |

  Findings:
  1. **Simple models beat scRegNet at the same fraction.** Paired Wilcoxon over TFs, within-TF difference to `sc`:
     hESC `lr_pf` +0.028 to +0.080 (p < 0.005 at 4 of 5 fractions, p = 0.11 at 0.6); mESC `dcsbm` +0.067 to +0.017 (p <= 1.4e-9 down to
     0.4, p = 0.045 at 0.2 and 0.1); mHSC-E `gbt_pfgf` +0.063 to +0.103 (p < 1e-4 at every fraction); hHEP `lr_pf` ties down to 0.4
     (+0.002 to +0.007, p >= 0.39) and wins at 0.2 (+0.026, p = 0.009) and 0.1 (+0.043, p = 9e-5). No single simple model wins everywhere:
     the block models (`dcsbm`, `lsm`) carry mESC, Geneformer carries mHSC-E, logistic regression carries hESC and hHEP.
  2. **A model with only a TF term and a gene term already beats scRegNet at low labels.** `maineff` (K = 1 block model) vs `sc`: hESC
     +0.035 to +0.063 at 0.743, 0.4, 0.2 and 0.1 (p < 0.005) and +0.015 at 0.6 (p = 0.09), hHEP +0.028 at 0.2 and +0.044 at 0.1, mESC +0.019 at 0.1 (p = 0.002), mHSC-E +0.044 at 0.2 (p < 0.001) and +0.025 at 0.1 (p = 0.16).
  3. **Our SAGE model's lead over simple models is small and cell-dependent.** `lr_pf` minus `herogfpf` (negative = `herogfpf` ahead): hESC -0.030 at
     0.743 (p = 0.009), -0.017 and -0.003 at 0.6 and 0.4 (p = 0.06, 0.75), +0.020 and +0.036 at 0.2 and 0.1 (p = 0.38, 0.16); mESC tied with `dcsbm`/`lsm` down to 0.4
     (|diff| <= 0.009, p >= 0.17) and ahead by 0.015-0.019 at 0.2 and 0.1 (p < 0.01); hHEP tied everywhere (`lr_pf` +0.012 to -0.007, p >= 0.1);
     mHSC-E `gbt_pfgf` minus `herogfpf` +0.004, +0.002, +0.027, +0.036 (p = 0.011), +0.006, so level except at 0.2, where `gbt_pfgf` is ahead.
  4. **In boosted trees, Pearson/Spearman correlations add almost nothing; Geneformer helps.** In logistic regression the pair inputs (correlations and motif
     together, `lr_pf - lr_base`) add +0.015 to +0.041 on hESC (largest at 0.1) and +0.004 to +0.013 elsewhere; no arm separates the correlations from
     the motif there, so the trees result does not show that the correlations carry no signal. `gbt_pf - gbt_nox` is between -0.014 and +0.020 with mixed sign in
     every cell; `gbt_pfgf - gbt_pf` is positive at 17 of 20 points (+0.004 to +0.053, hHEP full -0.009 and 0.6 -0.003, hESC 0.6 -0.001).
  5. **Autoencoder and VAE embeddings of expression help only a little, and PCA does as well.** `aehead - randhead` is +0.015 to +0.029 on mESC and
     +0.015 to +0.039 on mHSC-E at every fraction, but `pcahead - randhead` is +0.015 to +0.032 on mESC and +0.015 to +0.024 on mHSC-E; hESC
     and hHEP gain mainly at 0.1 (+0.034, +0.031). Against the head without an embedding (`basehead`), `aehead` is +0.005 to +0.027 on mESC and mHSC-E,
     -0.030 at 0.4 and -0.031 at 0.2 on hESC, and +0.059 at 0.1 on hESC. In every cell the best embedding model stays below the best simple
     model (`lr_pf`, `dcsbm`, `gbt_pfgf`) at every fraction.
  6. **EASE is competitive only with many labels, and only on mESC.** `ease_gene` on mESC at 0.743 scores 0.805 (+0.039 vs `sc`, p = 0.0007; no other cell is significantly above `sc` at 0.743) and falls below `sc` as labels
     drop (-0.043 at 0.2, -0.071 at 0.1 on mESC; -0.070 at 0.1 on hESC); it is below `herogfpf` in every cell and fraction.
  Caveats (audit, 2026-12-18): the "best simple model" of each cell was picked after seeing the test results of about 16 arms, and the Wilcoxon p-values are uncorrected and exploratory: TFs share genes and there is one train/test split, so they are overconfident (seed SD of `sc` is up to 0.05 within a cell). The SAGE architecture was designed over several weeks on these same test sets (`PROGRESS-M26.md`), so some selection effect is possible. Epoch choice for the scRegNet arms: 22 of 60 `sc` and 46 of 60 `scgfonly` runs trained to the 600-epoch cap (best validation epoch at 600 in 11 and 31 of them; in those 11 `sc` runs test within-TF AUROC rose by a median 0.004, range 0.001-0.007, over the last 100 epochs; the audit's figures of 17 and 37 could not be reproduced); choosing the epoch by within-TF validation AUROC, or the oracle best epoch, moves `sc` by about +0.01 at most and `herogfpf - sc` stays +0.03 to +0.08 on hESC, mESC and mHSC-E. Subsets use `ceil` per stratum, so sizes are 0.101-0.102 of all labelled pairs at 0.1 (hESC: 2811 rows against 2782). 30/57/429/59 test pairs (hESC/hHEP/mESC/mHSC-E) have their reverse pair among the training positives; this affects all graph models alike. At 0.1 the validation slice has about 190-890 rows, so W25 selection is noisy (`maineff` picks the smallest step count in 42 of 60 runs). Further caveats: hyperparameters of the W25 models were chosen on validation within-TF AUROC with small grids, while the W24 scRegNet runs used the
  fixed published recipe and chose the epoch on pooled validation AUROC; three seeds; many arms were compared, so single p-values are not corrected
  for multiple tests; the simple models' label features use gene in-degree and labelled-pair counts from the training subset only
  (out-of-fold for training rows, all training rows for validation and test rows).
- 2026-12-18 ~23:55: **Audit** of W24 and W25 by an independent subagent (read-only, recomputed from the json/csv): protocol, subsampling,
  test-set handling, leakage in the W25 features, arm definitions, run counts and every number above were checked. No critical issue. All
  660 + 240 runs are present, test sets identical to `Test_set.csv`, per-TF means match the json to 3e-16. Corrections made above: the slide claim
  "within 0.03 of popularity at every cell/fraction" is wrong for hESC at 0.4 (19 of 20 points); the direction of the hESC comparison in section 2
  finding 3; `mlpnox` has no degree input; `scnogf` on mHSC-E is an early-stopping effect; significance of the 40%/20% label-efficiency claim
  (mHSC-E at 0.4 and mESC at 0.2 are ties); EASE and caveat wording. The five affected sentences on the "scRegNet ignores expression", "Our model vs scRegNet" and "Expression in our models" slides of the Google deck were corrected the same way.
- 2026-12-19: slides for 12th - 19th December appended to the Research Presentation deck (prefix w1219_, 10 slides: title, this week's work, models, two tables, three result slides, limits, ThankYou).
- 2026-12-19: second check of W25 (code, raw json, slides): no leakage or code errors found. Corrected above: `maineff` hESC range and mHSC-E 0.1,
  Pearson/Spearman claim limited to the boosted trees, `mlpnox` re-run seed counts, epoch-cap counts (22/46, not 17/37). Four bullets on the
  12th - 19th December slides corrected the same way.

****** 19th dec ******

## 3. Do models learn which TF regulates which gene? (W26, started 2026-12-25)

**Goal.** Within-TF AUROC cannot tell a model that learns TF-specific targets from one that ranks genes by popularity.
The swap test can: for TFs i, j and genes x, y with test labels i->x = 1, j->x = 0, i->y = 0, j->y = 1, the model is right when
s(i,x) + s(j,y) > s(i,y) + s(j,x). Any score that is a TF term plus a gene term gets exactly 0.5. Accuracy = mean over TF pairs
(`analysis/w26_swap.py`; margins within 1e-6 x max |score| count as ties, so float rounding of an additive score is not a preference).

**Log.**
- 2026-12-25: all 660 W24 runs scored (laptop 435, ada 225, computed on ada, only the csv pulled): `analysis/out/w26_swap_lap.csv`, `w26_swap_ada.csv`.
- Every scRegNet-family arm (`sc`, `scnogf`, `scperm`, `scrand`, `scgfonly`) scores exactly 0.500 in every cell and fraction. This is structural:
  scRegNet's published decoder (`src/models.py` `decode`, default `--type MLP`) is one linear layer over [TF embedding, target embedding], so its
  logit is a TF term plus a gene term and every TF ranks the genes in the same order. The earlier 0.511 on hESC was float noise.
- Baselines without training (`analysis/w26_base.py` -> `analysis/out/w26_base.csv`), accuracy at full / 0.1:
  degree product (TF positives x gene positives, training subset): hESC 0.492 / 0.489, hHEP 0.591 / 0.547, mESC 0.538 / 0.525, mHSC-E 0.620 / 0.523.
  Label-free pair inputs alone: motif max 0.608 / 0.628 / 0.556 / 0.632 (hESC / hHEP / mESC / mHSC-E); Pearson 0.456 / 0.531 / 0.497 / 0.567;
  |Pearson| 0.474 / 0.483 / 0.507 / 0.430; Spearman 0.449 / 0.536 / 0.497 / 0.559.
- 2026-12-26. Completed all 240 W25 reruns with saved predictions and all 180 shuffled-expression controls.
  Full results in `analysis/out/w26_report.txt` and `analysis/out/w26_swap_all.csv`.

**Expression controls.** Each entry is the three-seed mean swap accuracy with real expression minus
the mean after independently shuffling each gene across cells. Positive values favour real expression.
“Both” means shuffling node profiles and recomputing Pearson and Spearman from the shuffled profiles.
“Nodes” keeps the original correlations. Motifs and Geneformer inputs stayed fixed.

| Model and inputs shuffled | Cell | 10% | 20% | 40% | 60% | 74.3% |
|---|---|---:|---:|---:|---:|---:|
| SAGE, both | hESC | 0.0034 | 0.0266 | 0.0022 | 0.0132 | 0.0081 |
| SAGE, both | hHEP | 0.0608 | 0.0229 | 0.0088 | 0.0131 | -0.0077 |
| SAGE, both | mESC | 0.0132 | 0.0169 | 0.0079 | -0.0039 | 0.0091 |
| SAGE, both | mHSC-E | 0.0630 | 0.0116 | -0.0001 | 0.0108 | 0.0218 |
| SAGE, nodes | hESC | -0.0016 | 0.0281 | 0.0051 | 0.0134 | 0.0065 |
| SAGE, nodes | hHEP | 0.0346 | 0.0049 | 0.0062 | 0.0089 | -0.0058 |
| SAGE, nodes | mESC | 0.0133 | 0.0170 | 0.0070 | -0.0037 | 0.0075 |
| SAGE, nodes | mHSC-E | 0.0610 | 0.0199 | -0.0053 | 0.0083 | 0.0190 |
| Pair MLP, both | hESC | -0.0107 | 0.0072 | -0.0176 | -0.0011 | 0.0258 |
| Pair MLP, both | hHEP | 0.0292 | 0.0181 | 0.0182 | 0.0109 | 0.0183 |
| Pair MLP, both | mESC | 0.0435 | 0.0354 | 0.0339 | 0.0177 | 0.0193 |
| Pair MLP, both | mHSC-E | 0.0221 | -0.0068 | 0.0202 | 0.0113 | 0.0113 |

At 10%, shuffling both inputs reduced SAGE swap accuracy from 0.576 to 0.515 on hHEP and
from 0.627 to 0.564 on mHSC-E. At 74.3%, the largest SAGE drop was 0.022 on mHSC-E.
The pair MLP benefited most consistently on mESC across all five budgets. These differences
measure sensitivity to expression alignment on the swap task, not causal regulation.

## 4. W27 target label efficiency (2026-12-26)

Same-species pretraining and matched scratch runs at 10% and 20% target labels.

W27 motif graph comparison on ADA. 48/48 complete.

All 96 predictions checked against held-out rows. Mean across four cell types after averaging three seeds each. AP is average precision.

| Model | Target % | AUROC | AP | Within-TF |
|---|---:|---:|---:|---:|
| Label graph scratch | 10 | .8741 | .7563 | .6764 |
| Label graph transfer | 10 | .8742 | .7561 | .6888 |
| Motif graph scratch | 10 | .8744 | .7577 | .6800 |
| Motif graph transfer | 10 | .8745 | .7589 | .6892 |
| Label graph scratch | 20 | .8879 | .7787 | .7111 |
| Label graph transfer | 20 | .8899 | .7813 | .7205 |
| Motif graph scratch | 20 | .8871 | .7785 | .7138 |
| Motif graph transfer | 20 | .8890 | .7804 | .7218 |
| W24 SAGE | 20 | .8919 | .7875 | .7206 |
| scRegNet | 74.3 | .9060 | .8100 | .7392 |
| EASE gene | 74.3 | .8869 | .7650 | .7464 |
| DC-SBM | 74.3 | .9057 | .8154 | .7771 |
| Logistic with pair features | 74.3 | .9040 | .8084 | .7544 |

Neither transfer model beat scRegNet on any primary metric in any cell at either budget. At 20%, after excluding ordered pairs seen in source training, within-TF AUROC rose from .7115 to .7196 with label graph transfer and from .7140 to .7209 with motif graph transfer. Small improvements over matched scratch persist. W24 raw-profile SAGE remains competitive without source labels. The motif graph runs used GPUs and label graph runs used CPU. Small differences between graphs are exploratory on this single split. Full tables in analysis/out/w27_comparison.txt.

### 40% extension, 2026-12-26

All 48 additional runs verified. Equal-weight means over four cells and three seeds.

| Model | Target % | AUROC | AP | Within-TF |
|---|---:|---:|---:|---:|
| Label graph scratch | 40 | .9015 | .8020 | .7487 |
| Label graph transfer | 40 | .9023 | .8036 | .7519 |
| Motif graph scratch | 40 | .9000 | .7998 | .7471 |
| Motif graph transfer | 40 | .9017 | .8027 | .7495 |
| W24 SAGE | 40 | .9045 | .8102 | .7544 |
| scRegNet | 74.3 | .9060 | .8100 | .7392 |

W24 SAGE exceeded full scRegNet on all three means in hESC and mESC. Motif transfer did so on hESC alone. Label graph transfer was higher within TF on three cells, but lower in pooled AUROC and AP on all four. After excluding source pairs, transfer increased mean within-TF AUROC from .7491 to .7514 on the label graph and .7473 to .7490 on the motif graph. On hHEP motif transfer raised within-TF AUROC to .7862 vs .7616 for W24 SAGE and .7870 for full scRegNet. Descriptive comparisons on one test split.

## 5. W28 masked conditional logistic pilot
96 runs including the interaction ablation. Four-cell mean AUROC, AP and within-TF AUROC were .8985/.7938/.7379 at 20%, .9064/.8084/.7572 at 30% and .9118/.8178/.7721 at 40%. At 40%, the conditional model exceeded 74.3% scRegNet on all three metrics in hESC, mESC and mHSC-E. hHEP trailed on pooled AUROC and AP. The simulated masks ensure TF coverage. Performance on externally supplied incomplete profiles is unknown.

**Comparison with original SAGE.** Each row averages three seeds per cell, then weights the four
cells equally. SAGE is W24 `herogfpf`, with Geneformer and pair features. Swap accuracy is supplementary.
W24 did not include a 30% SAGE run.

| Model | Target labels | AUROC | AP | Within-TF AUROC | Swap |
|---|---:|---:|---:|---:|---:|
| SAGE | 10% | 0.8759 | 0.7610 | 0.6877 | 0.5881 |
| Conditional | 10% | 0.8842 | 0.7691 | 0.7052 | 0.6278 |
| SAGE | 20% | 0.8919 | 0.7875 | 0.7206 | 0.6045 |
| Conditional | 20% | 0.8985 | 0.7938 | 0.7379 | 0.6552 |
| Conditional | 30% | 0.9064 | 0.8084 | 0.7572 | 0.6842 |
| SAGE | 40% | 0.9045 | 0.8102 | 0.7544 | 0.6546 |
| Conditional | 40% | 0.9118 | 0.8178 | 0.7721 | 0.7001 |
| Without TF-to-TF matrix | 40% | 0.9089 | 0.8122 | 0.7607 | 0.6709 |
| SAGE | 74.3% | 0.9154 | 0.8281 | 0.7893 | 0.7084 |
| scRegNet | 74.3% | 0.9060 | 0.8100 | 0.7392 | 0.5000 |

The conditional model scored higher than SAGE on all four averages at each matched budget.
At 40%, swap accuracy was 0.7001 versus 0.6546 for SAGE, slightly below SAGE at 74.3% (0.7084).
Removing the learned TF-to-TF matrix reduced within-TF AUROC by 0.0114 and swap accuracy by
0.0292. The ablation retained TF-specific slopes and aggregate evidence from other TFs.
These are descriptive comparisons on one fixed split. Sources are the W24 refit scores,
`analysis/out/w26_swap_all.csv` and `analysis/out/w28_astra.csv`.

- 2026-12-26: slides for 19th - 26th December appended to the Research Presentation deck (prefix w1226_, 15 slides: title, this week's work, swap test, scRegNet at 0.5, swap table, SAGE vs simple models, shuffled expression, transfer, why a new model, TF example table, conditional model, results table, findings, open checks, ThankYou).

****** 26th dec ******

## 6. W29 validation of the W28 model on fresh splits

Reproduced all 96 pilot records without passing test labels to the predictor. Five new splits per cell completed. The study uses the same four TFs+500 datasets.

**Correctness.** The original 96 records reproduced to 1e-9 on all reported metrics. Deliberate overlap triggered rejection. Flipping test labels left predictions identical on split 0 of all four cells. A global training-label permutation at 40% gave within-TF AUROC 0.487–0.510 across cell means. Every TF had supplied rows. Of 905 TF-by-split instances, 56/39/26 had no supplied positive at 20/30/40%. TFs without any supplied rows are unsupported. The model consumes both supplied positives and benchmark negatives.

**Frozen and tuned model.** Four-cell means over five fresh random splits. Validation selected matrix and TF-slope shrinkage within each label budget. All 540 local results complete.

| Arm | Budget | AUROC | AP | Within-TF |
|---|---:|---:|---:|---:|
| Frozen | 20% | .8975 | .7929 | .7376 |
| Tuned | 20% | .8962 | .7906 | .7347 |
| Frozen | 30% | .9065 | .8103 | .7606 |
| Tuned | 30% | .9051 | .8082 | .7585 |
| Frozen | 40% | .9126 | .8216 | .7775 |
| Tuned | 40% | .9113 | .8190 | .7759 |

**Ablations.** At 40%, removing aggregate count features reduced within-TF AUROC to .7527, positive-only neighbourhood evidence to .7510, removing the matrix to .7647, sharing all feature slopes to .7662, removing motifs to .7671, removing correlations to .7730, and removing both pair inputs to .7614. The matrix gain rose from .0028 at 20% to .0128 at 40%. Restricting comparisons to the same TF and identical training target-positive count gave .6859 vs .6608 without the matrix at 40%, covering 83.3% of test positives on average. Dropping reverse training pairs gave .7778.

**Biological checks.** After Holm correction across 16 TF-identity permutation tests, symmetric learned weights associated with held-out target correlation in all cells, STRING scores ≥0.7 in hESC, mESC and mHSC-E, and experimental-channel support in hESC and mESC. No family association survived. Empirical training TF correlations predicted held-out target correlation better than learned weights in all cells on the same eligible pairs. These are associations, not physical interactions. See analysis/out/w28check/biology.csv and overlap.csv.

**Prior art.** Dependency networks and GRN collaborative filtering predate W28. The novelty assessment is in analysis/W28_NOVELTY.md. No priority claim for the formulation.

**Retrained references.** All 80 ADA runs completed. Train and test digests matched across methods. SAGE scored .8923/.7857/.7181 at 20%, .9011/.8018/.7485 at 30% and .9064/.8109/.7625 at 40% (AUROC/AP/within-TF). Full scRegNet scored .9075/.8155/.7541. Four of 20 scRegNet fits selected epoch 600, the cap.

**40% versus full scRegNet.** Frozen model gains were .0051/.0062/.0235, winning 15/20, 11/20 and 18/20 paired cell-splits respectively. All three means improved in hESC and mESC. hHEP improved only within TF. mHSC-E trailed on AP by .0014. All four cells improved within TF. All three metrics improved against matched SAGE in all four cells at 40%.

**Uncertainty.** None of 18 primary cell-level comparisons survived Holm correction. Four cell types permit a minimum two-sided sign-flip p of .125. Exploratory paired TF tests against scRegNet survived Holm correction for the mESC gain at 40% and hHEP loss at 20%. TFs share targets. Fresh splits reuse the same four networks and do not establish external generalization or assay savings. See analysis/W28_VALIDATION.md.

## 7. W29 biological priors for TF interactions (step 3)

Completed 540 fits across four cells, five existing validation splits and three budgets. All 60 frozen W28 controls reproduced the original logits to 1e-9. The joint model adds learned motif-profile, STRING and Geneformer terms to the directed TF matrix.

| Model | Labels | AUROC | AP | Within-TF AUROC |
|---|---:|---:|---:|---:|
| Frozen | 20% | .89749 | .79292 | .73760 |
| Joint prior | 20% | .89773 | .79323 | .73863 |
| Frozen | 30% | .90650 | .81030 | .76061 |
| Joint prior | 30% | .90674 | .81049 | .76143 |
| Frozen | 40% | .91262 | .82164 | .77753 |
| Joint prior | 40% | .91284 | .82159 | .77842 |
| scRegNet | ~74% | .90750 | .81546 | .75405 |

Within-TF gains from the joint prior were .00104, .00082 and .00088. STRING alone contributed most of the observed low-budget gain (.73851 and .76140 at 20% and 30%). Geneformer alone, adaptive shrinkage and graph smoothing did not consistently improve the frozen model. Correctly aligned joint priors beat shuffled priors on mean within-TF AUROC at all budgets. No cell-level difference survived Holm correction. At 30%, pooled AUROC and AP still trail full scRegNet. The extension did not reduce the budget required to beat all three reference means. Full tables in analysis/out/w29prior/report.txt.

### W29 step 3 follow-up — target features and Gaussian mixtures

360 target-model fits, 280 GMM comparison rows including controls and 80 hybrid scores. These share five masks per cell. All 720 numeric records are present once. The primary target model uses expression, motif and Geneformer target profiles with shared and TF-specific coefficients. The combined arm adds nonlinear count effects. The hybrid combines that arm with both GMM predictions.

| Model | Target labels | AUROC | AP | Within-TF |
|---|---:|---:|---:|---:|
| scRegNet | ~74% | .90750 | .81546 | .75405 |
| W28 | 20% | .89749 | .79292 | .73760 |
| Target | 20% | .90233 | .80208 | .74686 |
| Hybrid | 20% | .90373 | .80430 | .75222 |
| W28 | 30% | .90650 | .81030 | .76061 |
| W28 + two GMM scores | 30% | .90795 | .81349 | .77422 |
| Target | 30% | .91010 | .81691 | .76853 |
| Target + nonlinear counts | 30% | .91110 | .81778 | .77061 |
| Hybrid | 30% | .91167 | .81894 | .77637 |

At 30%, the primary target model and the follow-up hybrid improved all three metrics over W28 on each of 20 paired cell-splits. The hybrid exceeded full scRegNet in 15/20 AUROC, 12/20 AP and 16/20 within-TF comparisons. Three of four cell types improved on all three five-split means. hHEP trailed on AUROC and AP. No gain survived cell-level Holm correction. The 20% hybrid still trailed full scRegNet. This is exploratory because the new models reused the validation masks. See analysis/W29_TARGET.md.
