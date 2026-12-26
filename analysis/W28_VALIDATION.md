# W28 validation on supplied labels

**The 40% result replicated as a four-cell average.** The frozen model improved within-TF ranking in each cell relative to full scRegNet. The pilot's simultaneous win on all three metrics in three cells fell to two. The 30% result is mixed. No equivalence margin was specified.

## Design and audit

Five random permutations per cell of the same four BEELINE TFs+500 labelled matrices, seeds 28101–28105, original test sizes. Targets used nested, label-blind training prefixes. The algorithms never selected which pairs to query. A label means a supplied positive or benchmark negative. The original simulation stratified by TF and label, so the mask protocol also changed. This is internal replication, with one training seed per split. scRegNet and SAGE use the repository's W24 recipes, an inner validation split and refitting from initialization. Four of 20 scRegNet fits chose the final allowed epoch (600).

The frozen pilot predictor reproduced all 96 original metric records without receiving test labels. Explicit overlap raised an error, flipped test labels left predictions unchanged, and the target TF cannot contribute its own observation through the masked neighbour matrix. Its prevalence is a fitted intercept input. All 620 final fits passed split identity checks. The 720 inner candidate evaluations are separate from this count. Every TF had supplied rows. At 20%, 56 of 905 TF-by-split instances had no positive example. A TF absent entirely from training remains unsupported.

## Results

Means over five splits per cell and four equally weighted cells. AP denotes average precision.

| Method | Labels | AUROC | AP | Within-TF AUROC |
|---|---:|---:|---:|---:|
| scRegNet | ~74% | .9075 | .8155 | .7541 |
| SAGE | 20% | .8923 | .7857 | .7181 |
| Frozen | 20% | .8975 | .7929 | .7376 |
| SAGE | 30% | .9011 | .8018 | .7485 |
| Frozen | 30% | .9065 | .8103 | .7606 |
| SAGE | 40% | .9064 | .8109 | .7625 |
| Frozen | 40% | .9126 | .8216 | .7775 |
| Tuned | 40% | .9113 | .8190 | .7759 |

At 40%, frozen minus full scRegNet by cell:

| Cell | AUROC | AP | Within-TF |
|---|---:|---:|---:|
| hESC | +.0102 | +.0126 | +.0219 |
| hHEP | −.0017 | −.0042 | +.0054 |
| mESC | +.0103 | +.0178 | +.0481 |
| mHSC-E | +.0018 | −.0014 | +.0186 |

## What carries the signal?

Validation-only selection among 12 combinations of matrix and slope scales underperformed the frozen model on all nine budget-metric averages. Keep the frozen specification. At 40% the within-TF AUROC fell from .7775 to .7527 without aggregate target counts, .7510 using only positives as neighbour evidence, .7647 without the learned TF matrix, .7662 without TF-specific slopes, .7671 without motif inputs, .7730 without expression correlations and .7614 without both biological inputs. The positive-context variant still uses negative labels in fitting and TF prevalence. It changes residual coding as well, so its effect cannot be attributed purely to negatives.

The learned matrix added .0028/.0074/.0128 within-TF at 20/30/40%. At 40%, comparing targets of equal training positive count within each TF gave .6859 vs .6608 without the matrix, covering 83.3% of test positives on average. This controls one shortcut only. Dropping test pairs with the reverse orientation observed in training gave .7778.

## Statistical limits

The paired 40% differences versus full scRegNet were +.0051, +.0062 and +.0235. Descriptive 95% percentile intervals resampling four cell means 20,000 times were [+.00002,+.0102], [−.0028,+.0152] and [+.0096,+.0407]. Four clusters give coarse, unstable intervals. The exact two-sided sign-flip p-values were .25, .50 and .125. No primary comparison survived Holm correction across 18 contrasts. The smallest possible two-sided p-value is .125. The 20 cell-splits are not independent biological replicates.

Exploratory Wilcoxon tests used one mean paired within-TF difference per TF across eligible splits. After Holm across 24 tests, the model exceeded scRegNet in mESC at 40% and fell behind in hHEP at 20%. It exceeded matched SAGE in hESC at 20% and hHEP at 30% and 40%. TFs share genes. Their tests do not replace the cell-level analysis.

## Interpretation of the learned matrix

At 40%, symmetrized weights tracked held-out shared target patterns (mean Spearman .171–.285 across cells). On identical eligible pairs, training co-occurrence alone was more correlated with held-out patterns in every cell (.307–.698 vs .176–.293). Weights therefore have predictive value without establishing a superior map of TF partnerships.

Using 1,999 TF identity permutations and Holm correction across 16 tests, associations with [STRING](https://string-db.org/help/scores/) combined evidence ≥.7 survived in hESC, mESC and mHSC-E. Experimental support within those retained edges survived in hESC and mESC. STRING associations need not be physical binding. No [JASPAR family](https://jaspar.elixir.no/downloads/) test survived. Only 4–24 same-family pairs were available per cell. Annotation overlap, hub effects and shared training information limit interpretation. Motifs came from existing 2024 files. The [2026 metadata](https://mencius-pub.uio.no/JASPAR/JASPAR_metadata/2026/ultimate_metadata_table_CORE.tsv) were used only for family evaluation.

## Evidence

[Prior art](W28_NOVELTY.md) · [Cell means](out/w28check/cells.csv) · [All fits](out/w28check/seeds.csv) · [Paired contrasts](out/w28check/paired.csv) · [TF tests](out/w28check/paired_tf.csv) · [Biological tests](out/w28check/biology.csv) · [Co-occurrence](out/w28check/overlap.csv) · [Coverage](out/w28check/audit.csv) · [Sensitivity](out/w28check/sensitivity.csv)
