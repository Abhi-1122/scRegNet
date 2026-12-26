# W29 target features and Gaussian mixtures

At 30% supplied labels, both the primary model and the subsequent hybrid exceeded full scRegNet on all three four-cell averages. The 20% target remains open. The five existing W28 masks are development data for this study.

## Architecture

W28 estimated a target's popularity from the supplied labels. W29 also estimates how likely a gene is to be a target from its own features. It adds a shared target score and a regularized TF-specific correction to the logit. The inputs are summary statistics and principal components of expression, motif profiles across regulators and Geneformer embeddings. The biological prior on the TF matrix remains in place. The combined variant adds nonlinear terms for positive and negative counts and centered evidence.

The Gaussian mixture experiments use soft memberships of genes in groups. One groups genes by expression and Geneformer features. The other fits only observed entries in a matrix of TF label residuals. Both average 5- and 12-component predictions. A logistic regression learns to combine them with the conditional model from three-fold out-of-fold predictions inside each supplied training set. No extra labels are acquired. These are transductive models with access to unlabelled features of all genes.

## Comparisons at 30%

| Method | AUROC | AP | Within-TF AUROC |
|---|---:|---:|---:|
| scRegNet at ~74% | .90750 | .81546 | .75405 |
| W28 | .90650 | .81030 | .76061 |
| Feature GMM | .87373 | .74497 | .65562 |
| Masked GMM | .89910 | .79831 | .72687 |
| W28 plus both GMMs | .90795 | .81349 | .77422 |
| Shared target score only, with TF prior | .90883 | .81486 | .76358 |
| Target features permuted across genes | .90600 | .80886 | .76030 |
| Hierarchical target model without TF prior | .90990 | .81682 | .76758 |
| Hierarchical target model | .91010 | .81691 | .76853 |
| With nonlinear counts | .91110 | .81778 | .77061 |
| With nonlinear counts and both GMMs | .91167 | .81894 | .77637 |

The target features alone closed the mean AP gap. Adding GMMs to the nonlinear version contributed .00057 AUROC, .00116 AP and .00576 within-TF. The main justification for their extra complexity is better within-TF ranking.

## Hybrid at 30% compared with full scRegNet

| Cell | AUROC difference | AP difference | Within-TF difference |
|---|---:|---:|---:|
| hESC | +.00832 | +.00450 | +.02301 |
| hHEP | −.00349 | −.00868 | +.00005 |
| mESC | +.01046 | +.01737 | +.05078 |
| mHSC-E | +.00138 | +.00075 | +.01542 |

The near-zero hHEP ranking difference should be treated as inconclusive. The 30% hybrid was developed after seeing the first GMM results. Four cell-level observations give a minimum exact two-sided sign-flip p of .125. These are descriptive improvements, with no corrected statistical superiority claim. Counts refer to labelled pairs, not assays.

[Full means](out/w29target/means.csv) · [Per-cell results](out/w29target/cells.csv) · [Paired tests](out/w29target/paired.csv) · [Target model](w29_target.py) · [Mixtures](w29_gmm.py) · [Hybrid](w29_hybrid.py)
