# W28 literature and paper positioning

## Assessment

The strongest candidate contribution is a label-efficiency study of **partially pooled logistic regression for TF–target completion**, with a compact model as the instrument. A claim of a new class of learning algorithm would be difficult to defend. The targeted search below did not establish priority for the exact combination. This is a focused prior-art review, not a systematic review.

For each TF, W28 predicts a binary target label given the observed labels of other TFs on the same gene, plus TF–gene and target features. The input for TF k and gene g is the observed label minus the smoothed training rate of k, multiplied by its observation indicator. Missing entries contribute zero. A learned directed matrix has a zero diagonal. Aggregate count features explicitly omit the queried TF. Coefficients have shared and TF-specific components with quadratic penalties. The sum of observed logistic losses with those penalties is convex for fixed predictors. The conditional models need not define a consistent joint distribution. The term “conditional logistic regression” alone can be confused with matched case-control regression.

## Nearest prior work and what it rules out

| Precedent | Overlap and distinction |
|---|---|
| [Heckerman et al., dependency networks](https://www.jmlr.org/papers/volume1/heckerman00a/html/) and [Guo and Gu, conditional dependency networks](https://ijcai.org/proceedings/2011/220) | Predicting one label from other labels and covariates is established. The W28 question concerns partially observed labels at prediction time, with a direct one-pass predictor and parameter sharing. |
| [Ravikumar et al., Ising neighbourhood selection](https://arxiv.org/abs/1010.0311) | Penalized logistic neighbourhood fitting is established. W28 uses directed predictive weights, partial pooling and observed entries. It does not recover a physical interaction graph or claim an Ising joint model. |
| [Recommendation for GRNs](https://www.inderscience.com/info/e_inarticle.php?artid=99714) and [WINTF](https://pubmed.ncbi.nlm.nih.gov/31061989/) | Both collaborative filtering for GRNs and completing TF targets using incomplete associations predate W28. WINTF uses one-class tri-factorization with network information. Here supplied negatives contribute explicitly to the masked context. |
| [NetREX-CF](https://www.nature.com/articles/s42003-022-04226-7) | Incomplete regulatory priors plus expression are established. NetREX-CF jointly models expression and network structure. W28 directly estimates conditional edge scores with correlation and motif covariates. |
| [Stock et al., v2](https://www.biorxiv.org/content/10.64898/2025.12.19.695616v2.full.pdf) | Sections 2–4 examine sampling, degree baselines and performance collapse under degree-aware negatives, including GeneLink and GNNLink. Even genuine biological hub effects can make edge scores optimistic. A degree-bias diagnosis is insufficient as a contribution. Our matched-degree diagnostic holds TF and observed positive target count fixed within comparisons. It does not reproduce their negative sampler. |

## What a defensible paper must separate

1. The reduction in **supplied labelled pairs** relative to a particular baseline. This does not establish a reduction in the number of assays. Uniform random masks assume broad TF coverage.
2. The incremental gain from learned TF dependencies over aggregate counts, shared slopes and direct pair information. Report the matrix ablation at every budget, including settings with small gains.
3. The measured association between model coefficients and biological annotations. Compare against simple training co-occurrence. A learned weight is predictive evidence, not a direct regulatory or physical interaction.
4. Original split exploration versus fresh masks of the same benchmark. Repartitioning is a robustness test. It cannot establish external generalization.

Search scope on 2026-12-26 included supervised GRN inference, collaborative filtering, matrix completion, conditional and dependency networks, TF-target imputation, regularized logistic neighbourhoods and degree-aware evaluation. Reviewed the Stock v2 PDF, the NetREX-CF article and primary article records or abstracts for related methods. No claim that other formulations are absent.
