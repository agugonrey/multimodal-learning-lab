# Deep CCA reproduction card

## Question

Does a nonlinear paired representation improve held-out cross-modal association over a regularized linear CCA baseline on the selected TCGA-derived dataset?

## What is implemented

- Row-observation convention, column centering, and sample covariances with divisor `m - 1`.
- Separate positive ridge terms (currently the same configurable scalar) for within-view covariances.
- Negative sum of selected singular values of whitened cross-covariance.
- Cholesky whitening rather than symmetric inverse-square-root whitening. The two produce the same regularized singular values up to numerical error; this is tested against the NumPy symmetric formulation.
- A small encoder class for explanation; the notebook checks the loss and gradients rather than inventing a training procedure.

## What differs from Andrew et al. (2013)

The original article reported denoising-autoencoder initialization and better full-batch L-BFGS optimization than the stochastic alternative it tried. The supplied objective notebook does not reproduce that optimizer or initialization. The practical workflow will follow the identified upstream DCCA example, with its actual loss and settings inspected separately; see `docs/dcca_reference_procedure.md`. The TCGA task uses different data. No original benchmark result is claimed.

## Evaluation contract for the TCGA extension

1. Freeze matched sample IDs and patient groups before splitting; retain the split manifest locally.
2. Fit all new preprocessing on the training partition. Document any full-cohort preprocessing already inherited from the published files.
3. Match component count and validation effort across baselines. Report both PCA-plus-ridge-CCA and DCCA input processing, so preprocessing differences are visible.
4. Fit a final linear CCA alignment on training encoder outputs. Reuse those directions for held-out Pearson correlations. The regularized training singular values are not the same statistic as held-out ordinary correlations.
5. Include a model trained with permuted training pairs, evaluated on the original correctly paired held-out data. Repeat seeds and permutations rather than treating one shuffle as a significance test.
6. Report per-component correlations and their sum; keep sample sizes, seeds, hyperparameters and training history. Any downstream classification/regression is evaluated separately.

## Status

The mathematics and gradient calculations have executable checks. The four foundation notebooks are designed to execute without external data. The TCGA audit is data-optional. TCGA training and empirical comparisons remain to be implemented after file inspection; there are no TCGA performance claims.
