# Extracting the DCCA procedure from example notebooks

The user requested an example-notebook-led procedure. Pending a more specific link, the reference is CCA-Zoo's published **Deep Canonical Correlation Analysis (CCA) using cca_zoo** notebook, generated from `examples/plot_dcca.py`.

## Pinned source

- Repository: https://github.com/jameschapman19/cca_zoo
- Tag: **v2.5.0**
- Commit: **279964ce9f25a961587037e70269414362269edd**
- Example: https://github.com/jameschapman19/cca_zoo/blob/279964ce9f25a961587037e70269414362269edd/examples/plot_dcca.py
- Custom-data companion: `examples/plot_dcca_custom_data.py` at the same commit.
- Archived source snapshots and original MIT license: `references/cca_zoo_v2_5_0/`.
- Exact source hashes: `configs/dcca_reference.json`.

## Procedure extracted from the example

| Stage | Reference procedure | TCGA adaptation |
|---|---|---|
| Pair views | Split MNIST images into two halves | Join expression and methylation using verified sample IDs |
| Reproducibility | Seed 42 | Record seed and patient-level split manifest |
| Prepare data | Training and validation loaders | Training, validation, and untouched test loaders; preprocessing fitted on training only |
| Encoders | Separate encoders, 392 inputs per view | Actual retained expression/methylation dimensions; record feature selection/PCA |
| Shared width | `LATENT_DIMS=2` | Tune representation width on validation data |
| Fit | Instantiate `DCCA`, train with Lightning for 10 epochs | Start with the same loader/model/trainer sequence; select checkpoints using validation evidence |
| Inspect | Scatter, UMAP and t-SNE of validation encodings | Plot only as diagnostics; report held-out correlations and appropriate biological metrics |
| Compare | Additional DCCA variants in later sections | First compare a linear CCA baseline and a training-pair permutation control; keep encoders independently initialized across comparisons |

This is an extraction and adaptation plan, not evidence of completed CCA-Zoo or TCGA training. The source notebook itself reuses encoder objects for later model variants, so those sections are not assumed to be independent fresh-initialization comparisons.

## Important objective difference found in the source

At this commit, `DCCA.objective` is `_CCALoss`. In `cca_zoo/deep/objectives.py`, that loss forms `T.T @ T`, takes its eigenvalues, and sums the positive values with a negative sign. Those values are **squared singular values**. Thus this implementation optimizes a squared-correlation sum, not the original paper's singular-value sum described in our lectures.

Our `multimodal_lab.dcca.dcca_loss` is an explanatory implementation of the **original singular-value-sum objective**. It is not silently substituted and called source-identical. Before the training notebook is finalized, select and document either:

1. **Source-procedure track:** use the pinned upstream implementation, identify the squared-correlation objective, and reproduce that procedure before adaptation.
2. **Paper-objective track:** preserve the example's data/encoder/trainer workflow but explicitly replace its loss with the paper objective, then report this as an adaptation.

The original 2013 paper also used a different optimizer and initialization protocol. Neither track is automatically an exact reproduction of its reported experiments. Notebook 06 executes the extracted upstream loss on fixed tensors and checks the objective difference; it does not fit a network.

## Avoid version mixing

The current CCA-Zoo website documents a newer API, including parameter names such as `n_components`, whereas the pinned v2.5.0 example uses `latent_dimensions`. Never combine tutorial cells from one version with an unpinned current installation and label the result reproduced. A separate reference environment will be locked when we implement training; it is deliberately not added to the already-tested foundation environment merely for this source inspection.
