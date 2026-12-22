# TCGA source data and audit

Use **version 1** of https://data.mendeley.com/datasets/r8p67nfjc8/1 .

Published metadata (not file-level verification):

| Expected file | Modality | Published feature count |
|---|---|---:|
| GE.RData | Gene expression | 20,319 |
| METH.RData | CpG-island methylation | 28,241 |
| CNV.RData | Gene-level copy-number intensity | 11,552 |

The record reports 5,408 samples across 33 cancer types. Do not assume that all samples are unique patients or that file rows are already in identical order.

## Local setup

1. Download the files from the pinned dataset page and put them in `data/raw/` (or set `TCGA_DATA_DIR` to another folder).
2. Install the optional reader: `python -m pip install -e '.[tcga]'`.
3. Run notebook 05 or `python scripts/audit_tcga.py`.
4. Review R object names, matrix orientation, exact sample/feature identifiers, missingness, and any phenotype objects before creating paired matrices.

The audit prints inventories and file SHA-256 checksums without rewriting the data. `pyreadr` can read many R matrices and data frames but not arbitrary R object classes. If it cannot decode a file, inspect/export the object with R rather than guessing its layout.

No automated downloader is included: the site's direct metadata/download endpoint returned HTTP 403 during setup. No data file was downloaded, and no sample-ID convention has been verified. This is a documented access limitation, not evidence that the dataset itself is unavailable.

## Before fitting models

- Establish which dimension corresponds to samples using actual identifiers and annotations. Do not transpose solely from the larger dimension.
- Require unique sample IDs and align by identity; never silently pair rows by their current order. Derive patient grouping from verified metadata/barcodes, and keep a patient's samples in a single partition.
- Audit transformation history. The publication describes imputation, ComBat, and tissue adjustment; establish which operations are present in these particular files and whether they used the full cohort.
- Do not log or standardize an already transformed matrix blindly. In particular, verify the stored methylation transformation rather than relying solely on the formula printed in the record.
- Split before fitting any new imputation, scaling, feature selection, PCA, CCA alignment, or network. Reuse training-fitted transformations on validation/test observations.
- Tune on validation data; reserve the final test set. Raw omics feature-space CCA may be too large or singular: a train-fitted PCA baseline and/or ridge are required design choices.
- Compare fixed held-out canonical scores. Re-fitting CCA directions on the test set answers a different question and must not be labeled as inductive performance.
- Tissue-adjusted features make tissue-of-origin prediction an unsuitable sole success criterion. Methylation-derived immune scores may not be independent validation of methylation representations.

Original source and article attribution must accompany redistributed derived data. Raw matrices, real sample IDs, phenotype tables, and generated patient-level outputs are ignored by Git in this repository.
