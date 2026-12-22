# Multimodal Learning Lab

**From classical shared representations to modern multimodal models, with runnable notebooks and biomedical applications.**

This is my working companion to a series of blog posts about multimodal machine learning. Each notebook develops a question, connects the mathematics to an implementation, and reports what the experiment can and cannot establish.

The first sequence covers shared versus modality-specific variation, linear CCA, whitening, and Deep CCA. The first real-data project uses my public TCGA pan-cancer dataset. Later topics include multimodal VAEs, contrastive learning, and learned fusion.

## Notebook index

Paths and notebook numbers are intended to stay stable so blog posts can link to them.

| Notebook | Lecture connection | Data needed | Status |
|---|---|---|---|
| [01 · Shared and private signal](notebooks/01_shared_and_private_signal.ipynb) | Lesson 1 | None | Executable illustration |
| [02 · CCA versus standardized PLS](notebooks/02_cca_and_standardized_pls.ipynb) | Lesson 2 and follow-up | None | Executable comparison |
| [03 · Whitening and SVD](notebooks/03_whitening_and_svd.ipynb) | Lesson 3 | None | Executable derivation |
| [04 · The Deep CCA objective](notebooks/04_deep_cca_objective.ipynb) | Lessons 4–5 | None | Loss and gradient checks; not a training-procedure reference |
| [05 · TCGA data audit](notebooks/05_tcga_data_audit.ipynb) | First real-data project | Optional local RData files | Runs without data; audits supplied files when available |
| [06 · Extracting the reference DCCA procedure](notebooks/06_dcca_reference_procedure.ipynb) | Practical workflow | Versioned source manifest | Source-to-TCGA procedure map |

TCGA training results have **not** been produced. Notebook 05 does not manufacture results or infer unknown R object names. The small generated-data illustrations validate mechanisms; they are not paper-scale benchmark reproductions.

Blog posts will be linked in [the post index](docs/blog/index.md) as they are published. No blog service or publishing workflow is required to use the notebooks.

## Setup

Python 3.11 or 3.12 is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU PyTorch; choose a suitable build from pytorch.org for GPU use.
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m ipykernel install --user --name multimodal-learning-lab --display-name 'Multimodal Learning Lab'
jupyter lab
```

Select the **Multimodal Learning Lab** kernel. Install the project in editable mode even if you open notebooks from their own folder; shared code is imported from `src/`.

`requirements.txt` installs portable dependency ranges. `requirements-lock.txt` records the exact CPU environment tested for this snapshot, including development dependencies; it is not a universal CUDA/macOS lock. See [reproducibility notes](docs/reproducibility.md).

```bash
python -m pip install -e '.[dev]'
python -m pytest
python scripts/execute_notebooks.py
```

The notebook runner uses the current Python interpreter's environment and writes freshly executed copies under `outputs/executed/`. It never overwrites the source notebooks.

If the host does not permit local Jupyter/ZMQ sockets, use `python scripts/execute_notebooks.py --in-process`. This executes all plain-Python cells and captures figures, but does not test the Jupyter kernel transport. Notebook metadata records that execution mode.

## Repository layout

```text
notebooks/              Numbered explanations and runnable experiments
src/multimodal_lab/     Small reusable implementations, separate from narrative
tests/                 Numerical correctness and gradient checks
configs/               Versioned experiment and dataset specifications
data/raw/              Local source files; ignored by Git
data/processed/        Local derived matrices; ignored by Git
outputs/               Generated figures, executed notebooks, metrics; ignored by Git
scripts/               Notebook execution and data-inspection entry points
docs/                  Data provenance, reproduction scope, and blog post index
.github/workflows/     CPU tests and notebook smoke checks
```

## TCGA project

Pinned source: [Multi-Omic Pan-Cancer data from TCGA, version 1](https://data.mendeley.com/datasets/r8p67nfjc8/1), DOI **10.17632/r8p67nfjc8.1**, published 1 June 2020.

The public description reports 5,408 observations with expression, methylation, and copy-number blocks. We will start with expression and methylation, using CNV later. The matrices and their original annotations remain in the source dataset, rather than being copied into Git.

Read [the data guide](data/README.md) before downloading or transforming files. Sample IDs, orientation, and preprocessing history must be verified from the actual files. Download access was unavailable during initial setup, so no packaged matrix has been inspected yet.

The initial comparison is **regularized linear CCA versus Deep CCA**, with patient-level splits when necessary, matched/shuffled pairing controls, training-only fitted transformations, and separate representation and downstream evaluations. Full-cohort preprocessing already present in the published data limits claims of a fully inductive raw-to-prediction evaluation.

## Reproduction scope

The explanatory Deep CCA helper follows the regularized canonical-correlation objective from Andrew et al. (2013), with Cholesky whitening as an equivalent numerical formulation. The practical training workflow is to be extracted from an upstream DCCA example notebook, rather than invented from that helper. See [the procedure map](docs/dcca_reference_procedure.md) and [the reproduction card](docs/reproduction_card.md) for the selected source, its version, and changes needed for TCGA. No exact reproduction of the 2013 paper's training protocol or headline results is claimed.

## References and license

References are collected in [references.bib](references.bib). Main starting points:

- Andrew et al. (2013), [Deep Canonical Correlation Analysis](https://proceedings.mlr.press/v28/andrew13.html).
- González-Reymúndez and Vázquez (2020), [Multi-omic signatures identify pan-cancer classes of tumors beyond tissue of origin](https://doi.org/10.1038/s41598-020-65119-5).

Repository code and original notebook text: MIT. The TCGA-derived dataset is separately licensed CC BY 4.0 according to its Mendeley record; its attribution and terms are not replaced by this repository's software license.
