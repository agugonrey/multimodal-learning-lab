# Validation of the starter snapshot

Validated in a Python 3.12.16 CPU environment using PyTorch 2.5.1+cpu. Exact installed distributions are recorded in `requirements-lock.txt`.

## Completed

- `python -m pytest`: **9 passed**.
- `python scripts/execute_notebooks.py --in-process`: **all 6 notebooks executed**.
- All notebook code cells and project Python files parsed successfully.
- The DCCA Cholesky formulation agrees numerically with symmetric-whitening ridge CCA.
- Automatic differentiation agrees with finite differences on the tested nondegenerate tensors.
- Source snapshot hashes agree with the pinned CCA-Zoo manifest.
- The extracted upstream squared-correlation loss and our paper-style singular-value loss were both executed on the same tensors and their distinction checked.

## Limits

This host did not permit Jupyter/ZMQ's local socket-based kernel startup. Notebook code was therefore executed in the runner's explicit in-process mode, which captures printed and figure outputs and records this mode in notebook metadata. The normal kernel path and the included GitHub Actions workflow have not been verified remotely.

No TCGA file has been loaded; notebook 05 executed its documented missing-data branch. No CCA-Zoo training or TCGA training was performed. There are no held-out biomedical performance results in this snapshot.
