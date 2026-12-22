# Reproducibility

`pyproject.toml` specifies compatible dependency ranges. `requirements-lock.txt` is a snapshot of the tested Python 3.12 CPU environment, including tools for notebooks and tests. The local PyTorch version includes a `+cpu` build identifier and may require the PyTorch CPU index when installing the exact snapshot:

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
```

Run from the repository root. The snapshot does not make cross-platform bitwise reproducibility guarantees; macOS/GPU users should select an appropriate PyTorch build and record their resolved environment.

Notebooks print package versions, seed generated data and network initialization, and can be re-executed without internet access after dependency installation. Numerical unit tests use float64 and tolerances rather than asserting identical floating-point bytes. The Deep CCA demonstration is a small mechanism check; it is not a real-data or generalization benchmark.

## Blog links

Link to an individual `.ipynb` path for GitHub's rendered view. Use a commit-specific URL when a post refers to a fixed set of results. For a Colab link, point to the same notebook URL through `https://colab.research.google.com/github/OWNER/REPO/blob/main/notebooks/FILE.ipynb`; Colab users must clone/install the repository before its shared imports work. Colab has not been tested here.

## Adding a lecture

Create the next numbered notebook with motivation, equations, code, interpretation, a short exercise and worked solution, and primary references. Keep substantive implementations in `src/multimodal_lab/`. Add numerical checks for new objectives, update the README and blog index, and execute the notebook before labeling it runnable. Preserve published notebook paths so existing blog links keep working.
