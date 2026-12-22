# Multimodal Learning Lab

Which gene expression and DNA methylation patterns recur across groups of tumors? Does a deep model recover those relationships more consistently than a linear or kernel method?

[**Explore TCGA with CCA-Zoo**](notebooks/tcga_cca_zoo.ipynb)

The notebook compares seven methods on the same patient partitions. It tracks how well each association carries across halves and which genes and methylation features recur when each half is analyzed independently.

The [pan-cancer data](https://data.mendeley.com/datasets/r8p67nfjc8/1) were adjusted for covariates across the full cohort. The comparisons measure stability within that adjusted cohort. Independent data would be needed to establish predictive performance or validate the biological findings.

## Run

With Python 3.12 in a fresh environment, run

```bash
python -m pip install -r requirements.txt
jupyter lab notebooks/tcga_cca_zoo.ipynb
```

The default run uses simulated data to check the analysis. Follow the [data guide](data/README.md) to switch to TCGA.
