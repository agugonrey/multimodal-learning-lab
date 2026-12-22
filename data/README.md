# Pan-cancer data

Use [release 1](https://doi.org/10.17632/r8p67nfjc8.1) and review the [original preprocessing](https://doi.org/10.1038/s41598-020-65119-5). Keep the CC BY 4.0 attribution with derivative data. The software license covers code separately.

1. Place GE.RData and METH.RData in data/raw. Run `python scripts/audit_tcga.py` locally to inspect object names, dimensions and identifiers. Keep previews private.
2. Set the object names and transpose flags in the notebook after verifying the axes. Each matrix needs a labeled sample axis and unique feature labels. If R dimnames are lost, recover them from the original annotation before proceeding. Do not align by row order or reapply the published adjustments.
3. Supply data/raw/samples.csv with string columns sample_id, patient_id and cancer. Use verified annotations. Select one paired specimen per patient in advance using a consistent rule. The manifest defines the cohort. Every listed sample must occur in both views and every cancer needs at least two patients. Review small strata before interpreting the shuffle control.
4. Set TCGA = True. The notebook uses all original features for interpretation and fits PCA separately in each half. Allow several GB of memory. The optional kernel fit scales cubically in patients.

Record source hashes, exclusions, sample selection, feature annotation version and run settings alongside any findings. The R object layout and annotation mapping have yet to be verified on the actual files.
