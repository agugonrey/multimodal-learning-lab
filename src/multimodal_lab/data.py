"""Explicit row-ID alignment for independent modality matrices."""

import pandas as pd
import numpy as np


def align_modalities(x, y):
    """Inner join by unique row labels; preserve X order and return excluded IDs.

    Does not infer patient IDs, transpose matrices, impute values, or deduplicate
    patients. Those choices require inspecting the actual dataset metadata.
    """
    for frame in (x, y):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Provide pandas DataFrames with sample IDs in the index")
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError("Sample IDs must be unique and nonmissing")
        if not frame.columns.is_unique:
            raise ValueError("Feature names must be unique")
    common = x.index[x.index.isin(y.index)]
    if len(common) < 2:
        raise ValueError("At least two matching sample IDs are required")
    return x.loc[common].copy(), y.loc[common].copy(), {
        "x_only": x.index[~x.index.isin(y.index)].tolist(),
        "y_only": y.index[~y.index.isin(x.index)].tolist(),
    }


def audit_frame(frame):
    """Summarize a candidate matrix without modifying it."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    numeric = frame.select_dtypes(include="number")
    values = numeric.to_numpy(dtype=float)
    return {
        "rows": len(frame), "columns": frame.shape[1],
        "unique_row_ids": bool(frame.index.is_unique),
        "unique_columns": bool(frame.columns.is_unique),
        "numeric_columns": numeric.shape[1],
        "missing_entries": int(frame.isna().sum().sum()),
        "infinite_numeric_entries": int(np.isinf(values).sum()),
        "row_id_preview": [str(v) for v in frame.index[:3]],
        "column_preview": [str(v) for v in frame.columns[:3]],
    }
