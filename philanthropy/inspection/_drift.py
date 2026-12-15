"""
philanthropy.inspection._drift
==============================
Column-by-column comparison of two datasets,
the new one and the training one,
to detect drift in the new dataset.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

_REPORT_COLUMNS = ["feature",
                    "present",
                    "missing_rate_train", "missing_rate_new",
                    "out_of_range_rate",
                    "new_categories"]


def compare_to_training(X_train: Any, X_new: Any) -> pd.DataFrame:
    """Report which columns of new data have shifted since training.

    Run this before re-scoring a new export with a model fitted on older
    data. Each column of ``X_new`` is compared with the same column of
    ``X_train`` and the report shows new missing values, values outside the
    training range, and categories the model never saw. It only reports:
    it never raises on a shifted or missing column and never changes an
    estimator.

    Parameters
    ----------
    X_train : array-like or pandas.DataFrame of shape (n_train, n_features)
        The features the model was fitted on.
    X_new : array-like or pandas.DataFrame of shape (n_new, n_features)
        The features about to be scored.

    Returns
    -------
    pandas.DataFrame
        One row per column, training columns first, then any column found
        only in ``X_new``, in the order they appear. Columns:

        - ``feature``: the column name (or position, see Notes).
        - ``present``: ``"both"``, ``"train only"`` or ``"new only"``.
        - ``missing_rate_train``, ``missing_rate_new``: share of missing
          values in each input; ``NaN`` on the side the column is absent.
        - ``out_of_range_rate``: numeric columns only. Share of the rows
          of ``X_new`` below the training 1st percentile or above the 99th.
          A value that cannot be read as a number counts as out of range;
          a missing value does not. ``NaN`` for non-numeric columns, when
          the training column is all missing, and when ``X_new`` is empty.
        - ``new_categories``: non-numeric columns only (including boolean,
          excluding dates). Values in ``X_new`` never seen in ``X_train``,
          missing values excluded; ``None`` for numeric and date columns.

    Raises
    ------
    ValueError
        If both inputs are DataFrames and either has duplicate column
        names. This is the only case in which the function raises.

    Notes
    -----
    When both inputs are DataFrames, columns are matched by name. Otherwise
    (an array on either side, or two arrays) columns are matched by
    position and labelled ``0, 1, 2, ...``, and a DataFrame's names are
    ignored. If the widths differ, the extra columns are reported as
    ``"train only"`` or ``"new only"``.

    About 2% of an unchanged sample falls outside the 1st to 99th
    percentile by construction, so an ``out_of_range_rate`` near 0.02 is
    normal; a much larger value means the column has shifted.

    Date and time columns (``datetime64``, with or without a time zone)
    are skipped: only their missing rates are reported. A new export
    usually carries later dates, so comparing them as categories or as a
    range would flag almost every row.

    Examples
    --------
    >>> import pandas as pd
    >>> from philanthropy.inspection import compare_to_training
    >>> X_train = pd.DataFrame({"gift": [10.0, 20.0, 30.0, 40.0],
    ...                         "region": ["N", "S", "N", "S"]})
    >>> X_new = pd.DataFrame({"gift": [15.0, 500.0, None, 25.0],
    ...                       "region": ["N", "W", "S", "N"]})
    >>> report = compare_to_training(X_train, X_new)
    >>> float(report.loc[0, "out_of_range_rate"])
    0.25
    >>> report.loc[1, "new_categories"]
    ['W']
    """
    both_named = hasattr(X_train, "columns") and hasattr(X_new, "columns")

    train = _as_frame(X_train, keep_names=both_named)
    new = _as_frame(X_new, keep_names=both_named)

    for label, frame in (("X_train", train), ("X_new", new)):
        duplicated = frame.columns[frame.columns.duplicated()].unique().tolist()
        if duplicated:
            raise ValueError(
                f"{label} has duplicate column names: {duplicated}. "
                "Rename them so each column can be matched by name."
            )

    names = list(train.columns)
    names = names + [c for c in new.columns if c not in train.columns]

    rows = []

    for name in names:
        in_train = name in train.columns
        in_new = name in new.columns

        if in_train and in_new:
            present = "both"
        elif in_train:
            present = "train only"
        else:
            present = "new only"

        row: Dict[str, Any] = {
            "feature": name,
            "present": present,
            "missing_rate_train": train[name].isna().mean() if in_train else np.nan,
            "missing_rate_new": new[name].isna().mean() if in_new else np.nan,
            "out_of_range_rate": np.nan,
            "new_categories": None
        }

        if in_train and in_new:
            if _is_datetime(train[name]) or _is_datetime(new[name]):
                pass  # dates are skipped, see Notes
            elif _is_numeric(train[name]):
                row["out_of_range_rate"] = _out_of_range_rate(train[name], new[name])
            else:
                row["new_categories"] = _new_categories(train[name], new[name])

        rows.append(row)

    return pd.DataFrame(rows, columns=_REPORT_COLUMNS)


def _is_numeric(col: pd.Series) -> bool:
    """Return True for numeric, non-boolean columns. Booleans are compared as categories."""
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def _is_datetime(col: pd.Series) -> bool:
    """Return True for date columns, with or without a time zone."""
    return pd.api.types.is_datetime64_any_dtype(col)


def _new_categories(old: pd.Series, new: pd.Series) -> List[Any]:
    """Values of ``new`` not seen in ``old``, in order of appearance."""
    seen = set(old.dropna().unique())
    return [v for v in new.dropna().unique().tolist() if v not in seen]


def _out_of_range_rate(old: pd.Series, new: pd.Series) -> float:
    """Return the fraction of values in ``new`` that are outside the range of ``old``."""

    old_range = old.quantile([0.01, 0.99])
    old_low = old_range.iloc[0]
    old_high = old_range.iloc[1]

    if pd.isna(old_low) or pd.isna(old_high):
        return np.nan

    values = pd.to_numeric(new, errors='coerce').astype(float)
    uncomparable = values.isna() & new.notna()
    outside = (values < old_low) | (values > old_high) | uncomparable
    return float(outside.mean())


def _as_frame(X: Any, keep_names: bool) -> pd.DataFrame:
    """Return ``X`` as a DataFrame, with positional labels unless kept."""
    if hasattr(X, "columns"):
        frame = pd.DataFrame(X)
        if not keep_names:
            frame = frame.set_axis(range(frame.shape[1]), axis=1)
        return frame
    else:
        arr = np.asarray(X)
        # Making sure that a 1D array is treated as a single column
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return pd.DataFrame(arr).infer_objects()
