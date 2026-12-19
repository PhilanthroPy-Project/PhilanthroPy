"""
philanthropy.ingest._engagement_modes
=====================================
Count a long activity log by CASE alumni-engagement mode.

CASE's Alumni Engagement Metrics sort engagement into four modes. Their
2026 guidance document defines them as:

* philanthropic: "Financial support that is meaningful to the donor and
  supports the institution's mission and strategic goals."
* volunteer: "Formally defined and rewarding volunteer roles that are
  endorsed by and valued by the institution."
* experiential: "Meaningful experiences that inspire alumni, are valued by
  the institution, promote its mission, celebrate its achievements and
  strengthen its reputation."
* communication: "Interactive, meaningful and informative communication
  that supports the institution's mission, strategic goals and
  reputation."

CASE counts an alumnus once per mode if they engaged at any point during the
most recently completed fiscal year, hence ``window_years=1``. This function
counts activity rows per mode; it is not CASE's official reported metric
unless your ``mode_map`` follows CASE's inclusion lists exactly.

**Leakage.** ``as_of`` is required and rows after it are dropped before
anything is counted, as in :func:`activities_to_features`.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Union

import pandas as pd

from philanthropy.ingest._activities import _donor_id_index, _to_frame
from philanthropy.ingest._civicrm import (
    _normalise_contact_id,
    _resolve_reference_date,
    _to_datetime,
)

__all__ = ["engagement_mode_features"]

_MODES = ("philanthropic", "volunteer", "experiential", "communication")
_REQUIRED = ("contact_id", "activity_date", "activity_type")


def engagement_mode_features(
    activities: Union[Iterable[Mapping], pd.DataFrame],
    *,
    as_of: Union[str, pd.Timestamp],
    mode_map: Mapping[str, str],
    window_years: int = 1,
    donors: Optional[Union[pd.DataFrame, pd.Series, Iterable]] = None,
    unmapped: str = "raise",
) -> pd.DataFrame:
    """Count activity per CASE engagement mode, per donor.

    Parameters
    ----------
    activities : iterable of mapping, or DataFrame
        Same long format as :func:`activities_to_features`: ``contact_id``,
        ``activity_date`` and ``activity_type`` per row.
    as_of : str or datetime-like
        Required cutoff. Rows dated after it are dropped; a date-only value
        keeps that whole day.
    mode_map : mapping of str to str
        Activity type to one of ``"philanthropic"``, ``"volunteer"``,
        ``"experiential"``, ``"communication"``. Required, no default: schools
        name their activity types differently. Types are matched ignoring
        case and surrounding spaces.
    window_years : int, default=1
        Lookback from ``as_of`` in years (CASE counts the most recently
        completed fiscal year). A row exactly ``window_years`` before
        ``as_of`` is outside the window.
    donors : DataFrame, Series, or iterable, optional
        If given, the output has exactly these donors (a DataFrame's index),
        and a donor with no activity gets a row of zeros. Otherwise the
        output has every contact with a row at or before ``as_of``.
    unmapped : {"raise", "ignore"}, default="raise"
        What to do with an activity type missing from ``mode_map`` (among
        rows at or before ``as_of``): raise listing them, or drop those rows.

    Returns
    -------
    features : pandas.DataFrame
        Indexed by ``contact_id`` and sorted: ``philanthropic_count``,
        ``volunteer_count``, ``experiential_count``, ``communication_count``,
        ``n_modes_engaged`` (0 to 4) and ``engaged`` (bool, any mode).

    Raises
    ------
    KeyError
        If a required column is absent.
    ValueError
        If ``mode_map`` is empty or names a mode other than the four, if
        ``unmapped`` is invalid, or if unmapped types are found and
        ``unmapped="raise"``.

    Examples
    --------
    >>> rows = [
    ...     {"contact_id": "1", "activity_date": "2024-03-01", "activity_type": "gift"},
    ...     {"contact_id": "1", "activity_date": "2024-04-01", "activity_type": "rsvp"},
    ... ]
    >>> out = engagement_mode_features(
    ...     rows, as_of="2024-12-31",
    ...     mode_map={"gift": "philanthropic", "rsvp": "experiential"})
    >>> int(out.loc["1", "n_modes_engaged"])
    2
    """
    if unmapped not in ("raise", "ignore"):
        raise ValueError(f"unmapped must be 'raise' or 'ignore'; got {unmapped!r}.")
    if not mode_map:
        raise ValueError("mode_map is required and must not be empty.")
    bad = sorted({str(m) for m in mode_map.values() if m not in _MODES})
    if bad:
        raise ValueError(f"mode_map values must be one of {_MODES}; got {bad}.")
    mapping = {str(k).strip().casefold(): v for k, v in mode_map.items()}

    df = _to_frame(activities)
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing and not (df.empty and len(df.columns) == 0):
        raise KeyError(
            f"Activity log is missing {missing}. Every activity row needs "
            f"'contact_id', 'activity_date' and 'activity_type'."
        )

    cols = [f"{m}_count" for m in _MODES]
    if df.empty or missing:
        rows = pd.DataFrame(
            {"_id": pd.Series([], dtype="object"), "_ts": pd.Series([], dtype="datetime64[ns]"),
             "_type": pd.Series([], dtype="object")}
        )
        as_of_ts = pd.Timestamp(as_of)
        if as_of_ts.tzinfo is not None:
            as_of_ts = as_of_ts.tz_convert("UTC").tz_localize(None)
    else:
        rows = pd.DataFrame(
            {
                "_id": _normalise_contact_id(df["contact_id"]).str.strip(),
                "_ts": _to_datetime(df["activity_date"]),
                "_type": df["activity_type"].astype("string").str.strip().str.casefold(),
            }
        )
        as_of_ts = _resolve_reference_date(as_of, rows["_ts"])
        if as_of_ts == as_of_ts.normalize():
            rows["_ts"] = rows["_ts"].dt.normalize()
        rows = rows[
            rows["_id"].notna() & (rows["_id"].str.len() > 0)
            & rows["_ts"].notna() & rows["_type"].notna() & (rows["_type"].str.len() > 0)
        ]
        rows = rows[rows["_ts"] <= as_of_ts]

    unknown = sorted(set(rows["_type"]) - set(mapping))
    if unknown and unmapped == "raise":
        raise ValueError(
            f"Activity types missing from mode_map: {unknown}. Map each to a "
            f"CASE mode, or pass unmapped='ignore' to drop them."
        )

    index = (
        pd.Index(sorted(set(_donor_id_index(donors))), name="contact_id")
        if donors is not None
        else pd.Index(sorted(rows["_id"].unique()), name="contact_id")
    )

    rows = rows[rows["_type"].isin(mapping)]
    rows = rows[rows["_ts"] > as_of_ts - pd.DateOffset(years=window_years)]
    rows = rows.assign(_mode=rows["_type"].map(mapping))
    counts = (
        rows.groupby(["_id", "_mode"]).size().unstack(fill_value=0)
        .reindex(index=index, columns=list(_MODES), fill_value=0)
        .fillna(0).astype("int64")
    )
    counts.columns = cols
    counts["n_modes_engaged"] = (counts[cols] > 0).sum(axis=1).astype("int64")
    counts["engaged"] = counts["n_modes_engaged"] > 0
    return counts
