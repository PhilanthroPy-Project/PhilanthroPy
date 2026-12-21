"""
philanthropy.ingest._civicrm
============================
Bridge from a CiviCRM contribution export to a PhilanthroPy donor-level
feature table.

`CiviCRM <https://civicrm.org>`_ is the CRM most small and mid-sized nonprofits
actually run, and ``civicrm_contribution`` is where their giving history lives.
It surfaces that table two ways and they disagree on spelling: a CSV export
carries human labels (``Contact ID``, ``Total Amount``, ``Contribution Date``),
while APIv4 returns the underlying DB columns (``contact_id``, ``total_amount``,
``receive_date``).  Both are accepted here (headers are normalised to the APIv4
name), so a hand-run export and a scripted API pull take the same code path.

:func:`read_civicrm_contributions` loads the CSV(s);
:func:`civicrm_contributions_to_features` aggregates the gift log into the
one-row-per-donor frame the estimators consume.

Two things a bare ``pd.read_csv`` gets wrong, and this bridge does not:

* **Test-mode rows are real rows in the export.** CiviCRM writes payment-processor
  test transactions to the same table (``is_test`` / ``Test Mode``).  Summing
  them inflates lifetime giving with money nobody gave, so they are always
  dropped.
* **A contribution is not a payment.** ``contribution_status`` separates
  ``Completed`` from ``Pending``, ``Failed``, ``Refunded``, ``Cancelled`` and
  ``Chargeback``.  Only ``Completed`` is counted by default.

The aggregation is leakage-safe in the same spirit as the transformers: the
recency reference point is either supplied explicitly or fixed to the latest
gift in the batch, never a moving "now".
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence, Union

import pandas as pd

__all__ = ["civicrm_contributions_to_features", "read_civicrm_contributions"]

DAYS_PER_YEAR = 365.25

# Columns without which there is no gift log to aggregate.
_REQUIRED = ("contact_id", "receive_date", "total_amount")

_NON_ALNUM = re.compile(r"[^0-9a-z]+")

# Header normalisation (lower-case, non-alphanumerics to "_") already collapses
# most of the export-label vs. APIv4-name gap: "Total Amount" -> total_amount,
# "Contact ID" -> contact_id.  This maps the handful that still disagree onto
# the APIv4 name, which is the canonical spelling in this module.
_HEADER_ALIASES = {
    "contribution_id": "id",
    "contribution_date": "receive_date",  # the schema title for receive_date
    "date_received": "receive_date",
    "received_date": "receive_date",
    "amount": "total_amount",
    "contribution_amount": "total_amount",
    "contribution_source": "source",
    "test_mode": "is_test",
    "primary_email": "email",
    "email_address": "email",
    # APIv4 pseudo-fields: `Contribution.get` returns the numeric id under
    # `contribution_status_id` and the readable value under
    # `contribution_status_id:name` / `financial_type_id:label`.  Without these
    # two an API pull would silently arrive with no status column at all.
    "contribution_status_id_name": "contribution_status",
    "financial_type_id_label": "financial_type",
}

# Ordered (column, dtype) contract for the donor feature table.  Kept explicit
# so an empty export still yields a correctly-typed, downstream-safe frame.
_FEATURE_DTYPES: "dict[str, str]" = {
    "constituent_email": "object",
    "first_name": "object",
    "last_name": "object",
    "total_gift_amount": "float64",
    "gift_count": "int64",
    "largest_gift_amount": "float64",
    "first_gift_date": "datetime64[ns]",
    "last_gift_date": "datetime64[ns]",
    "years_active": "float64",
    "recency_days": "int64",
    "distinct_financial_types": "int64",
}

_TRUTHY = {"1", "true", "yes", "y", "t"}


def civicrm_contributions_to_features(
    contributions: Union[Iterable[Mapping], pd.DataFrame],
    *,
    reference_date: Optional[Union[str, pd.Timestamp]] = None,
    statuses: Optional[Sequence[str]] = ("Completed",),
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Aggregate a CiviCRM contribution log into donor-level features.

    Parameters
    ----------
    contributions : iterable of mapping, or DataFrame
        CiviCRM contribution rows. Accepts the output of
        :func:`read_civicrm_contributions`, an APIv4 ``Contribution.get``
        result, or a DataFrame of the same fields, under either the export
        labels or the APIv4 column names. ``contact_id``, ``receive_date`` and
        ``total_amount`` are required; ``id``, ``currency``,
        ``contribution_status``, ``financial_type``, ``is_test``, ``email``,
        ``first_name`` and ``last_name`` are used when present.
    reference_date : str or datetime-like, optional
        Anchor for the recency features (``years_active``, ``recency_days``).
        If ``None``, the latest ``receive_date`` in the batch is used; this
        keeps the aggregation reproducible and free of "now" leakage. Naive
        timestamps are interpreted as UTC.
    statuses : sequence of str or None, default=``("Completed",)``
        Contribution statuses to count, matched case-insensitively against
        ``contribution_status``. ``None`` disables the filter and counts every
        row, including ``Failed`` and ``Refunded`` ones. Test-mode rows are
        dropped either way.
    dayfirst : bool, default=False
        Read slash-separated dates day-first, so ``03/01/2025`` is 3 January
        (UK, Irish, Australian and most non-US exports). ISO dates such as
        ``2025-01-03`` are unaffected. With the default, a date whose first
        field is above 12 raises a warning that the file looks day-first; with
        ``dayfirst=True`` the warning flips to a second field above 12.

    Returns
    -------
    features : pandas.DataFrame
        One row per donor, indexed by ``contact_id``, with the columns declared
        in ``_FEATURE_DTYPES``. ``recency_days``, ``gift_count`` and
        ``total_gift_amount`` are the R, F and M of an RFM model. Rows are
        sorted by ``contact_id`` for determinism.

    Raises
    ------
    KeyError
        If ``contact_id``, ``receive_date`` or ``total_amount`` is absent. An
        export missing one of them cannot be aggregated at all, and failing
        here names the field instead of surfacing a bare column lookup later.

    Warns
    -----
    UserWarning
        If ``statuses`` was requested but the batch carries no
        ``contribution_status`` column: the filter silently counting refunded
        and failed gifts is exactly the error this bridge exists to prevent.
    UserWarning
        If the batch mixes currencies. ``total_gift_amount`` is a plain sum with
        no FX conversion, so a single-currency export is assumed.

    Examples
    --------
    >>> rows = [
    ...     {"Contact ID": "101", "Contribution Date": "2025-01-15",
    ...      "Total Amount": "250.00", "Contribution Status": "Completed"},
    ...     {"Contact ID": "101", "Contribution Date": "2025-06-01",
    ...      "Total Amount": "1,000.00", "Contribution Status": "Completed"},
    ...     {"Contact ID": "101", "Contribution Date": "2025-06-02",
    ...      "Total Amount": "99.00", "Contribution Status": "Failed"},
    ... ]
    >>> feats = civicrm_contributions_to_features(rows)
    >>> float(feats.loc["101", "total_gift_amount"])
    1250.0
    >>> int(feats.loc["101", "gift_count"])
    2
    """
    df = _normalise_headers(_to_frame(contributions))
    if df.empty:
        return _empty_feature_frame()

    _require_civicrm_columns(df)
    df = _civicrm_received_rows(df, statuses).copy()

    # total_gift_amount is a plain sum; CiviCRM carries a per-row `currency` but
    # the export has no FX rates, so a mixed-currency batch would add apples to
    # oranges. Warn rather than convert (rates aren't there) or crash.
    if "currency" in df.columns and df["currency"].dropna().nunique() > 1:
        warnings.warn(
            "CiviCRM contribution log mixes currencies "
            f"({sorted(df['currency'].dropna().unique())}); total_gift_amount is "
            "summed without FX conversion. Normalise to one currency first.",
            stacklevel=2,
        )

    df = _typed_gift_rows(df, dayfirst=dayfirst)
    if df.empty:
        return _empty_feature_frame()

    ref = _resolve_reference_date(reference_date, df["_ts"])

    grouped = df.groupby("_contact_id", sort=True)
    out = pd.DataFrame(index=grouped.size().index)
    # Optional identity fields: carried through when the export supplies them
    # (this is a donor-level table keyed by CRM id, not a de-identified feature
    # store). ``.first()`` skips nulls, so a donor whose name rode in on only
    # some rows still resolves. Absent column -> None.
    for out_col, src in (
        ("constituent_email", "email"),
        ("first_name", "first_name"),
        ("last_name", "last_name"),
    ):
        out[out_col] = grouped[src].first() if src in df.columns else None
    out["total_gift_amount"] = grouped["_amount"].sum()
    out["gift_count"] = grouped.size()
    out["largest_gift_amount"] = grouped["_amount"].max()
    out["first_gift_date"] = grouped["_ts"].min()
    out["last_gift_date"] = grouped["_ts"].max()
    out["years_active"] = (
        (ref - out["first_gift_date"]).dt.days / DAYS_PER_YEAR
    ).clip(lower=0.0)
    out["recency_days"] = (ref - out["last_gift_date"]).dt.days.clip(lower=0)

    # Financial Type is CiviCRM's gift classification (Donation, Member Dues,
    # Event Fee, ...); breadth across them is the CiviCRM analogue of the
    # UniSchema bridge's distinct_source_systems.
    type_col = next(
        (c for c in ("financial_type", "financial_type_id") if c in df.columns), None
    )
    out["distinct_financial_types"] = grouped[type_col].nunique() if type_col else 0

    out.index.name = "contact_id"
    return _coerce_schema(out)


def _require_civicrm_columns(df: pd.DataFrame) -> None:
    missing = [col for col in _REQUIRED if col not in df.columns]
    if missing:
        raise KeyError(
            f"CiviCRM contribution log is missing {missing}. Export the "
            f"'Contact ID', 'Contribution Date' and 'Total Amount' fields "
            f"(APIv4: contact_id, receive_date, total_amount); got "
            f"{sorted(df.columns)}."
        )


def _typed_gift_rows(df: pd.DataFrame, dayfirst: bool = False) -> pd.DataFrame:
    """Add the typed ``_contact_id`` / ``_ts`` / ``_amount`` columns to a
    received-rows frame and drop the rows they cannot place.

    Shared by :func:`civicrm_contributions_to_features` and
    :func:`~philanthropy.ingest.read_gift_rows`, so both count the same gifts.
    """
    df = df.copy()
    df["_contact_id"] = _normalise_contact_id(df["contact_id"]).str.strip()
    df["_ts"] = _to_datetime(df["receive_date"], dayfirst=dayfirst)
    df["_amount"] = _to_amount(df["total_amount"]).fillna(0.0)
    # A gift we cannot attribute to a donor, or place in time, contributes to no
    # feature; drop it rather than let a NaT poison a donor's recency.
    return df[
        df["_contact_id"].notna()
        & (df["_contact_id"].str.len() > 0)
        & df["_ts"].notna()
    ]


def _civicrm_received_rows(
    df: pd.DataFrame, statuses: Optional[Sequence[str]] = ("Completed",)
) -> pd.DataFrame:
    """Drop the rows of a normalised contribution log that are not money
    received: duplicate ids, test-mode rows, and statuses outside ``statuses``.

    Shared by :func:`civicrm_contributions_to_features` and the CLI's raw gift
    log, so both count the same gifts.
    """
    if "is_test" in df.columns:
        df = df[~_to_bool(df["is_test"])]

    if statuses is not None:
        if "contribution_status" in df.columns:
            wanted = {str(s).strip().casefold() for s in statuses}
            status = df["contribution_status"].astype("string").str.strip().str.casefold()
            df = df[status.isin(wanted)]
        else:
            warnings.warn(
                f"CiviCRM contribution log has no contribution_status column, so "
                f"statuses={tuple(statuses)!r} could not be applied: Pending, "
                f"Failed, Refunded and Cancelled gifts (if any) are counted in "
                f"total_gift_amount. Add the 'Contribution Status' field to the "
                f"export, or pass statuses=None to accept every row.",
                stacklevel=3,
            )

    # Two rows sharing a CiviCRM contribution id are the same contribution;
    # concatenating overlapping monthly exports is how that happens. Collapse
    # only rows with a real id: pandas' duplicated() treats NaN == NaN, which
    # would drop every id-less gift once any row carries one. This runs after
    # the filters, so a Pending copy of a contribution that a later export
    # shows as Completed cannot knock out the Completed row.
    if "id" in df.columns:
        df = df[~(df["id"].notna() & df.duplicated(subset="id"))]
    return df


def read_civicrm_contributions(path: Union[str, Path]) -> pd.DataFrame:
    """Read CiviCRM contribution export CSV(s) into one normalised frame.

    Accepts either a single ``.csv`` file or a directory, which is walked
    **recursively** and whose ``*.csv`` files are concatenated in sorted
    relative-path order, the shape you get from keeping a folder of monthly
    exports. The ``.csv`` suffix is matched in any case (``JAN.CSV``), and
    an empty file in a directory is skipped. Symlinks are not followed.

    Every column is read as text and the headers are normalised to the APIv4
    spelling, so ``"Total Amount"``, ``"Contact ID"`` and ``"Contribution Date"``
    arrive as ``total_amount``, ``contact_id`` and ``receive_date``. Nothing else
    is done to the rows: **test-mode and non-``Completed`` contributions are
    still present**, and it is
    :func:`civicrm_contributions_to_features` that drops them and types the
    values. Reading is deliberately lossless so the raw export stays inspectable.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file, or a directory of them.

    Returns
    -------
    contributions : pandas.DataFrame
        The export as written, with normalised column names and text values.
        A directory holding no CSV, or a single empty file, returns an empty
        frame.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist. Without this an absent directory falls
        through to the single-file branch and surfaces as an opaque OSError.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No such file or directory: {p}")
    if p.is_dir():
        files = [
            f
            for f in p.rglob("*")
            # Skip symlinks: one inside the export folder pointing outside it
            # must not be followed and read (path-traversal hardening).
            if f.suffix.lower() == ".csv" and f.is_file() and not f.is_symlink()
        ]
        # Sort by relative path so ordering is deterministic across platforms.
        frames = [
            _read_csv(f) for f in sorted(files, key=lambda f: f.relative_to(p).as_posix())
        ]
        frames = [f for f in frames if not (f.empty and f.columns.empty)]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)
    return _read_csv(p)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #
def _read_csv(path: Path) -> pd.DataFrame:
    # utf-8-sig: CiviCRM writes UTF-8, but an export round-tripped through Excel
    # comes back with a BOM that would otherwise ride along inside the first
    # header. dtype=str keeps a numeric-looking Contact ID from becoming an int
    # in one file and a float in another once a blank appears. Only a blank
    # cell is missing: pandas' default NA strings would turn a Contact ID
    # "NA" or a last name "Null" into NaN. A file that is not UTF-8 is most
    # often a Windows Excel save, so cp1252 is the fallback.
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, encoding="cp1252", keep_default_na=False, na_values=[""])
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    return _normalise_headers(df)


def _to_frame(contributions: Union[Iterable[Mapping], pd.DataFrame]) -> pd.DataFrame:
    if isinstance(contributions, pd.DataFrame):
        return contributions
    return pd.DataFrame(list(contributions))


def _canonical(header: str) -> str:
    key = _NON_ALNUM.sub("_", str(header).strip().lower()).strip("_")
    return _HEADER_ALIASES.get(key, key)


def _normalise_headers(
    df: pd.DataFrame, canonical: Callable[[str], str] = _canonical
) -> pd.DataFrame:
    if df.empty and df.columns.empty:
        return df
    out = df.rename(columns={c: canonical(c) for c in df.columns})
    # A wide export can carry the same field twice ("Amount" and "Total
    # Amount"), which would collapse to two identically named columns and make
    # df["total_amount"] a DataFrame. Keep the first.
    return out.loc[:, ~out.columns.duplicated()]


def _to_amount(series: pd.Series) -> pd.Series:
    """Coerce a CiviCRM amount column to float.

    ponytail: strips grouping separators and currency symbols so an
    Excel-formatted ``"$1,250.00"`` parses. That assumes ``.`` is the decimal
    point; a site exporting ``1.250,00`` needs normalising upstream.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    # Plain numbers, scientific notation ("1.5E+03") included, parse as they
    # are; stripping characters first would read "1e3" as 13.
    direct = pd.to_numeric(text, errors="coerce")
    # Accounting notation wraps a negative in parens, anywhere around a
    # currency symbol ("($50.00)", "$ (50.00)"), and some ledgers write a
    # trailing minus ("50.00-"); turn both into a leading minus sign before
    # stripping everything else, or they read as a plain positive.
    # Only parens that wrap the number itself count: "50.00 (USD)" is not a
    # negative.
    text = text.str.replace(
        r"^([^()]*?)\(\s*([$€£¥]?\s*[\d,.]+\s*)\)([^()]*)$", r"-\1\2\3", regex=True
    )
    text = text.str.replace(r"^(.*)-$", r"-\1", regex=True)
    cleaned = text.str.replace(r"[^\d.\-]", "", regex=True)
    return direct.fillna(pd.to_numeric(cleaned, errors="coerce"))


def _to_datetime(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Parse CiviCRM dates to tz-naive UTC (matches the datasets' naive dates).

    ponytail: CiviCRM stores ``receive_date`` as ``YYYY-MM-DD HH:MM:SS``, but a
    CSV export writes it in the site's configured date format, so a real export
    can carry ``03/01/2025``. ``format="mixed"`` parses both rather than
    rejecting one; it also resolves that example as *March 1* under pandas'
    ``dayfirst=False`` default. A site configured ``dd/mm/yyyy`` should pass an
    already-parsed datetime column; a slash date whose first field is above
    12 (``13/01/2025``) shows the file is day-first and raises a warning,
    because the other rows of that file are then read the wrong way round.

    ``dayfirst=True`` reads slash dates day-first (``03/01/2025`` is 3
    January) and flips the warning: it fires when a *second* field is above
    12, which shows the file is month-first after all.

    A numeric column (dates stored as numbers) is read as ``YYYYMMDD``;
    any other number raises rather than being guessed at as epoch
    nanoseconds or an Excel serial.
    """
    if pd.api.types.is_numeric_dtype(series):
        num = pd.to_numeric(series, errors="coerce")
        known = num.dropna()
        if not ((known % 1 == 0) & (known >= 10_000_000) & (known < 100_000_000)).all():
            raise ValueError(
                "A date column holds numbers that are not 8-digit YYYYMMDD "
                "dates (e.g. 20250115); export dates as text, or convert Excel "
                "serial / epoch numbers to datetimes before passing them in."
            )
        return pd.to_datetime(num.astype("Int64").astype("string"), format="%Y%m%d", errors="coerce")
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        # Which field of a slash date would be the month under the chosen
        # reading? A value above 12 there proves the file is the other way round.
        field = 2 if dayfirst else 1
        probe = series.astype("string").str.extract(
            r"^\s*(\d{1,2})/(\d{1,2})/", expand=True
        )[field - 1]
        if (pd.to_numeric(probe, errors="coerce") > 12).any():
            other = "month-first" if dayfirst else "day-first"
            this = "day-first" if dayfirst else "month-first"
            example = "01/13/2025" if dayfirst else "13/01/2025"
            warnings.warn(
                f"Some slash-separated dates have a {'second' if dayfirst else 'first'} "
                f"field above 12 (e.g. {example}), so the file looks {other}, but "
                f"dates are read {this}. "
                + (
                    "Drop dayfirst=True for this file."
                    if dayfirst
                    else "Pass dayfirst=True (--dayfirst on the CLI) to read them day-first."
                ),
                stacklevel=2,
            )
    if dayfirst and (
        pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    ):
        # Some pandas versions read 2025-01-03 as March 1 under dayfirst=True;
        # a year-first date is unambiguous, so parse those rows month-first.
        iso = series.astype("string").str.match(r"^\s*\d{4}-").fillna(False).astype(bool)
        ts = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
        for mask, first in ((iso, False), (~iso, True)):
            if mask.any():
                ts[mask] = pd.to_datetime(
                    series[mask], format="mixed", dayfirst=first, errors="coerce", utc=True
                )
        return ts.dt.tz_localize(None)
    ts = pd.to_datetime(series, format="mixed", dayfirst=dayfirst, errors="coerce", utc=True)
    return ts.dt.tz_localize(None)


def _normalise_contact_id(series: pd.Series) -> pd.Series:
    """Coerce a contact_id column to string, without a spurious ".0".

    ``pd.read_csv`` reads an id column as float64 the moment any cell in it
    is blank (NaN forces the whole column off int64), so "123" round-trips as
    123.0 and, left to plain ``.astype("string")``, becomes the string
    "123.0" -- which then fails to join against the same donor's "123" from
    a column that never had a blank. Format an integral float back to its
    bare digits first; a genuinely fractional id (not a real CRM id, but not
    this function's problem either) is left alone.
    """
    if not pd.api.types.is_float_dtype(series):
        return series.astype("string")
    as_int_str = series.map(
        lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else v
    )
    return as_int_str.astype("string")


def _to_bool(series: pd.Series) -> pd.Series:
    """CiviCRM writes is_test as 1/0 over APIv4 and as text in a CSV export."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series.fillna(0).astype(bool)
    return series.astype("string").str.strip().str.casefold().isin(_TRUTHY)


def _resolve_reference_date(
    reference_date: Optional[Union[str, pd.Timestamp]],
    timestamps: pd.Series,
) -> pd.Timestamp:
    if reference_date is None or pd.isna(reference_date):
        return timestamps.max()
    ref = pd.to_datetime(reference_date, utc=True)
    return ref.tz_localize(None)


def _empty_feature_frame() -> pd.DataFrame:
    out = pd.DataFrame({col: pd.Series(dtype=dt) for col, dt in _FEATURE_DTYPES.items()})
    out.index = pd.Index([], name="contact_id", dtype="object")
    return out


def _coerce_schema(out: pd.DataFrame) -> pd.DataFrame:
    return out[list(_FEATURE_DTYPES)].astype(_FEATURE_DTYPES)
