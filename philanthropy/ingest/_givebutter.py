"""
philanthropy.ingest._givebutter
==============================
Bridge from a Givebutter transactions export to a PhilanthroPy donor-level
feature table.

Givebutter's "All Transactions" export has one row per transaction, with a
``Status Friendly`` of ``succeeded``, ``authorized``, ``canceled`` or
``failed``. Only ``succeeded`` is money received: ``authorized`` is a hold not
yet captured, and the other two never paid. This bridge normalises the
export's labels onto the canonical ``contact_id`` / ``receive_date`` /
``total_amount`` columns, keeps ``succeeded`` rows by default, and delegates
the donor roll-up to the shared CiviCRM aggregator.

Donor identity: ``Contact ID`` is Givebutter's id for the donor's contact
record and is used when present. A row with no ``Contact ID`` falls back to
its ``Email`` (or ``Contact Email``), stripped and lower-cased. One person who
gives under two emails and has no contact id therefore counts as two donors.

Amount: ``Amount`` is the gift the donor chose to make. The export also has
``Fee`` and ``Donated`` (the amount after fees); ``Donated`` is not read,
because the donor gave the gross amount. ``Amount`` has been read as the gross
figure from the column descriptions in the help article, which does not use
the words "gross" or "net".

Use the "All Transactions" export. "All Transactions with Item Breakdown" adds
``Item`` columns and is meant for line-level work; it is not expected to roll
up one row per transaction.

Refunds: the only refund column the export documents is ``Refund Date
(UTC)``; the help article does not say how a refunded transaction's status or
amount appears. Refunds are therefore not subtracted here. Check a refunded
row in your own export before relying on totals.

The help article names ``Transaction Date (UTC)`` as the date column. The REST
API's names (``contact_id``, ``email``, ``amount``, ``transacted_at``,
``status``) are accepted too, so rows pulled from the API load as is.

Sources:

Givebutter Help Center, *Export transactions to CSV* (the column list,
``Status Friendly`` values, ``Fee`` / ``Donated`` definitions):
https://help.givebutter.com/en/articles/2219206-export-transactions-to-csv

Givebutter API reference, *List all transactions* (``contact_id``, ``email``,
``amount``, ``fee``, ``donated``, ``status``, ``transacted_at``; ``status`` is
a plain string with no enumerated values there):
https://docs.givebutter.com/api-reference/transactions/list-all-transactions
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from ._civicrm import (
    _empty_feature_frame,
    civicrm_contributions_to_features,
    read_civicrm_contributions,
)
from ._presets import GIVEBUTTER, _received_rows

__all__ = [
    "DEFAULT_INCLUDED_GIVEBUTTER_STATUSES",
    "givebutter_transactions_to_features",
    "read_givebutter_transactions",
]


#: Statuses kept by default: ``succeeded``, the one ``Status Friendly`` value
#: that is money received. ``authorized`` (not yet captured), ``canceled`` and
#: ``failed`` are dropped. Matching ignores case, spacing and punctuation, and a
#: row with a blank status is kept.
DEFAULT_INCLUDED_GIVEBUTTER_STATUSES = ("succeeded",)


def givebutter_transactions_to_features(
    transactions: Iterable[Mapping] | pd.DataFrame,
    *,
    reference_date: str | pd.Timestamp | None = None,
    include_statuses: Sequence[str] | None = DEFAULT_INCLUDED_GIVEBUTTER_STATUSES,
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Aggregate a Givebutter transactions export into donor-level features.

    Parameters
    ----------
    transactions : iterable of mapping, or DataFrame
        Givebutter transaction rows, from the "All Transactions" export or the
        API. A donor id (``Contact ID``, or ``Email`` as a fallback), a date
        (``Transaction Date (UTC)`` or ``transacted_at``) and ``Amount`` are
        required. ``Status Friendly`` (or ``status``) is used when present.
    reference_date : str or datetime-like, optional
        Anchor for recency features. If ``None``, the latest surviving
        gift date in the batch is used.
    include_statuses : sequence of str or None, default \
DEFAULT_INCLUDED_GIVEBUTTER_STATUSES
        Statuses to keep, matched ignoring case, spacing and punctuation. The
        default keeps ``succeeded`` (and rows with a blank status). ``None`` or an
        empty sequence keeps every row.
    dayfirst : bool, default=False
        Read slash-separated dates day-first, so ``03/01/2025`` is 3 January
        (UK, Irish, Australian and most non-US exports). ISO dates such as
        ``2025-01-03`` are unaffected. See :func:`civicrm_contributions_to_features`.

    Returns
    -------
    features : pandas.DataFrame
        One row per donor, indexed by ``contact_id``, with the columns of
        :func:`civicrm_contributions_to_features`. An empty input, or one
        whose rows are all excluded, returns an empty frame with the same
        columns and dtypes.

    Raises
    ------
    KeyError
        If the donor id, date or amount field is missing.

    Warns
    -----
    UserWarning
        If ``include_statuses`` is set but the export has no
        ``Status Friendly`` column, so the rows cannot be told apart.

    Examples
    --------
    >>> rows = [
    ...     {"Contact ID": "7", "Transaction Date (UTC)": "2025-01-10",
    ...      "Amount": "50.00", "Status Friendly": "succeeded"},
    ...     {"Contact ID": "7", "Transaction Date (UTC)": "2025-02-10",
    ...      "Amount": "50.00", "Status Friendly": "failed"},
    ... ]
    >>> feats = givebutter_transactions_to_features(rows)
    >>> float(feats.loc["7", "total_gift_amount"])  # the failed charge is excluded
    50.0
    """
    df = _givebutter_received_rows(
        transactions, include_statuses=include_statuses
    )
    if df.empty:
        return _empty_feature_frame()
    return civicrm_contributions_to_features(
        df, reference_date=reference_date, statuses=None, dayfirst=dayfirst
    )


def read_givebutter_transactions(path: str | Path) -> pd.DataFrame:
    """Read a Givebutter transactions export CSV(s) into one frame.

    Reading is delegated to
    :func:`~philanthropy.ingest.read_civicrm_contributions`; the header
    aliases and the row filter are applied in
    :func:`givebutter_transactions_to_features`.

    Parameters
    ----------
    path : str or pathlib.Path
        An export CSV, or a directory of them (walked recursively and
        concatenated).

    Returns
    -------
    gifts : pandas.DataFrame
        The export rows as text, headers lower-cased and underscored. A
        directory holding no CSV returns an empty frame.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    return read_civicrm_contributions(path)


def _givebutter_received_rows(
    transactions: Iterable[Mapping] | pd.DataFrame,
    include_statuses: Sequence[str] | None = DEFAULT_INCLUDED_GIVEBUTTER_STATUSES,
) -> pd.DataFrame:
    """Normalise a Givebutter transactions export rows and keep only the rows recording
    money received, the rows :func:`givebutter_transactions_to_features` counts.

    Shared with :func:`~philanthropy.ingest.read_gift_rows` so both count the
    same gifts.
    """
    return _received_rows(GIVEBUTTER, transactions, include_statuses)
