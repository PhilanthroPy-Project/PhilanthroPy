"""
philanthropy.ingest._virtuous
============================
Bridge from a Virtuous CRM+ gift export to a PhilanthroPy donor-level feature
table.

Virtuous does not store a pledge or a recurring-gift schedule as a gift. A
pledge is its own resource and each payment toward it becomes a ``Gift``
carrying the pledge's id (``pledgeTransactionId``); a recurring schedule is
likewise its own resource, and each successful payment becomes a ``Gift``
carrying ``recurringGiftTransactionId``. A failed recurring payment is not
submitted as a gift. So, unlike Raiser's Edge or NPSP, a gift export holds no
commitment rows to double-count, and every row is money received.

What the gift table does carry is reversals. A refund or correction is
recorded by a separate reversing transaction that negates the original gift
(the original stays on the record for audit), and Virtuous support names
``Reversing Transaction`` as a gift type. That row is dropped by default (see
:data:`DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES` for the trade-off).

Field names come from two documented places. The CRM+ API names ``contactId``,
``giftDate``, ``amount`` and ``giftType``, so a gift list pulled from the API
loads as is. The analytics warehouse ``GIFTS`` table names ``CONTACT_KEY``,
``GIFT_DATE_UTC``, ``AMOUNT`` and ``GIFT_TYPE``, accepted as aliases. Virtuous
publishes no column list for its in-app gift export, so no export label is
asserted here beyond those names; a column under any other name can be renamed
first with :func:`~philanthropy.ingest.map_columns`. In the warehouse table
``GIFT_TYPE`` is a numeric code (decoded through ``TYPE_REFERENCES``), so
decode it to its label before filtering on it.

Sources:

Virtuous developer docs, *Gifts* (Gift fields, gift types, pledge and
recurring payments, reversing transactions):
https://docs.virtuous.org/crm/concepts/gifts

Virtuous developer docs, *Create reversing transaction*:
https://docs.virtuous.org/api-reference/gift/create-reversing-transaction

Virtuous developer docs, Analytics reference, *GIFTS* table:
https://docs.virtuous.org/analytics/reference/gifts

Virtuous Support Center, article 13774313012493 (names ``Reversing
Transaction`` as a Gift Type; read from a search snippet, the page itself
refused an automated fetch):
https://support.virtuous.org/hc/en-us/articles/13774313012493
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
from ._presets import VIRTUOUS, _received_rows

__all__ = [
    "DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES",
    "virtuous_gifts_to_features",
    "read_virtuous_gifts",
]


#: Gift types excluded from the roll-up by default: ``Reversing Transaction``,
#: the offsetting row Virtuous writes to negate a refunded or mistaken gift.
#: The original gift stays in the export, so dropping the reversal keeps a
#: refunded gift counted; keeping it (pass ``()``) nets the amounts instead but
#: counts the reversal as a gift. Matching ignores case, spacing and
#: punctuation. The other documented gift types (``Cash``, ``EFT``, ``Credit``,
#: ``Stock``, ``NonCash``, ``Other``) are money or goods received and are kept.
DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES = ("Reversing Transaction",)


def virtuous_gifts_to_features(
    gifts: Iterable[Mapping] | pd.DataFrame,
    *,
    reference_date: str | pd.Timestamp | None = None,
    exclude_gift_types: Sequence[str] | None = DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES,
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Aggregate a Virtuous gift export into donor-level features.

    Parameters
    ----------
    gifts : iterable of mapping, or DataFrame
        Virtuous gift rows, from the CRM+ API or a warehouse export. The contact
        id (``contactId`` or ``CONTACT_KEY``), gift date (``giftDate`` or
        ``GIFT_DATE_UTC``) and amount (``amount`` or ``AMOUNT``) are required.
        ``giftType`` is used when present.
    reference_date : str or datetime-like, optional
        Anchor for recency features. If ``None``, the latest surviving
        gift date in the batch is used.
    exclude_gift_types : sequence of str or None, default \
DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES
        Gift types to drop before aggregation, matched ignoring case, spacing and
        punctuation. The default drops ``Reversing Transaction``. ``None`` or an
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
        If ``exclude_gift_types`` is set but the export has no
        ``Gift Type`` column, so the rows cannot be told apart.

    Examples
    --------
    >>> rows = [
    ...     {"contactId": "88", "giftDate": "2025-01-10",
    ...      "amount": "100.00", "giftType": "Cash"},
    ...     {"contactId": "88", "giftDate": "2025-02-10",
    ...      "amount": "-100.00", "giftType": "Reversing Transaction"},
    ... ]
    >>> feats = virtuous_gifts_to_features(rows)
    >>> float(feats.loc["88", "total_gift_amount"])  # the reversal is excluded
    100.0
    """
    df = _virtuous_received_rows(
        gifts, exclude_gift_types=exclude_gift_types
    )
    if df.empty:
        return _empty_feature_frame()
    return civicrm_contributions_to_features(
        df, reference_date=reference_date, statuses=None, dayfirst=dayfirst
    )


def read_virtuous_gifts(path: str | Path) -> pd.DataFrame:
    """Read a Virtuous gift export CSV(s) into one frame.

    Reading is delegated to
    :func:`~philanthropy.ingest.read_civicrm_contributions`; the header
    aliases and the row filter are applied in
    :func:`virtuous_gifts_to_features`.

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


def _virtuous_received_rows(
    gifts: Iterable[Mapping] | pd.DataFrame,
    exclude_gift_types: Sequence[str] | None = DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES,
) -> pd.DataFrame:
    """Normalise a Virtuous gift export rows and keep only the rows recording
    money received, the rows :func:`virtuous_gifts_to_features` counts.

    Shared with :func:`~philanthropy.ingest.read_gift_rows` so both count the
    same gifts.
    """
    return _received_rows(VIRTUOUS, gifts, exclude_gift_types)
