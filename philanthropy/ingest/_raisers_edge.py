"""
philanthropy.ingest._raisers_edge
=================================
Bridge from a Blackbaud Raiser's Edge gift export to a PhilanthroPy
donor-level feature table.

`The Raiser's Edge <https://www.blackbaud.com>`_ is the CRM most academic
medical centres and large nonprofits run their advancement shop on, and a gift
export out of it is the file a prospect researcher actually has to hand.  Like
CiviCRM it surfaces the same table under more than one spelling: the desktop
Export module writes human labels (``Constituent ID``, ``Gift Date``, ``Gift
Amount``, ``Gift Type``), the underlying database columns are terser
(``CONSTIT_ID``, ``DTE``, ``TYPE``), and the RE NXT SKY API returns
``constituent_id`` / ``date`` / ``amount`` / ``type``.  All three are accepted
here and normalised onto the canonical ``contact_id`` / ``receive_date`` /
``total_amount`` names.

:func:`read_raisers_edge_gifts` loads the CSV(s);
:func:`raisers_edge_gifts_to_features` drops the commitment rows and hands the
remaining payments to :func:`~philanthropy.ingest.civicrm_contributions_to_features`,
which already knows how to roll a gift log up into the one-row-per-donor frame
the estimators consume.

**The trap this exists to prevent is commitment versus payment.** In Raiser's
Edge a pledge and the money paid against it are *separate gift records*.  The
Gift Records Guide is explicit: "When you receive a pledge payment from the
constituent, you must create a separate gift record for the pledge payment and
apply the payment toward the pledge to reduce the balance."  A ``Pledge`` row's
``Pledge amt`` is "the total amount the constituent agreed to give", so summing
gift amounts naively counts every pledged dollar twice, once as the promise and
again as each payment.  A ``Recurring Gift`` row is worse: it is a template, and
its ``Amount`` is "the amount the constituent wants to pay at a recurring
interval", not a sum ever received.  Both are excluded by default; the payment
rows they generate (``Pay-Cash``, ``PledgePayment``, ``RecurringGiftPayment``,
``MG Pay-Cash``, ...) are kept, because those are the money.

Raiser's Edge exports are user-configured, so the excluded set is a documented
default parameter rather than a constant: see
:data:`DEFAULT_EXCLUDED_GIFT_TYPES`.

Sources: Blackbaud, *The Raiser's Edge Gift Records Guide*
(https://help.blackbaud.com/docs/0/assets/guides/re/gifts.pdf), "Understanding
Gift Types" and "Gift Types and Subtypes"; Blackbaud Knowledgebase article
46484, "What are gift types?".
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import pandas as pd

from ._civicrm import (
    _empty_feature_frame,
    civicrm_contributions_to_features,
    read_civicrm_contributions,
)
from ._presets import RAISERS_EDGE, _received_rows

__all__ = [
    "DEFAULT_EXCLUDED_GIFT_TYPES",
    "raisers_edge_gifts_to_features",
    "read_raisers_edge_gifts",
]

#: Gift types excluded from the roll-up by default: the commitment rows, whose
#: amount is a promise rather than money received, and the ledger corrections,
#: which are not gifts at all. Matching ignores case, spacing and punctuation,
#: so one spelling here covers every dialect the same type is written in:
#: ``"Recurring Gift"`` also matches the SKY API's ``RecurringGift`` and a
#: hand-renamed ``recurring_gift``. Payment rows are *not* in this set and are
#: what the features are built from.
DEFAULT_EXCLUDED_GIFT_TYPES = (
    "Pledge",
    "Matching Gift Pledge",
    # The desktop abbreviates the matching-gift types, and the abbreviation is
    # not punctuation away from the long form, so it needs its own entry. It is
    # the commitment half of the "MG Pay-Cash" the payment set keeps.
    "MG Pledge",
    "Recurring Gift",
    "Amendment",
    "Adjustment",
    "General Ledger Reversal",
    "Write Off",
    "Pledge Write Off",
    "Matching Gift Write Off",
    "MG Write Off",
)



def raisers_edge_gifts_to_features(
    gifts: Union[Iterable[Mapping], pd.DataFrame],
    *,
    reference_date: Optional[Union[str, pd.Timestamp]] = None,
    exclude_gift_types: Optional[Sequence[str]] = DEFAULT_EXCLUDED_GIFT_TYPES,
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Aggregate a Raiser's Edge gift export into donor-level features.

    Commitment rows (pledges, matching gift pledges, recurring gift templates)
    and ledger corrections are dropped first, then the surviving payment rows
    are handed to :func:`civicrm_contributions_to_features`, which produces the
    donor frame. Raiser's Edge has no contribution-status column, so no status
    filter is applied.

    Parameters
    ----------
    gifts : iterable of mapping, or DataFrame
        Raiser's Edge gift rows, under the desktop export labels
        (``Constituent ID``, ``Gift Date``, ``Gift Amount``, ``Gift Type``), the
        RE7 database columns (``CONSTIT_ID``, ``DTE``, ``TYPE``) or the RE NXT
        SKY API field names (``constituent_id``, ``date``, ``amount``,
        ``type``). ``contact_id``, ``receive_date`` and ``total_amount`` are
        required after normalisation; ``gift_type``, ``fund``, ``email``,
        ``first_name`` and ``last_name`` are used when present.
    reference_date : str or datetime-like, optional
        Anchor for the recency features. If ``None``, the latest gift date in
        the batch is used, which keeps the aggregation free of "now" leakage.
    exclude_gift_types : sequence of str or None, default=:data:`DEFAULT_EXCLUDED_GIFT_TYPES`
        Gift types to drop before aggregating, matched against ``gift_type``
        ignoring case, spacing and punctuation. ``None`` or an empty sequence
        disables the filter and sums **every** row, which double-counts pledged
        dollars. Rows whose gift type is blank are kept either way: an unlabelled
        row cannot be shown to be a commitment.
    dayfirst : bool, default=False
        Read slash-separated dates day-first, so ``03/01/2025`` is 3 January
        (UK, Irish, Australian and most non-US exports). ISO dates such as
        ``2025-01-03`` are unaffected. See :func:`civicrm_contributions_to_features`.

    Returns
    -------
    features : pandas.DataFrame
        One row per donor, indexed by ``contact_id``, with the same columns
        :func:`civicrm_contributions_to_features` emits.
        ``distinct_financial_types`` counts distinct Funds here.

    Raises
    ------
    KeyError
        If ``contact_id``, ``receive_date`` or ``total_amount`` is absent after
        normalisation.

    Warns
    -----
    UserWarning
        If ``exclude_gift_types`` was requested but the export carries no gift
        type column. Silently summing pledges together with their payments is
        exactly the error this bridge exists to prevent, so it is worth a
        warning rather than a quiet wrong total.

    Notes
    -----
    A Raiser's Edge export of *split* gifts writes one row per split, all
    sharing the gift's system record id, and their amounts are meant to be
    summed. Nothing here deduplicates on a gift id for that reason, so
    concatenating two exports that overlap in time will double-count the
    overlap; export disjoint date ranges.

    Examples
    --------
    >>> rows = [
    ...     {"Constituent ID": "88", "Gift Date": "2025-01-10",
    ...      "Gift Amount": "1200.00", "Gift Type": "Pledge"},
    ...     {"Constituent ID": "88", "Gift Date": "2025-02-10",
    ...      "Gift Amount": "100.00", "Gift Type": "Pay-Cash"},
    ...     {"Constituent ID": "88", "Gift Date": "2025-03-10",
    ...      "Gift Amount": "100.00", "Gift Type": "Pay-Cash"},
    ... ]
    >>> feats = raisers_edge_gifts_to_features(rows)
    >>> float(feats.loc["88", "total_gift_amount"])  # not 1400.0
    200.0
    >>> int(feats.loc["88", "gift_count"])
    2
    """
    df = _raisers_edge_received_rows(gifts, exclude_gift_types)
    if df.empty:
        return _empty_feature_frame()
    return civicrm_contributions_to_features(
        df, reference_date=reference_date, statuses=None, dayfirst=dayfirst
    )


def read_raisers_edge_gifts(path: Union[str, Path]) -> pd.DataFrame:
    """Read Raiser's Edge gift export CSV(s) into one frame.

    Accepts a single ``.csv`` or a directory of them, walked recursively and
    concatenated in sorted relative-path order; symlinks are not followed. Every
    column is read as text and nothing is filtered: **commitment rows are still
    present**, and it is :func:`raisers_edge_gifts_to_features` that drops them.

    Reading a gift export is CRM-agnostic once the headers are normalised, so
    this delegates to :func:`read_civicrm_contributions` rather than repeating
    its BOM handling and path hardening. Raiser's Edge headers are normalised on
    the way into :func:`raisers_edge_gifts_to_features`, not here.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file, or a directory of them.

    Returns
    -------
    gifts : pandas.DataFrame
        The export as written, with text values.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    return read_civicrm_contributions(path)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _raisers_edge_received_rows(
    gifts: Union[Iterable[Mapping], pd.DataFrame],
    exclude_gift_types: Optional[Sequence[str]] = DEFAULT_EXCLUDED_GIFT_TYPES,
) -> pd.DataFrame:
    """Normalise a Raiser's Edge gift export and keep only the rows
    recording money received, the rows
    :func:`raisers_edge_gifts_to_features` counts.

    Shared with the CLI's raw gift log so both count the same gifts.
    """
    return _received_rows(RAISERS_EDGE, gifts, exclude_gift_types)
