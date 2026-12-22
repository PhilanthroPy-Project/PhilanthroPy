"""
philanthropy.ingest._beacon
===========================
Bridge from a Beacon CRM payment export to a PhilanthroPy donor-level feature
table.

Beacon CRM stores received money in its ``Payments`` record type, with
recurring commitments tracked separately on ``Subscriptions``. A payment's
``Payer`` field is the hard-credit donor (person or organisation), while
``Fundraiser`` holds any soft credit. Note that ``Payer`` may carry a display
name rather than a stable ID in some exports, risking accidental merges
between donors with the same name. This bridge normalises Beacon's
documented field labels to the canonical ``contact_id`` / ``receive_date`` /
``total_amount`` columns and delegates the donor roll-up to the shared
CiviCRM aggregator.

By default, rows where ``Paid?`` is not confirmed as ticked are dropped
(assuming case-insensitive truthy values: ``yes``, ``true``, ``1``, ``y``,
``paid``, ``checked``), and a ``UserWarning`` is emitted when the ``Paid?``
column is absent. ``Amount refunded`` is subtracted from ``Amount``, and
rows with a net amount less than or equal to zero are dropped. Callers may
also pass ``exclude_payment_types`` to exclude specific ``Type`` values
(matched ignoring case, spacing and punctuation).

Sources:

Beacon guide, *The payments record type* (``Payer``, ``Amount``,
``Amount (Net)``, ``Amount refunded``, Gift Aid fields):
https://guide.beaconcrm.org/en/articles/5720105-the-payments-record-type

Beacon guide, *Donation forms* (``Type`` = ``Donation``; recurring giving
creates a separate ``Subscription`` record):
https://guide.beaconcrm.org/en/articles/5720178-donation-forms

Beacon guide, *Collecting Gift Aid on sponsorships* (``Payment date``,
``Payer``, ``Fundraiser``):
https://guide.beaconcrm.org/en/articles/5720180-collecting-gift-aid-on-sponsorships

Beacon guide, *Recording soft credits* (``Payer`` as hard credit vs
``Fundraiser`` as soft credit):
https://guide.beaconcrm.org/en/articles/6817580-recording-soft-credits

Beacon guide, *Helpful filtering examples* (``Type`` = ``Donation``,
``Payment date``, ``Payer``):
https://guide.beaconcrm.org/en/articles/5720118-helpful-filtering-examples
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
from ._presets import BEACON, _received_rows

__all__ = [
    "DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES",
    "beacon_payments_to_features",
    "read_beacon_payments",
]

#: Payment types excluded from the roll-up by default. Beacon stores recurring
#: commitments separately on ``Subscriptions``, so no ``Payments`` type is
#: dropped by payment-type filter alone; unpaid rows (per ``Paid?``) and
#: non-positive net amounts (after ``Amount refunded``) are dropped by
#: default.
DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES: tuple[str, ...] = ()


def beacon_payments_to_features(
    payments: Iterable[Mapping] | pd.DataFrame,
    *,
    reference_date: str | pd.Timestamp | None = None,
    exclude_payment_types: Sequence[str] | None = (
        DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES
    ),
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Aggregate a Beacon CRM payment export into donor-level features.

    Parameters
    ----------
    payments : iterable of mapping, or DataFrame
        Beacon payment rows. ``Payer``, ``Payment date`` and ``Amount`` are
        required. ``Paid?`` (assumed ticked for ``yes``, ``true``, ``1``,
        ``y``, ``paid``, ``checked``, case-insensitive) and
        ``Amount refunded`` are applied when present. ``Type`` (or
        ``Payment type``) and ``Fund`` are used when present. ``Payer`` may
        contain a display name rather than an ID in some exports, so donors
        sharing a name can be merged.
    reference_date : str or datetime-like, optional
        Anchor for recency features. If ``None``, the latest surviving
        payment date in the batch is used.
    exclude_payment_types : sequence of str or None, default \
DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES
        Payment types to drop before aggregation, matched ignoring case,
        spacing and punctuation. Empty by default because Beacon keeps
        recurring schedules on a separate ``Subscriptions`` record type.
    dayfirst : bool, default=False
        Read slash-separated dates day-first, so ``03/01/2025`` is 3 January
        (UK, Irish, Australian and most non-US exports). ISO dates such as
        ``2025-01-03`` are unaffected.

    Returns
    -------
    features : pandas.DataFrame
        One row per payer, indexed by ``contact_id``, with the columns of
        :func:`civicrm_contributions_to_features`. An empty input, or one
        whose rows are all excluded, returns an empty frame with the same
        columns and dtypes.

    Raises
    ------
    KeyError
        If the payer, payment date or amount field is missing.

    Warns
    -----
    UserWarning
        If ``exclude_payment_types`` is non-empty but the export has no
        ``Type`` column, or if the export has no ``Paid?`` column so unpaid
        rows cannot be dropped.
    """
    df = _beacon_received_rows(
        payments, exclude_payment_types=exclude_payment_types
    )
    if df.empty:
        return _empty_feature_frame()
    return civicrm_contributions_to_features(
        df, reference_date=reference_date, statuses=None, dayfirst=dayfirst
    )


def read_beacon_payments(path: str | Path) -> pd.DataFrame:
    """Read Beacon CRM payment export CSV(s) into one frame.

    Reading is delegated to
    :func:`~philanthropy.ingest.read_civicrm_contributions`; Beacon header
    aliases, ``Paid?`` / refund filtering, and payment-type filtering are
    applied in :func:`beacon_payments_to_features`.
    """
    return read_civicrm_contributions(path)


def _beacon_received_rows(
    payments: Iterable[Mapping] | pd.DataFrame,
    exclude_payment_types: Sequence[str] | None = (
        DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES
    ),
) -> pd.DataFrame:
    """Normalise a Beacon payment export and apply optional type filtering.

    Shared with :func:`~philanthropy.ingest.read_gift_rows`.
    """
    return _received_rows(BEACON, payments, exclude_payment_types)