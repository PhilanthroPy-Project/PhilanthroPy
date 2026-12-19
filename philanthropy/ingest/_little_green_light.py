"""
philanthropy.ingest._little_green_light
=======================================

Bridge from a Little Green Light gift export to a PhilanthroPy donor-level
feature table.

Little Green Light (LGL) gift reports can include ``LGL Constituent ID``,
``Gift date``, ``Gift type``, ``Amount``, ``Campaign`` and ``Fund``. These
fields are normalised onto the canonical ``contact_id`` / ``receive_date`` /
``total_amount`` / ``gift_type`` names used by the shared CiviCRM aggregator.

The important distinction is between a pledge and money actually received.
LGL documents a pledge as a formal commitment that can be fulfilled by
subsequent payments. Therefore ``Pledge`` rows are excluded from the
received-gift roll-up by default, while payment/gift rows remain.

Sources:
Little Green Light Knowledge Base, "Mapping gift fields":
https://help.littlegreenlight.com/article/288-mapping-gift-fields

Little Green Light Knowledge Base, "Mapping pledges":
https://help.littlegreenlight.com/article/295-mapping-pledges

Little Green Light Knowledge Base,
"Generate a lump sum report to record donations into QuickBooks":
https://help.littlegreenlight.com/article/241-generate-a-lump-sum-report-to-record-into-quickbooks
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
from ._presets import LITTLE_GREEN_LIGHT, _received_rows

__all__ = [
    "DEFAULT_EXCLUDED_LGL_GIFT_TYPES",
    "little_green_light_gifts_to_features",
    "read_little_green_light_gifts",
]


#: LGL's Pledge gift type represents a commitment rather than money received.
#: Payments made in fulfilment of the pledge are represented by gift/payment
#: records and should remain in the roll-up.
DEFAULT_EXCLUDED_LGL_GIFT_TYPES = ("Pledge",)




def little_green_light_gifts_to_features(
    gifts: Union[Iterable[Mapping], pd.DataFrame],
    *,
    reference_date: Optional[Union[str, pd.Timestamp]] = None,
    exclude_gift_types: Optional[Sequence[str]] = DEFAULT_EXCLUDED_LGL_GIFT_TYPES,
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Aggregate a Little Green Light gift export into donor-level features.

    Pledge rows are excluded by default because LGL defines a pledge as a
    commitment fulfilled by subsequent payments. Surviving gift/payment rows
    are delegated to the shared CiviCRM feature aggregator.

    Parameters
    ----------
    gifts : iterable of mapping, or DataFrame
        Little Green Light gift rows. ``LGL Constituent ID``, ``Gift date``
        and ``Amount`` are required after normalisation. ``Gift type`` and
        ``Fund`` are used when present.
    reference_date : str or datetime-like, optional
        Anchor for recency features. If ``None``, the latest surviving gift
        date in the batch is used.
    exclude_gift_types : sequence of str or None
        Gift types to exclude before aggregation. By default, ``Pledge`` is
        excluded. ``None`` or an empty sequence disables filtering.
    dayfirst : bool, default=False
        Read slash-separated dates day-first, so ``03/01/2025`` is 3 January
        (UK, Irish, Australian and most non-US exports). ISO dates such as
        ``2025-01-03`` are unaffected. See :func:`civicrm_contributions_to_features`.

    Returns
    -------
    pandas.DataFrame
        One row per constituent, indexed by ``contact_id``.
    """
    df = _little_green_light_received_rows(gifts, exclude_gift_types=exclude_gift_types)

    if df.empty:
        return _empty_feature_frame()

    return civicrm_contributions_to_features(
        df,
        reference_date=reference_date,
        statuses=None,
        dayfirst=dayfirst,
    )


def read_little_green_light_gifts(path: Union[str, Path]) -> pd.DataFrame:
    """Read Little Green Light gift export CSV(s) into one frame.

    Reading is delegated to the shared CiviCRM CSV reader. Filtering and
    Little Green Light header normalisation occur in
    :func:`little_green_light_gifts_to_features`.
    """
    return read_civicrm_contributions(path)


def _little_green_light_received_rows(
    gifts: Union[Iterable[Mapping], pd.DataFrame],
    exclude_gift_types: Optional[Sequence[str]] = DEFAULT_EXCLUDED_LGL_GIFT_TYPES,
) -> pd.DataFrame:
    """Normalise a Little Green Light gift export and keep only the rows
    recording money received, the rows
    :func:`little_green_light_gifts_to_features` counts.

    Shared with the CLI's raw gift log so both count the same gifts.
    """
    return _received_rows(LITTLE_GREEN_LIGHT, gifts, exclude_gift_types)
