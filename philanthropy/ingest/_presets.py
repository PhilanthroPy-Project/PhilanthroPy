"""
philanthropy.ingest._presets
============================
One preset per CRM gift reader, and the single implementation they share.

Every CRM reader normalises the export's headers, checks that the donor, date
and amount columns survived, and then keeps only the rows recording money
received. Only the data differs between CRMs: the header alias table, which
column holds the row type, which types to drop (or keep), and a few
export-specific quirks. That data lives here as a :class:`_Preset`;
:func:`_received_rows` and :func:`_canonical_header` are the shared logic.

To add a reader, add a preset below and a thin public wrapper module (see
"Adding a CRM ingest reader" in CONTRIBUTING.md).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from ._civicrm import (
    _NON_ALNUM,
    _REQUIRED,
    _canonical,
    _normalise_headers,
    _to_amount,
    _to_frame,
)

_NON_ALNUM_ALL = re.compile(r"[^a-z0-9]+")
_DONOR_TYPE_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")
_RECEIPT_SUFFIX = re.compile(r"\s*#.*$")


def _type_key(value: object) -> str:
    """Collapse case, whitespace and punctuation for type matching."""
    if value is None or value is pd.NA or value != value:  # None, NaN, pd.NA
        return ""
    return _NON_ALNUM_ALL.sub("", str(value).strip().lower())


def _advance_type_key(value: object) -> str:
    """Drop the parenthesised donor type, then collapse case and punctuation."""
    if value is None or value is pd.NA or value != value:  # None, NaN, pd.NA
        return ""
    return _NON_ALNUM_ALL.sub("", _DONOR_TYPE_SUFFIX.sub("", str(value)).lower())


@dataclass(frozen=True)
class _Preset:
    """What distinguishes one CRM's gift export from another.

    ``type_column`` is the canonical column holding the row type. In
    ``"exclude"`` mode the filter drops the listed types; in ``"include"`` mode
    it keeps the listed types plus rows with a blank type. ``param`` is the
    public keyword the types arrive under, used in the missing-column warning.
    ``missing_msg`` takes ``{missing}`` and ``{got}``; ``warn_msg`` takes
    ``{types}``. ``prep`` runs on the raw frame before headers are renamed;
    ``finish`` runs on the filtered rows.
    """

    header_aliases: dict
    type_column: str
    mode: str
    missing_msg: str
    warn_msg: str
    type_key: Callable[[object], str] = _type_key
    prep: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None
    finish: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None


def _canonical_header(preset: _Preset, header: object) -> str:
    key = _NON_ALNUM.sub("_", str(header).strip().lower()).strip("_")
    return preset.header_aliases.get(key) or _canonical(str(header))


def _received_rows(
    preset: _Preset, rows: Any, types: Optional[Sequence[str]]
) -> pd.DataFrame:
    """Normalise one CRM's export and keep only the rows recording money received.

    Called through a per-CRM wrapper and its feature function, so the
    missing-column warning uses ``stacklevel=4`` to land on the user's call.
    """
    frame = _to_frame(rows)
    if preset.prep is not None:
        frame = preset.prep(frame)
    df = _normalise_headers(frame, lambda h: _canonical_header(preset, h))
    if df.empty:
        return df

    missing = [col for col in _REQUIRED if col not in df.columns]
    if missing:
        raise KeyError(preset.missing_msg.format(missing=missing, got=sorted(df.columns)))

    if types:
        col = preset.type_column
        if col in df.columns:
            wanted = {preset.type_key(t) for t in types}
            keys = df[col].map(preset.type_key)
            if preset.mode == "include":
                df = df[(keys == "") | keys.isin(wanted)]
            else:
                df = df[~keys.isin(wanted)]
        else:
            warnings.warn(preset.warn_msg.format(types=tuple(types)), stacklevel=4)

    return preset.finish(df) if preset.finish is not None else df


# Blackbaud CRM header normalisation, applied before the CiviCRM bridge's own.
# Case and punctuation are already collapsed ("Constituent ID" ->
# constituent_id), so this maps only the residue onto the canonical names.
# Anything absent here falls through to the CiviCRM canonicaliser, which
# already handles the labels the two systems happen to share ("Amount",
# "Email", "First Name"). Only labels and column names with a documented
# source are listed: the Extended Output Formats reference, the database
# schema, and the SKY API CreateRecurringGift payload.
_BLACKBAUD_CRM_ALIASES = {
    # Donor key: export label "Constituent ID"; physical column CONSTITUENTID
    # (FK to CONSTITUENT.ID); API field constituent_id. CONSTITUENT.LOOKUPID
    # is the human-facing unique identifier and is also accepted. A bare
    # "Constituent" column is the constituent's name, not an id, so it is
    # deliberately not a donor key: two donors can share a name.
    "constituent_id": "contact_id",
    "constituentid": "contact_id",
    "lookup_id": "contact_id",
    "lookupid": "contact_id",
    "constituent_system_record_id": "contact_id",
    "constituent_lookup_id": "contact_id",
    # Date: export label "Date"; physical column DATE; API field date.
    "date": "receive_date",
    # Amount: export label "Amount"; physical column TRANSACTIONAMOUNT;
    # API field amount. The batch table (BATCHREVENUE) uses a plain AMOUNT
    # column, which the CiviCRM canonicaliser already handles.
    "amount": "total_amount",
    "transaction_amount": "total_amount",
    "transactionamount": "total_amount",
    # Revenue type: export label "Revenue Type"; physical column TYPECODE;
    # API field type_code. The computed TYPE label is the string form
    # ("Payment", "Pledge", ...). This is the structural transaction type the
    # allowlist filters on.
    "revenue_type": "gift_type",
    "type": "gift_type",
    # Application: export label "Application" or "Application type"; physical
    # column APPLICATIONCODE; API field application_code. The computed
    # APPLICATION label is the string form ("Donation", ...). Designation is
    # the specific fund the split is allocated to, exposed by the export as
    # "Designation" / "Designation ID" / "Designation name".
    "application": "financial_type",
    "application_type": "financial_type",
    # Designation: export label "Designation", "Designation ID",
    # "Designation name"; physical column DESIGNATIONID; API field
    # designation_id.
    "designation": "financial_type",
    "designation_id": "financial_type",
    "designation_name": "financial_type",
}

# Revenue-type matching key: strip everything but letters and digits so
# "Recurring gift", "RecurringGift" and "recurring_gift" collapse to one value.

# Bloomerang header normalisation, applied before the CiviCRM bridge's own.
# Case and punctuation are already collapsed ("Account Number" ->
# account_number), so this maps only the residue onto the canonical names.
# Anything absent here falls through to the CiviCRM canonicaliser, which
# already handles the labels the two systems happen to share ("Amount",
# "Email", "First Name").
_BLOOMERANG_ALIASES = {
    # Constituent key: report/export label, then REST API field name.
    "account_number": "contact_id",
    "accountid": "contact_id",
    "account_id": "contact_id",
    # Date: shared by the report column and the API field.
    "date": "receive_date",
    # Amount: shared by the report column and the API field.
    "amount": "total_amount",
    # Entry type: the column this module exists to read.
    "transaction_type": "gift_type",
    "entrytype": "gift_type",
    "entry_type": "gift_type",
    # Fund: Bloomerang's GL-style designation, the analogue of CiviCRM's
    # Financial Type. Feeds distinct_financial_types.
    "fund": "financial_type",
    "fundname": "financial_type",
    "fund_name": "financial_type",
}

_BEACON_PAID_TRUE = frozenset({"yes", "true", "1", "y", "paid", "checked"})


def _beacon_finish(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    # 1. Paid? filter: drop unticked rows; warn if the column is missing.
    if "paid" in df.columns:
        paid_col = df["paid"]
        is_paid = paid_col.map(_type_key).isin(_BEACON_PAID_TRUE)
        numeric_paid = pd.to_numeric(paid_col, errors="coerce")
        is_paid = is_paid | numeric_paid.eq(1)
        df = df[is_paid]
        if df.empty:
            return df
    else:
        warnings.warn(
            "Beacon payment export has no 'Paid?' column, so unpaid rows "
            "(e.g. pledges, grants not yet received, or automatic standing "
            "order payments) could not be dropped. Add the 'Paid?' field "
            "to the export.",
            stacklevel=4,
        )

    # 2. Subtract Amount refunded from Amount and drop fully refunded / zero rows.
    amount = _to_amount(df["total_amount"])
    if "amount_refunded" in df.columns:
        refunded = _to_amount(df["amount_refunded"]).fillna(0.0)
        net = amount - refunded
    else:
        net = amount

    df = df.assign(total_amount=net)
    return df[net.notna() & (net > 0)]

_BEACON_ALIASES = {
    # Hard-credit donor key on the Beacon Payments record type.
    "payer": "contact_id",
    # Date field on the Beacon Payments record type.
    "payment_date": "receive_date",
    # Amount ("amount" is already canonical in the CiviCRM canonicaliser).
    "amount": "total_amount",
    # Refunded amount subtracted from Amount in _beacon_finish.
    "amount_refunded": "amount_refunded",
    # Paid? checkbox used to drop unconfirmed payments in _beacon_finish.
    "paid": "paid",
    # Payment classification (e.g. "Donation").
    "type": "gift_type",
    "payment_type": "gift_type",
    # Fund designation feeds distinct_financial_types.
    "fund": "financial_type",
}
BEACON = _Preset(
    header_aliases=_BEACON_ALIASES,
    type_column="gift_type",
    mode="exclude",
    missing_msg=(
        "Beacon payment export is missing {missing}. Export the "
        "'Payer', 'Payment date' and 'Amount' fields; got {got}."
    ),
    warn_msg=(
        "Beacon payment export has no Type column, so "
        "exclude_payment_types={types!r} could not be applied. "
        "Add the 'Type' field to the export."
    ),
    finish=_beacon_finish,
)
# Entry-type matching key: strip everything but letters and digits so
# "Pledge Payment" and "PledgePayment" collapse to one value.

# DonorPerfect header normalisation, applied before the CiviCRM bridge's own.
# Case and punctuation are already collapsed ("Donor ID" -> donor_id), so
# this maps only the residue onto the canonical names. Anything absent here
# falls through to the CiviCRM canonicaliser, which already handles the
# labels the two systems happen to share ("Amount", "Email", "First Name").
_DONORPERFECT_ALIASES = {
    # Donor key: export/report label, then DB column and XML API field.
    "donor_id": "contact_id",
    "donorid": "contact_id",
    # Date: shared by the export label and the DB column/API field.
    "gift_date": "receive_date",
    "giftdate": "receive_date",
    # Amount: DonorPerfect's own field is just "amount"; already handled by
    # the CiviCRM canonicaliser this falls through to, so no entry needed,
    # but the export/report label is spelled out.
    "gift_amount": "total_amount",
    "giftamount": "total_amount",
    # Record type: the field this module exists to read. Not the same as
    # DonorPerfect's own "gift_type" (a payment-method descriptor, e.g. CK),
    # which is moved out of the way so it can never stand in for, or shadow,
    # the record type the filter reads.
    "record_type": "gift_type",
    "recordtype": "gift_type",
    "gift_type": "payment_type",
    "gifttype": "payment_type",
    # GL code: DonorPerfect's fund-like designation, the analogue of
    # CiviCRM's Financial Type. Feeds distinct_financial_types.
    "gl_code": "financial_type",
    "glcode": "financial_type",
}

# Record-type matching key: strip everything but letters and digits so
# "P", "p" and " P " collapse to one value.

_ELLUCIAN_ADVANCE_ALIASES = {
    # Entity Profile looks constituents up by "entity ID" or "ID number". A
    # bare "ID" is left out: in a transaction export it may be the receipt.
    "entity_id": "contact_id",
    "entityid": "contact_id",
    "id_number": "contact_id",
    # Transaction List column names.
    "date": "receive_date",
    "legal": "total_amount",
    "legal_amount": "total_amount",
    "type": "gift_type",
    "transaction_type": "gift_type",
    "allocation": "financial_type",
}

_LITTLE_GREEN_LIGHT_ALIASES = {
    # Constituent identifier used by LGL exports.
    "lgl_constituent_id": "contact_id",
    "constituent_id": "contact_id",

    # Gift date.
    "gift_date": "receive_date",

    # Gift amount.
    "gift_amount": "total_amount",
    "amount": "total_amount",

    # Gift classification.
    "gift_type": "gift_type",

    # Fund is the closest analogue to CiviCRM's financial type.
    "fund": "financial_type",
}

_NEON_ALIASES = {
    # API v2 Donation object field names (``accountId`` normalises to
    # ``accountid``; ``amount`` is already canonical).
    "accountid": "contact_id",
    "date": "receive_date",
    "fund": "financial_type",
    # Report-builder labels for the same fields.
    "account_id": "contact_id",
    "donation_date": "receive_date",
    "donation_amount": "total_amount",
    "donation_type": "gift_type",
}

# Nonprofit Cloud header normalisation, applied before the CiviCRM bridge's
# own. Case and punctuation are already collapsed ("Transaction Date" ->
# transaction_date), so this maps only the residue onto the canonical names.
# Anything absent here falls through to the CiviCRM canonicaliser, which
# already handles the labels the two systems happen to share ("Amount",
# "Email", "First Name").
_NONPROFIT_CLOUD_ALIASES = {
    # Donor: report label "Donor ID", raw API field DonorId. ContactId is
    # the individual-level key associated with the transaction and is
    # accepted as a fallback.
    "donor_id": "contact_id",
    "donorid": "contact_id",
    "contact_id": "contact_id",
    "contactid": "contact_id",
    # Date: report label "Transaction Date", raw API field TransactionDate.
    "transaction_date": "receive_date",
    "transactiondate": "receive_date",
    # Amount: report label "Current Amount", raw API field CurrentAmount. The
    # "Current" prefix is material: GiftTransaction also carries
    # OriginalAmount (the pre-adjustment figure) and RefundedAmount (what has
    # been returned), and CurrentAmount is the net that Salesforce's own
    # reports aggregate by.
    "current_amount": "total_amount",
    "currentamount": "total_amount",
    # Gift type: report label "Gift Type", raw API field GiftType.
    # NPC's GiftType is a restricted picklist (Individual, Organizational). It
    # describes the type of donor, not the fund the gift is designated to. It
    # is not mapped to `financial_type` and does not feed `distinct_financial_types`
    # (see the module docstring's Notes section).
    "gift_type": "gift_type",
    "gifttype": "gift_type",
    # Status: the column this module exists to read. Mapped to the neutral
    # `status` canonical name rather than to `gift_type`, because NPC carries
    # both a GiftType (Individual, Organizational) and a Status (Unpaid, Paid,
    # ...), and collapsing them onto one column would lose information the
    # inclusion filter needs to act on separately.
    "status": "status",
    "gift_transaction_status": "status",
    "gifttransactionstatus": "status",
}

# Status-matching key: strip everything but letters and digits so "Paid"
# and " PAID " collapse to one value, matching the NPSP bridge's
# stage-matching and Raiser's Edge bridge's gift-type matching.

# NPSP header normalisation, applied before the CiviCRM bridge's own. Case and
# punctuation are already collapsed ("Close Date" -> close_date), so this maps
# only the residue onto the canonical names. Anything absent here falls
# through to the CiviCRM canonicaliser, which already handles the labels the
# two systems happen to share ("Amount", "Email", "First Name").
_NPSP_ALIASES = {
    # Donor key: NPSP's default Household Account model keys a gift to the
    # Account; "Primary Contact" is the Opportunity's contact-level donor.
    # Report label, then raw API field name, for each.
    "account_id": "contact_id",
    "accountid": "contact_id",
    "account_name": "contact_id",
    "primary_contact": "contact_id",
    "npsp_primary_contact_c": "contact_id",
    # Date: report label "Close Date", API field CloseDate, Data Import
    # template header "Donation Date".
    "close_date": "receive_date",
    "closedate": "receive_date",
    "donation_date": "receive_date",
    # Amount: Data Import template header. "Amount" itself is already handled
    # by the CiviCRM canonicaliser this falls through to.
    "donation_amount": "total_amount",
    # Stage: the column this module exists to read.
    "stage": "gift_type",
    "stagename": "gift_type",
    "donation_stage": "gift_type",
    # Record Type: NPSP's Opportunity classification (Donation, Grant,
    # In-Kind, Major Gift, ...), the NPSP analogue of Raiser's Edge's Fund.
    "record_type": "financial_type",
    "recordtype_name": "financial_type",
    "donation_record_type_name": "financial_type",
}

# Stage-matching key: strip everything but letters and digits so "Closed Won"
# and "closed_won" collapse to one value, matching the Raiser's Edge bridge's
# gift-type matching.

# Raiser's Edge header normalisation, applied before the CiviCRM bridge's own.
# Case and punctuation are already collapsed ("Gift Date" -> gift_date), so this
# maps only the residue onto the canonical names. Anything absent here falls
# through to the CiviCRM canonicaliser, which already handles the labels the two
# systems happen to share ("Amount", "Email", "First Name").
_RAISERS_EDGE_ALIASES = {
    # Constituent key: export label, RE7 database column, SKY API field.
    "constituent_id": "contact_id",
    "constituent_system_record_id": "contact_id",
    "constituent_lookup_id": "contact_id",
    "constit_id": "contact_id",
    "donor_id": "contact_id",
    # Date. The guide renames this field per gift type: a Pledge row carries
    # "Pledged on" where a Cash row carries "Gift date".
    "gift_date": "receive_date",
    "pledged_on": "receive_date",
    "date": "receive_date",
    "dte": "receive_date",
    # Amount, renamed per gift type the same way: "Pledge amt" on a Pledge,
    # "Value" on a Gift-in-Kind or Stock/Property.
    "gift_amount": "total_amount",
    "pledge_amt": "total_amount",
    "pledge_amount": "total_amount",
    "value": "total_amount",
    # Gift type: the column this module exists to read.
    "type": "gift_type",
    "gift_type_name": "gift_type",
    # Fund is the Raiser's Edge analogue of CiviCRM's Financial Type: the GL
    # classification a gift is designated to. It feeds distinct_financial_types.
    "fund": "financial_type",
    "fund_description": "financial_type",
    "fund_id": "financial_type",
}

# Gift-type matching key: strip everything but letters and digits so
# "Recurring Gift", "RecurringGift" and "recurring_gift" collapse to one value.

# Donor-key precedence: Nonprofit Cloud keys a GiftTransaction to a
# Donor (individual, household, or organization account that represents
# the donor) via DonorId. ContactId is secondary, pointing to the Contact
# (the individual) associated with the transaction, via ContactId.
# When an export carries both, prefer the Donor ID (see
# _prefer_donor_key below).
_NPC_DONOR_KEY_ALIASES = frozenset({"donor_id", "donorid"})
_NPC_CONTACT_KEY_ALIASES = frozenset({"contact_id", "contactid"})


def _prefer_donor_key(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve which column is the donor key when an export has both.

    Nonprofit Cloud keys a ``GiftTransaction`` to the donor account (a person
    Account, household Account, or an organization Account) via ``DonorId`` and
    to the Contact associated with the transaction via ``ContactId``. For the
    donor-level aggregation this frame produces, the donor account is the intended
    key. Without this, an export carrying both columns would have them collapse onto
    the same ``contact_id`` name and ``_normalise_headers`` would silently keep
    whichever one happens to come first in the export's column order. Drop the Contact
    column(s) first instead, so the donor key is always the Donor when both are present.
    """
    if df.empty:
        return df
    raw_keys = {c: _NON_ALNUM.sub("_", str(c).strip().lower()).strip("_") for c in df.columns}
    has_donor = any(k in _NPC_DONOR_KEY_ALIASES for k in raw_keys.values())
    has_contact = any(k in _NPC_CONTACT_KEY_ALIASES for k in raw_keys.values())
    if has_donor and has_contact:
        drop_cols = [c for c, k in raw_keys.items() if k in _NPC_CONTACT_KEY_ALIASES]
        df = df.drop(columns=drop_cols)
    return df




# Donor-key precedence: NPSP's default Household Account model keys a gift to
# the Account, so when an export carries both the Account and the Opportunity's
# Primary Contact, the Account is the intended donor key (see
# _prefer_account_donor_key below).
_ACCOUNT_KEY_ALIASES = frozenset({"account_id", "accountid", "account_name"})
_NAME_KEY_ALIASES = frozenset({"account_name"})
_CONTACT_KEY_ALIASES = frozenset({"primary_contact", "npsp_primary_contact_c"})


def _prefer_account_donor_key(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve which column is the donor key when an export has both.

    NPSP's default Household Account model keys a gift to the Account, not
    the Opportunity's ``Primary Contact`` (see module docstring). Without
    this, an export carrying both columns would have them collapse onto the
    same ``contact_id`` name and ``_normalise_headers`` would silently keep
    whichever one happens to come first in the export's column order. Drop
    the Primary Contact column(s) first instead, so the donor key is always
    the Account when both are present.
    """
    if df.empty:
        return df
    raw_keys = {c: _NON_ALNUM.sub("_", str(c).strip().lower()).strip("_") for c in df.columns}
    has_account = any(k in _ACCOUNT_KEY_ALIASES - _NAME_KEY_ALIASES for k in raw_keys.values())
    has_contact = any(k in _CONTACT_KEY_ALIASES for k in raw_keys.values())
    if has_account and has_contact:
        drop_cols = [c for c, k in raw_keys.items() if k in _CONTACT_KEY_ALIASES]
        df = df.drop(columns=drop_cols)
    # An Account Name is not unique: two households both named "Smith
    # Household" would merge into one donor. Any id column wins over it,
    # whatever the column order; the name is the key only as a last resort.
    names = [c for c, k in raw_keys.items() if k in _NAME_KEY_ALIASES]
    if names:
        if has_account or has_contact:
            df = df.drop(columns=names)
        else:
            warnings.warn(
                "NPSP Opportunity export has no Account ID or Primary Contact "
                "column, so the Account Name is used as the donor key: "
                "different households with the same name are merged into one "
                "donor. Add the 'Account ID' field to the export.",
                stacklevel=5,
            )
    return df




def _advance_finish(df: pd.DataFrame) -> pd.DataFrame:
    # A soft-credit-only row (blank or zero Legal) records no money from
    # this entity; counting it would add a $0 gift and move last_gift_date.
    legal = _to_amount(df["total_amount"])
    df = df[legal.notna() & (legal != 0)]
    return df.assign(
        receive_date=df["receive_date"].map(
            lambda v: _RECEIPT_SUFFIX.sub("", v) if isinstance(v, str) else v
        )
    )


BLACKBAUD_CRM = _Preset(
    header_aliases=_BLACKBAUD_CRM_ALIASES,
    type_column='gift_type',
    mode='include',
    missing_msg=(
        "Blackbaud CRM revenue export is missing {missing}. Export the "
        "'Constituent ID', 'Date' and 'Amount' fields (database columns: "
        "CONSTITUENTID, DATE, TRANSACTIONAMOUNT); got {got}."
    ),
    warn_msg=(
        "Blackbaud CRM revenue export has no revenue type "
        "column, so include_revenue_types={types!r} could not be applied: "
        "a pledge or a recurring gift schedule (if any) is summed "
        "alongside the payments made against it, which counts every "
        "committed dollar twice. Add the 'Revenue Type' field to the "
        "export."
    ),
)

BLOOMERANG = _Preset(
    header_aliases=_BLOOMERANG_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "Bloomerang transaction export is missing {missing}. Export the "
        "'Account Number', 'Date' and 'Amount' fields (REST API: "
        "AccountId, Date, Amount); got {got}."
    ),
    warn_msg=(
        "Bloomerang transaction export has no entry type column, so "
        "exclude_entry_types={types!r} could not "
        "be applied: pledges and recurring-donation schedules (if "
        "any) are summed alongside the payments made against them, "
        "which counts every committed dollar twice. Add the "
        "'Transaction Type' field to the export."
    ),
)

DONORPERFECT = _Preset(
    header_aliases=_DONORPERFECT_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "DonorPerfect gift export is missing {missing}. Export the "
        "'Donor ID', 'Gift Date' and 'Gift Amount' fields (DB/API: "
        "DONOR_ID, GIFT_DATE, AMOUNT); got {got}."
    ),
    warn_msg=(
        "DonorPerfect gift export has no record type column, so "
        "exclude_record_types={types!r} could "
        "not be applied: pledges and split-gift Main totals (if "
        "any) are summed alongside the payments/splits made "
        "against them, which counts every committed or split "
        "dollar twice. Add the 'Record Type' field to the export."
    ),
)

ELLUCIAN_ADVANCE = _Preset(
    header_aliases=_ELLUCIAN_ADVANCE_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "Ellucian CRM Advance transaction export is missing {missing}. "
        "Export the 'Entity ID', 'Date' and 'Legal' fields; got "
        "{got}."
    ),
    warn_msg=(
        "Ellucian CRM Advance transaction export has no Type column, "
        "so exclude_transaction_types="
        "{types!r} could not be applied: "
        "pledge commitments, if present, are summed alongside the "
        "payments made against them. Add the 'Type' field to the "
        "export."
    ),
    type_key=_advance_type_key,
    finish=_advance_finish,
)

LITTLE_GREEN_LIGHT = _Preset(
    header_aliases=_LITTLE_GREEN_LIGHT_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "Little Green Light gift export is missing {missing}. Export the "
        "'LGL Constituent ID', 'Gift date' and 'Amount' fields; "
        "got {got}."
    ),
    warn_msg=(
        "Little Green Light gift export has no gift type column, so "
        "exclude_gift_types={types!r} could not "
        "be applied: pledge commitments (if present) may be summed "
        "alongside payments. Add the 'Gift type' field to the export."
    ),
)

NEON = _Preset(
    header_aliases=_NEON_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "Neon donation export is missing {missing}. Export the "
        "'Account ID', 'Donation Date' and 'Donation Amount' fields; "
        "got {got}."
    ),
    warn_msg=(
        "Neon donation export has no donation type column, so "
        "exclude_donation_types={types!r} "
        "could not be applied: pledge commitments, if present, are "
        "summed alongside payments made against them. Add the "
        "'Donation Type' field to the export."
    ),
)

NONPROFIT_CLOUD = _Preset(
    header_aliases=_NONPROFIT_CLOUD_ALIASES,
    type_column='status',
    mode='include',
    missing_msg=(
        "Nonprofit Cloud GiftTransaction export is missing {missing}. "
        "Export the 'Donor ID' (or 'Contact ID'), 'Transaction Date' "
        "and 'Current Amount' fields (Salesforce API: DonorId, "
        "TransactionDate, CurrentAmount); got {got}."
    ),
    warn_msg=(
        "Nonprofit Cloud GiftTransaction export has no Status column, "
        "so include_statuses={types!r} could not be "
        "applied: a GiftCommitment's unpaid and non-paid schedules (if "
        "present) are summed alongside the receipts that have actually "
        "landed, which counts money that has not yet been given. Add "
        "the 'Status' field to the export."
    ),
    prep=_prefer_donor_key,
)

NPSP = _Preset(
    header_aliases=_NPSP_ALIASES,
    type_column='gift_type',
    mode='include',
    missing_msg=(
        "NPSP Opportunity export is missing {missing}. Export the "
        "'Account ID' (or 'Primary Contact'), 'Close Date' and 'Amount' "
        "fields (Salesforce API: AccountId, CloseDate, Amount); got "
        "{got}."
    ),
    warn_msg=(
        "NPSP Opportunity export has no Stage column, so "
        "include_stages={types!r} could not be "
        "applied: a Pledged instalment or an open-pipeline row (if "
        "any) is summed alongside the Closed Won row recording a "
        "gift's receipt, which counts money that was never given. "
        "Add the 'Stage' field to the export."
    ),
    prep=_prefer_account_donor_key,
)

RAISERS_EDGE = _Preset(
    header_aliases=_RAISERS_EDGE_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "Raiser's Edge gift export is missing {missing}. Export the "
        "'Constituent ID', 'Gift Date' and 'Gift Amount' fields (SKY API: "
        "constituent_id, date, amount); got {got}."
    ),
    warn_msg=(
        "Raiser's Edge gift export has no gift type column, so "
        "exclude_gift_types={types!r} could not be "
        "applied: pledges and recurring gift templates (if any) are "
        "summed alongside the payments made against them, which counts "
        "every committed dollar twice. Add the 'Gift Type' field to the "
        "export."
    ),
)

def _givebutter_donor_key(df: pd.DataFrame) -> pd.DataFrame:
    """Use ``Contact ID`` as the donor key, falling back to a normalised email.

    Givebutter's export has no stable donor key on rows without a contact
    record, so those rows are keyed by their ``Email`` (or ``Contact Email``)
    stripped and lower-cased. One person with two emails is two donors.
    """
    if df.empty:
        return df
    keys = {c: _NON_ALNUM.sub("_", str(c).strip().lower()).strip("_") for c in df.columns}

    def first(*names: str) -> Any:
        return next((c for c, k in keys.items() if k in names), None)

    cid = first("contact_id")
    email = first("email", "contact_email")
    if cid is None and email is None:
        return df
    key = pd.Series(pd.NA, index=df.index, dtype="string")
    if cid is not None:
        ids = df[cid].astype("string").str.strip()
        key = ids.mask(ids == "")
    if email is not None:
        mail = df[email].astype("string").str.strip().str.lower()
        key = key.fillna(mail.mask(mail == ""))
    df = df.drop(columns=[c for c in (cid,) if c is not None])
    df["contact_id"] = key
    return df


# Givebutter header normalisation. Labels are from the "All Transactions"
# export; the snake_case names are the REST API's Transaction fields.
_GIVEBUTTER_ALIASES = {
    "transaction_date_utc": "receive_date",
    "transaction_date": "receive_date",
    "transacted_at": "receive_date",
    "status_friendly": "status",
    "status": "status",
}

GIVEBUTTER = _Preset(
    header_aliases=_GIVEBUTTER_ALIASES,
    type_column='status',
    mode='include',
    missing_msg=(
        "Givebutter transactions export is missing {missing}. Export the "
        "'Contact ID' (or 'Email'), 'Transaction Date (UTC)' and 'Amount' "
        "columns; got {got}."
    ),
    warn_msg=(
        "Givebutter transactions export has no status column, so "
        "include_statuses={types!r} could not be applied: authorized, "
        "canceled and failed transactions (if any) are counted as money "
        "received. Add the 'Status Friendly' column to the export."
    ),
    prep=_givebutter_donor_key,
)


# Virtuous header normalisation. Case and punctuation are already collapsed
# ("GIFT_DATE_UTC" -> gift_date_utc, "giftDate" -> giftdate), so this maps the
# residue onto the canonical names. Names come from the CRM+ API Gift object
# and the analytics GIFTS table; Virtuous documents no in-app export labels.
_VIRTUOUS_ALIASES = {
    # Donor key: API contactId; warehouse CONTACT_KEY (the giving unit).
    "contactid": "contact_id",
    "contact_key": "contact_id",
    # Date: API giftDate; warehouse GIFT_DATE_UTC.
    "giftdate": "receive_date",
    "gift_date_utc": "receive_date",
    # Amount: API and warehouse both use amount / AMOUNT, already canonical.
    # Gift type: API giftType; warehouse GIFT_TYPE (a numeric code there).
    "gifttype": "gift_type",
    # Currency: API currencyCode; warehouse CURRENCY_CODE.
    "currencycode": "currency",
    "currency_code": "currency",
}

VIRTUOUS = _Preset(
    header_aliases=_VIRTUOUS_ALIASES,
    type_column='gift_type',
    mode='exclude',
    missing_msg=(
        "Virtuous gift export is missing {missing}. Export the "
        "contact id, gift date and amount fields (API: contactId, "
        "giftDate, amount); got {got}."
    ),
    warn_msg=(
        "Virtuous gift export has no gift type column, so "
        "exclude_gift_types={types!r} could not be applied: reversing "
        "transactions (if any) are counted as gifts. Add the 'giftType' "
        "field to the export."
    ),
)
