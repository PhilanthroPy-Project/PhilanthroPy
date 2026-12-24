"""
Tests for the philanthropy.ingest Beacon CRM payment bridge.
"""

import warnings

import pytest

from philanthropy.ingest import (
    DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES,
    beacon_payments_to_features,
    read_beacon_payments,
)
from philanthropy.ingest._civicrm import _FEATURE_DTYPES

_HEADER = "Payer,Payment date,Amount,Paid?,Type,Fund,Email,First Name,Last Name"


def _row(payer, date, amount, payment_type, *, paid="Yes", fund="General",
         email="", first="", last=""):
    return f"{payer},{date},{amount},{paid},{payment_type},{fund},{email},{first},{last}"


def _export(*rows):
    return "\n".join((_HEADER,) + rows) + "\n"


@pytest.fixture
def payments():
    return [
        {"Payer": "88", "Payment date": "2025-01-10",
         "Amount": "100.00", "Paid?": "Yes", "Type": "Donation",
         "Fund": "General", "Email": "ada@example.org.uk",
         "First Name": "Ada", "Last Name": "Lovelace"},
        {"Payer": "88", "Payment date": "2025-02-10",
         "Amount": "250.00", "Paid?": "Yes", "Type": "Donation",
         "Fund": "Research", "Email": "ada@example.org.uk",
         "First Name": "Ada", "Last Name": "Lovelace"},
        {"Payer": "88", "Payment date": "2025-03-10",
         "Amount": "50.00", "Paid?": "Yes", "Type": "Membership",
         "Fund": "Membership", "Email": "ada@example.org.uk",
         "First Name": "Ada", "Last Name": "Lovelace"},
    ]


def test_default_keeps_all_payment_rows(payments):
    feats = beacon_payments_to_features(payments)
    assert float(feats.loc["88", "total_gift_amount"]) == 400.0
    assert int(feats.loc["88", "gift_count"]) == 3


def test_default_excluded_set_is_empty():
    assert DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES == ()


def test_custom_exclude_payment_types_drops_matching_rows(payments):
    feats = beacon_payments_to_features(
        payments, exclude_payment_types=("Membership",)
    )
    assert float(feats.loc["88", "total_gift_amount"]) == 350.0
    assert int(feats.loc["88", "gift_count"]) == 2


@pytest.mark.parametrize(
    "payment_type",
    ["membership", "MEMBERSHIP", "  Membership  ", "Membership-Fee"],
)
def test_exclusion_matching_ignores_case_spacing_and_punctuation(payment_type):
    rows = [
        {"Payer": "1", "Payment date": "2025-01-01",
         "Amount": "50.00", "Paid?": "Yes", "Type": payment_type},
        {"Payer": "1", "Payment date": "2025-01-02",
         "Amount": "25.00", "Paid?": "Yes", "Type": "Donation"},
    ]
    feats = beacon_payments_to_features(
        rows, exclude_payment_types=("Membership Fee", "Membership")
    )
    assert float(feats.loc["1", "total_gift_amount"]) == 25.0


def test_payment_type_alias_is_accepted():
    rows = [
        {"Payer": "7", "Payment date": "2025-05-01", "Amount": "100.00",
         "Paid?": "Yes", "Payment type": "Donation", "Fund": "General"},
        {"Payer": "7", "Payment date": "2025-05-02", "Amount": "50.00",
         "Paid?": "Yes", "Payment type": "Event", "Fund": "Events"},
    ]
    feats = beacon_payments_to_features(rows, exclude_payment_types=("Event",))
    assert float(feats.loc["7", "total_gift_amount"]) == 100.0


def test_missing_type_column_warns_only_when_excluding():
    rows = [
        {"Payer": "1", "Payment date": "2025-01-01",
         "Amount": "10.00", "Paid?": "Yes"}
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beacon_payments_to_features(rows)

    with pytest.warns(UserWarning, match="no Type column"):
        feats = beacon_payments_to_features(
            rows, exclude_payment_types=("Membership",)
        )
    assert float(feats.loc["1", "total_gift_amount"]) == 10.0


def test_currency_formatted_amounts_parse():
    rows = [{"Payer": "1", "Payment date": "2025-01-01",
             "Amount": "£1,250.00", "Paid?": "Yes", "Type": "Donation"}]
    feats = beacon_payments_to_features(rows)
    assert float(feats.loc["1", "total_gift_amount"]) == 1250.0


def test_dayfirst_reads_uk_dates():
    rows = [{"Payer": "1", "Payment date": "03/01/2025",
             "Amount": "100.00", "Paid?": "Yes", "Type": "Donation"}]
    feats = beacon_payments_to_features(
        rows, reference_date="2025-01-10", dayfirst=True
    )
    assert int(feats.loc["1", "recency_days"]) == 7


def test_schema_and_dtypes(payments):
    feats = beacon_payments_to_features(payments)
    assert list(feats.columns) == list(_FEATURE_DTYPES)
    assert feats.index.name == "contact_id"


def test_fund_feeds_distinct_financial_types(payments):
    feats = beacon_payments_to_features(payments)
    assert int(feats.loc["88", "distinct_financial_types"]) == 3


def test_beacon_drops_unticked_paid_rows():
    rows = [
        {"Payer": "1", "Payment date": "2025-01-01", "Amount": "100",
         "Paid?": "No", "Amount refunded": ""},
        {"Payer": "2", "Payment date": "2025-01-02", "Amount": "50",
         "Paid?": "Yes", "Amount refunded": ""},
    ]
    out = beacon_payments_to_features(rows)
    assert list(out.index) == ["2"]
    assert float(out.loc["2", "total_gift_amount"]) == 50.0


def test_beacon_float_paid_one_is_kept_and_zero_or_nan_dropped():
    rows = [
        {"Payer": "1", "Payment date": "2025-01-01", "Amount": "100",
         "Paid?": 1.0, "Amount refunded": ""},
        {"Payer": "2", "Payment date": "2025-01-02", "Amount": "100",
         "Paid?": 0.0, "Amount refunded": ""},
        {"Payer": "3", "Payment date": "2025-01-03", "Amount": "100",
         "Paid?": float("nan"), "Amount refunded": ""},
    ]
    out = beacon_payments_to_features(rows)
    assert list(out.index) == ["1"]
    assert float(out.loc["1", "total_gift_amount"]) == 100.0


def test_beacon_full_and_partial_refunds():
    rows = [
        {"Payer": "1", "Payment date": "2025-01-01", "Amount": "100",
         "Paid?": "Yes", "Amount refunded": "100"},
        {"Payer": "2", "Payment date": "2025-01-02", "Amount": "100",
         "Paid?": "Yes", "Amount refunded": "40"},
    ]
    out = beacon_payments_to_features(rows)
    assert list(out.index) == ["2"]
    assert float(out.loc["2", "total_gift_amount"]) == 60.0


def test_beacon_missing_paid_column_warns():
    rows = [
        {"Payer": "1", "Payment date": "2025-01-01", "Amount": "100"},
    ]
    with pytest.warns(UserWarning, match="Paid\\?"):
        out = beacon_payments_to_features(rows)
    assert float(out.loc["1", "total_gift_amount"]) == 100.0


def test_carries_identity_fields(payments):
    feats = beacon_payments_to_features(payments)
    assert feats.loc["88", "constituent_email"] == "ada@example.org.uk"
    assert feats.loc["88", "first_name"] == "Ada"
    assert feats.loc["88", "last_name"] == "Lovelace"


def test_empty_input_returns_a_typed_empty_frame():
    feats = beacon_payments_to_features([])
    assert feats.empty
    assert list(feats.columns) == list(_FEATURE_DTYPES)


def test_every_row_filtered_out_returns_a_typed_empty_frame():
    rows = [{"Payer": "1", "Payment date": "2025-01-01",
             "Amount": "50.00", "Paid?": "Yes", "Type": "Membership"}]
    feats = beacon_payments_to_features(
        rows, exclude_payment_types=("Membership",)
    )
    assert feats.empty
    assert list(feats.columns) == list(_FEATURE_DTYPES)
    assert feats.index.name == "contact_id"


def test_missing_required_column_names_the_beacon_fields():
    rows = [{"Payer": "1", "Type": "Donation"}]
    with pytest.raises(KeyError) as excinfo:
        beacon_payments_to_features(rows)
    message = str(excinfo.value)
    assert "Beacon" in message
    assert "Payment date" in message
    assert "CiviCRM" not in message


def test_read_single_csv(tmp_path):
    path = tmp_path / "payments.csv"
    path.write_text(
        _export(
            _row("88", "2025-01-10", "100.00", "Donation"),
            _row("88", "2025-02-10", "50.00", "Donation"),
        )
    )
    raw = read_beacon_payments(path)
    assert len(raw) == 2
    feats = beacon_payments_to_features(raw)
    assert float(feats.loc["88", "total_gift_amount"]) == 150.0


def test_read_directory_concatenates(tmp_path):
    (tmp_path / "jan.csv").write_text(
        _export(_row("88", "2025-01-10", "100.00", "Donation"))
    )
    (tmp_path / "feb.csv").write_text(
        _export(_row("88", "2025-02-10", "250.00", "Donation"))
    )
    feats = beacon_payments_to_features(read_beacon_payments(tmp_path))
    assert float(feats.loc["88", "total_gift_amount"]) == 350.0