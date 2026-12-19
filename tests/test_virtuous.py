"""
Tests for the philanthropy.ingest Virtuous gift bridge.
"""

import warnings

import pandas as pd
import pytest

from philanthropy.ingest import (
    DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES,
    read_virtuous_gifts,
    virtuous_gifts_to_features,
)
from philanthropy.ingest._civicrm import _FEATURE_DTYPES


def _gift(contact, date, amount, gift_type="Cash", **extra):
    return {"contactId": contact, "giftDate": date, "amount": amount,
            "giftType": gift_type, **extra}


@pytest.fixture
def gifts():
    return [
        _gift("88", "2025-01-10", "100.00", currencyCode="USD"),
        _gift("88", "2025-02-10", "-100.00", "Reversing Transaction",
              currencyCode="USD"),
        _gift("88", "2025-03-10", "50.00", "EFT", currencyCode="USD"),
    ]


def test_reversing_transaction_is_excluded_by_default(gifts):
    feats = virtuous_gifts_to_features(gifts)
    assert float(feats.loc["88", "total_gift_amount"]) == 150.0
    assert int(feats.loc["88", "gift_count"]) == 2


@pytest.mark.parametrize(
    "gift_type",
    ["Reversing Transaction", "reversing transaction", "ReversingTransaction",
     "  REVERSING_TRANSACTION "],
)
def test_exclusion_matching_ignores_case_spacing_and_punctuation(gift_type):
    rows = [_gift("1", "2025-01-01", "-25.00", gift_type),
            _gift("1", "2025-01-02", "25.00")]
    feats = virtuous_gifts_to_features(rows)
    assert float(feats.loc["1", "total_gift_amount"]) == 25.0


@pytest.mark.parametrize(
    "gift_type", ["Cash", "EFT", "Credit", "Stock", "NonCash", "Other"]
)
def test_every_other_documented_gift_type_is_kept(gift_type):
    feats = virtuous_gifts_to_features([_gift("1", "2025-01-01", "10", gift_type)])
    assert float(feats.loc["1", "total_gift_amount"]) == 10.0


def test_default_set_is_documented_and_overridable(gifts):
    assert DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES == ("Reversing Transaction",)
    custom = virtuous_gifts_to_features(gifts, exclude_gift_types=("EFT",))
    assert float(custom.loc["88", "total_gift_amount"]) == 0.0


@pytest.mark.parametrize("disabled", [None, ()])
def test_none_or_empty_keeps_every_row(gifts, disabled):
    feats = virtuous_gifts_to_features(gifts, exclude_gift_types=disabled)
    assert float(feats.loc["88", "total_gift_amount"]) == 50.0
    assert int(feats.loc["88", "gift_count"]) == 3


def test_missing_gift_type_column_warns():
    rows = [{"contactId": "1", "giftDate": "2025-01-01", "amount": "10"}]
    with pytest.warns(UserWarning, match="no gift type column"):
        feats = virtuous_gifts_to_features(rows)
    assert float(feats.loc["1", "total_gift_amount"]) == 10.0


def test_disabling_the_filter_does_not_warn_about_a_missing_type_column():
    rows = [{"contactId": "1", "giftDate": "2025-01-01", "amount": "10"}]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        virtuous_gifts_to_features(rows, exclude_gift_types=None)


def test_api_and_warehouse_names_agree(gifts):
    warehouse = [
        {"CONTACT_KEY": g["contactId"], "GIFT_DATE_UTC": g["giftDate"],
         "AMOUNT": g["amount"], "GIFT_TYPE": g["giftType"],
         "CURRENCY_CODE": g["currencyCode"]}
        for g in gifts
    ]
    pd.testing.assert_frame_equal(
        virtuous_gifts_to_features(gifts), virtuous_gifts_to_features(warehouse)
    )


def test_currency_formatted_amounts_parse():
    feats = virtuous_gifts_to_features([_gift("1", "2025-01-01", "$1,250.00")])
    assert float(feats.loc["1", "total_gift_amount"]) == 1250.0


def test_schema_and_dtypes(gifts):
    feats = virtuous_gifts_to_features(gifts)
    assert list(feats.columns) == list(_FEATURE_DTYPES)
    assert feats.index.name == "contact_id"


def test_empty_input_returns_a_typed_empty_frame():
    feats = virtuous_gifts_to_features([])
    assert feats.empty
    assert list(feats.columns) == list(_FEATURE_DTYPES)


def test_every_row_filtered_out_returns_a_typed_empty_frame():
    feats = virtuous_gifts_to_features(
        [_gift("1", "2025-01-01", "-5", "Reversing Transaction")]
    )
    assert feats.empty
    assert list(feats.columns) == list(_FEATURE_DTYPES)


def test_missing_required_column_names_the_virtuous_fields():
    with pytest.raises(KeyError) as excinfo:
        virtuous_gifts_to_features([{"contactId": "1", "giftType": "Cash"}])
    message = str(excinfo.value)
    assert "Virtuous" in message and "giftDate" in message
    assert "CiviCRM" not in message


def test_read_single_csv_and_directory(tmp_path):
    header = "contactId,giftDate,amount,giftType\n"
    (tmp_path / "jan.csv").write_text(header + "88,2025-01-10,100.00,Cash\n")
    (tmp_path / "feb.csv").write_text(
        header + "88,2025-02-10,-100.00,Reversing Transaction\n"
        "88,2025-02-11,250.00,Credit\n"
    )
    assert len(read_virtuous_gifts(tmp_path / "jan.csv")) == 1
    feats = virtuous_gifts_to_features(read_virtuous_gifts(tmp_path))
    assert float(feats.loc["88", "total_gift_amount"]) == 350.0
