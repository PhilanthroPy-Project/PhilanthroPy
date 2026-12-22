"""
tests/test_read_gifts.py
Tests for philanthropy.ingest.read_gifts, the preset-registry entry point
over the CiviCRM, Raiser's Edge, Blackbaud CRM, NPSP, Nonprofit Cloud,
Bloomerang and DonorPerfect gift bridges.

The point of this module is that `read_gifts(x, source=name)` is exactly
equivalent to calling that source's own reader-and-aggregator pair directly;
each preset's own filtering behaviour is already covered by tests/test_civicrm.py,
tests/test_raisers_edge.py, tests/test_blackbaud_crm.py, tests/test_npsp.py,
tests/test_nonprofit_cloud.py, tests/test_bloomerang.py and tests/test_donorperfect.py.
"""

import pandas as pd
import pytest

from philanthropy.ingest import (
    GIFT_SOURCES,
    beacon_payments_to_features,
    blackbaud_crm_revenue_to_features,
    bloomerang_transactions_to_features,
    civicrm_contributions_to_features,
    donorperfect_gifts_to_features,
    ellucian_advance_gifts_to_features,
    givebutter_transactions_to_features,
    little_green_light_gifts_to_features,
    neon_donations_to_features,
    nonprofit_cloud_gifts_to_features,
    npsp_opportunities_to_features,
    raisers_edge_gifts_to_features,
    read_beacon_payments,
    read_blackbaud_crm_revenue,
    read_bloomerang_transactions,
    read_civicrm_contributions,
    read_donorperfect_gifts,
    read_ellucian_advance_gifts,
    read_gifts,
    read_givebutter_transactions,
    read_little_green_light_gifts,
    read_neon_donations,
    read_nonprofit_cloud_gifts,
    read_npsp_opportunities,
    read_raisers_edge_gifts,
    read_virtuous_gifts,
    virtuous_gifts_to_features,
)


def _write_csv(tmp_path, header, *rows):
    path = tmp_path / "gifts.csv"
    path.write_text("\n".join((header,) + rows) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Path input: read_gifts matches the two-step reader + aggregator call
# --------------------------------------------------------------------------- #
def test_civicrm_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Contact ID,Contribution Date,Total Amount,Contribution Status",
        "101,2025-01-15,250.00,Completed",
    )
    via_registry = read_gifts(path, source="civicrm")
    direct = civicrm_contributions_to_features(read_civicrm_contributions(path))
    pd.testing.assert_frame_equal(via_registry, direct)

def test_beacon_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Payer,Payment date,Amount,Type",
        "88,2025-01-10,100.00,Donation",
        "88,2025-02-10,50.00,Membership",
    )
    via_registry = read_gifts(path, source="beacon")
    direct = beacon_payments_to_features(read_beacon_payments(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_beacon_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Payer": "88", "Payment date": "2025-01-10",
         "Amount": "100.00", "Type": "Donation"},
        {"Payer": "88", "Payment date": "2025-02-10",
         "Amount": "50.00", "Type": "Membership"},
    ]
    default = read_gifts(rows, source="beacon")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0 + 50.0
    filtered = read_gifts(
        rows, source="beacon", exclude_payment_types=("Membership",)
    )
    assert float(filtered.loc["88", "total_gift_amount"]) == 100.0
def test_raisers_edge_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Constituent ID,Gift Date,Gift Amount,Gift Type",
        "88,2025-01-10,1200.00,Pledge",
        "88,2025-02-10,100.00,Pay-Cash",
    )
    via_registry = read_gifts(path, source="raisers_edge")
    direct = raisers_edge_gifts_to_features(read_raisers_edge_gifts(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_blackbaud_crm_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Constituent ID,Date,Amount,Revenue Type",
        "88,2025-01-10,1200.00,Payment",
        "88,2025-02-10,100.00,Pledge",
    )
    via_registry = read_gifts(path, source="blackbaud_crm")
    direct = blackbaud_crm_revenue_to_features(read_blackbaud_crm_revenue(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_npsp_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Account ID,Close Date,Amount,Stage",
        "88,2025-01-10,100.00,Pledged",
        "88,2025-02-10,100.00,Closed Won",
    )
    via_registry = read_gifts(path, source="npsp")
    direct = npsp_opportunities_to_features(read_npsp_opportunities(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_nonprofit_cloud_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Donor ID,Transaction Date,Current Amount,Status",
        "88,2025-01-10,100.00,Unpaid",
        "88,2025-02-10,100.00,Paid",
    )
    via_registry = read_gifts(path, source="nonprofit_cloud")
    direct = nonprofit_cloud_gifts_to_features(read_nonprofit_cloud_gifts(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_bloomerang_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Account Number,Date,Amount,Transaction Type",
        "88,2025-01-10,1200.00,Pledge",
        "88,2025-02-10,100.00,PledgePayment",
    )
    via_registry = read_gifts(path, source="bloomerang")
    direct = bloomerang_transactions_to_features(read_bloomerang_transactions(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_donorperfect_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Donor ID,Gift Date,Gift Amount,Record Type",
        "88,2025-01-10,1200.00,P",
        "88,2025-02-10,100.00,G",
    )
    via_registry = read_gifts(path, source="donorperfect")
    direct = donorperfect_gifts_to_features(read_donorperfect_gifts(path))
    pd.testing.assert_frame_equal(via_registry, direct)


# --------------------------------------------------------------------------- #
# In-memory input: no file read, straight to the aggregator
# --------------------------------------------------------------------------- #
def test_dataframe_input_skips_reading_and_goes_straight_to_the_aggregator():
    df = pd.DataFrame(
        [{"Account ID": "7", "Close Date": "2025-05-01",
          "Amount": "300.00", "Stage": "Closed Won"}]
    )
    via_registry = read_gifts(df, source="npsp")
    direct = npsp_opportunities_to_features(df)
    pd.testing.assert_frame_equal(via_registry, direct)


def test_iterable_of_mappings_input():
    rows = [
        {"Contact ID": "101", "Contribution Date": "2025-01-15",
         "Total Amount": "250.00", "Contribution Status": "Completed"},
    ]
    via_registry = read_gifts(rows, source="civicrm")
    direct = civicrm_contributions_to_features(rows)
    pd.testing.assert_frame_equal(via_registry, direct)


# --------------------------------------------------------------------------- #
# Unknown source
# --------------------------------------------------------------------------- #
def test_unknown_source_raises_a_clear_error():
    with pytest.raises(ValueError, match="salesforce_classic"):
        read_gifts([], source="salesforce_classic")


def test_gift_sources_lists_every_preset():
    assert set(GIFT_SOURCES) == {
        "beacon",
        "civicrm",
        "raisers_edge",
        "npsp",
        "nonprofit_cloud",
        "bloomerang",
        "donorperfect",
        "blackbaud_crm",
        "little_green_light",
        "ellucian_advance",
        "neon",
        "givebutter",
        "virtuous",
    }


# --------------------------------------------------------------------------- #
# kwarg passthrough to the underlying aggregator
# --------------------------------------------------------------------------- #
def test_source_specific_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Account ID": "88", "Close Date": "2025-01-10", "Amount": "100.00",
         "Stage": "Pledged"},
        {"Account ID": "88", "Close Date": "2025-02-10", "Amount": "100.00",
         "Stage": "Closed Won"},
    ]
    # Default keeps Closed Won only: the Pledged row does not count.
    default = read_gifts(rows, source="npsp")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    # include_stages=None disables the filter and sums both rows.
    unfiltered = read_gifts(rows, source="npsp", include_stages=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 200.0


def test_nonprofit_cloud_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Donor ID": "88", "Transaction Date": "2025-01-10",
         "Current Amount": "100.00", "Status": "Unpaid"},
        {"Donor ID": "88", "Transaction Date": "2025-02-10",
         "Current Amount": "100.00", "Status": "Paid"},
    ]
    # Default keeps Paid only: the Unpaid row does not count.
    default = read_gifts(rows, source="nonprofit_cloud")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    # include_statuses=None disables the filter and sums both rows.
    unfiltered = read_gifts(rows, source="nonprofit_cloud", include_statuses=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 200.0


def test_bloomerang_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Account Number": "88", "Date": "2025-01-10", "Amount": "1200.00",
         "Transaction Type": "Pledge"},
        {"Account Number": "88", "Date": "2025-02-10", "Amount": "100.00",
         "Transaction Type": "PledgePayment"},
    ]
    # Default excludes the Pledge; only the payment counts.
    default = read_gifts(rows, source="bloomerang")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    # exclude_entry_types=None disables the filter and sums both rows.
    unfiltered = read_gifts(rows, source="bloomerang", exclude_entry_types=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 1300.0


def test_donorperfect_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Donor ID": "88", "Gift Date": "2025-01-10", "Gift Amount": "1200.00",
         "Record Type": "P"},
        {"Donor ID": "88", "Gift Date": "2025-02-10", "Gift Amount": "100.00",
         "Record Type": "G"},
    ]
    # Default excludes the Pledge; only the gift counts.
    default = read_gifts(rows, source="donorperfect")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    # exclude_record_types=None disables the filter and sums both rows.
    unfiltered = read_gifts(rows, source="donorperfect", exclude_record_types=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 1300.0


def test_blackbaud_crm_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Constituent ID": "88", "Date": "2025-01-10", "Amount": "1200.00",
         "Revenue Type": "Pledge"},
        {"Constituent ID": "88", "Date": "2025-02-10", "Amount": "100.00",
         "Revenue Type": "Payment"},
    ]
    # Default keeps the Payment row only: the Pledge row does not count.
    default = read_gifts(rows, source="blackbaud_crm")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    # include_revenue_types=None disables the filter and sums both rows.
    unfiltered = read_gifts(rows, source="blackbaud_crm", include_revenue_types=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 1300.0


def test_little_green_light_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "LGL Constituent ID,Gift date,Amount,Gift type",
        "88,2025-01-10,1200.00,Pledge",
        "88,2025-02-10,100.00,Gift",
    )
    via_registry = read_gifts(path, source="little_green_light")
    direct = little_green_light_gifts_to_features(
        read_little_green_light_gifts(path)
    )
    pd.testing.assert_frame_equal(via_registry, direct)


def test_little_green_light_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {
            "LGL Constituent ID": "88",
            "Gift date": "2025-01-10",
            "Amount": "1200.00",
            "Gift type": "Pledge",
        },
        {
            "LGL Constituent ID": "88",
            "Gift date": "2025-02-10",
            "Amount": "100.00",
            "Gift type": "Gift",
        },
    ]

    # Default excludes the pledge; only the received gift counts.
    default = read_gifts(rows, source="little_green_light")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0

    # None disables the pledge filter and sums both rows.
    unfiltered = read_gifts(
        rows,
        source="little_green_light",
        exclude_gift_types=None,
    )
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 1300.0



def test_ellucian_advance_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Entity ID,Date,Legal,Type",
        "88,01/10/2025 #0001234,1200.00,Straight Pledge (Primary)",
        "88,02/10/2025 #0001301,100.00,Pledge Payment (Primary)",
    )
    via_registry = read_gifts(path, source="ellucian_advance")
    direct = ellucian_advance_gifts_to_features(
        read_ellucian_advance_gifts(path)
    )
    pd.testing.assert_frame_equal(via_registry, direct)


def test_ellucian_advance_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Entity ID": "88", "Date": "01/10/2025 #0001234", "Legal": "1200.00",
         "Type": "Straight Pledge (Primary)"},
        {"Entity ID": "88", "Date": "02/10/2025 #0001301", "Legal": "100.00",
         "Type": "Pledge Payment (Primary)"},
    ]
    default = read_gifts(rows, source="ellucian_advance")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    unfiltered = read_gifts(
        rows, source="ellucian_advance", exclude_transaction_types=None
    )
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 1300.0


def test_neon_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Account ID,Donation Date,Donation Amount,Donation Type",
        "88,2025-01-10,1200.00,Pledge",
        "88,2025-02-10,100.00,Pledge Payment",
    )
    via_registry = read_gifts(path, source="neon")
    direct = neon_donations_to_features(read_neon_donations(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_neon_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Account ID": "88", "Donation Date": "2025-01-10",
         "Donation Amount": "1200.00", "Donation Type": "Pledge"},
        {"Account ID": "88", "Donation Date": "2025-02-10",
         "Donation Amount": "100.00", "Donation Type": "Pledge Payment"},
    ]
    default = read_gifts(rows, source="neon")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    unfiltered = read_gifts(rows, source="neon", exclude_donation_types=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 1300.0


def test_givebutter_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "Contact ID,Transaction Date (UTC),Amount,Status Friendly",
        "7,2025-01-10,50.00,succeeded",
        "7,2025-02-10,50.00,failed",
    )
    via_registry = read_gifts(path, source="givebutter")
    direct = givebutter_transactions_to_features(read_givebutter_transactions(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_givebutter_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"Contact ID": "7", "Transaction Date (UTC)": "2025-01-10",
         "Amount": "50.00", "Status Friendly": "succeeded"},
        {"Contact ID": "7", "Transaction Date (UTC)": "2025-02-10",
         "Amount": "50.00", "Status Friendly": "failed"},
    ]
    default = read_gifts(rows, source="givebutter")
    assert float(default.loc["7", "total_gift_amount"]) == 50.0
    unfiltered = read_gifts(rows, source="givebutter", include_statuses=None)
    assert float(unfiltered.loc["7", "total_gift_amount"]) == 100.0
def test_virtuous_path_matches_direct_call(tmp_path):
    path = _write_csv(
        tmp_path,
        "contactId,giftDate,amount,giftType",
        "88,2025-01-10,100.00,Cash",
        "88,2025-02-10,-100.00,Reversing Transaction",
    )
    via_registry = read_gifts(path, source="virtuous")
    direct = virtuous_gifts_to_features(read_virtuous_gifts(path))
    pd.testing.assert_frame_equal(via_registry, direct)


def test_virtuous_kwarg_reaches_the_underlying_aggregator():
    rows = [
        {"contactId": "88", "giftDate": "2025-01-10",
         "amount": "100.00", "giftType": "Cash"},
        {"contactId": "88", "giftDate": "2025-02-10",
         "amount": "-100.00", "giftType": "Reversing Transaction"},
    ]
    default = read_gifts(rows, source="virtuous")
    assert float(default.loc["88", "total_gift_amount"]) == 100.0
    unfiltered = read_gifts(rows, source="virtuous", exclude_gift_types=None)
    assert float(unfiltered.loc["88", "total_gift_amount"]) == 0.0
