"""
Tests for the ``dayfirst`` option on the gift readers and the CLI.
"""

import warnings

import pandas as pd
import pytest

from philanthropy.cli import _build_parser, main
from philanthropy.ingest import (
    GIFT_SOURCES,
    civicrm_contributions_to_features,
    read_gift_rows,
    read_gifts,
)
from philanthropy.ingest._civicrm import _to_datetime


def _rows(*dates):
    return [{"contact_id": "1", "receive_date": d, "total_amount": "10"} for d in dates]


def test_dayfirst_reads_03_01_as_january_3():
    feats = civicrm_contributions_to_features(
        _rows("03/01/2025"), statuses=None, dayfirst=True
    )
    assert feats.loc["1", "first_gift_date"] == pd.Timestamp("2025-01-03")


def test_default_still_reads_03_01_as_march_1():
    feats = civicrm_contributions_to_features(_rows("03/01/2025"), statuses=None)
    assert feats.loc["1", "first_gift_date"] == pd.Timestamp("2025-03-01")


def test_dayfirst_leaves_iso_dates_alone():
    feats = civicrm_contributions_to_features(
        _rows("2025-01-03", "2025-02-03 10:00:00"), statuses=None, dayfirst=True
    )
    assert feats.loc["1", "first_gift_date"] == pd.Timestamp("2025-01-03")
    assert feats.loc["1", "last_gift_date"] == pd.Timestamp("2025-02-03 10:00:00")


def test_dayfirst_warns_on_month_above_12():
    with pytest.warns(UserWarning, match="second field above 12"):
        _to_datetime(pd.Series(["03/01/2025", "01/13/2025"]), dayfirst=True)


def test_default_warning_points_at_dayfirst():
    with pytest.warns(UserWarning, match="dayfirst=True"):
        _to_datetime(pd.Series(["13/01/2025"]))


def test_no_warning_when_the_reading_fits():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _to_datetime(pd.Series(["13/01/2025", "03/01/2025"]), dayfirst=True)
        _to_datetime(pd.Series(["01/13/2025", "03/01/2025"]))


@pytest.mark.parametrize("source", GIFT_SOURCES)
def test_every_source_accepts_dayfirst(source):
    header = {
        "civicrm": {"contact_id": "1", "receive_date": "03/01/2025", "total_amount": "5", "contribution_status": "Completed"},
        "raisers_edge": {"Constituent ID": "1", "Gift Date": "03/01/2025", "Gift Amount": "5", "Gift Type": "Cash"},
        "npsp": {"Account ID": "1", "Close Date": "03/01/2025", "Amount": "5", "Stage": "Closed Won"},
        "nonprofit_cloud": {"Donor ID": "1", "Transaction Date": "03/01/2025", "Current Amount": "5", "Status": "Paid"},
        "bloomerang": {"Account Number": "1", "Date": "03/01/2025", "Amount": "5", "Transaction Type": "Donation"},
        "donorperfect": {"Donor ID": "1", "Gift Date": "03/01/2025", "Gift Amount": "5", "Record Type": "G"},
        "blackbaud_crm": {"Constituent ID": "1", "Date": "03/01/2025", "Amount": "5", "Revenue Type": "Payment"},
        "little_green_light": {"LGL Constituent ID": "1", "Gift date": "03/01/2025", "Amount": "5", "Gift type": "Gift"},
        "ellucian_advance": {"Entity ID": "1", "Date": "03/01/2025", "Legal": "5", "Type": "Outright Gift"},
        "neon": {"Account ID": "1", "Donation Date": "03/01/2025", "Donation Amount": "5", "Donation Type": "Donation"},
        "virtuous": {"contactId": "1", "giftDate": "03/01/2025", "amount": "5", "giftType": "Cash"},
        "givebutter": {"Contact ID": "1", "Transaction Date (UTC)": "03/01/2025", "Amount": "5", "Status Friendly": "succeeded"},
            "beacon": {"Payer": "1", "Payment date": "03/01/2025", "Amount": "5", "Type": "Donation"},
    }[source]
    feats = read_gifts([header], source=source, dayfirst=True)
    assert feats.iloc[0]["first_gift_date"] == pd.Timestamp("2025-01-03")
    rows = read_gift_rows([header], source=source, dayfirst=True)
    assert rows.loc[0, "gift_date"] == pd.Timestamp("2025-01-03")


def test_read_gift_rows_defaults_to_month_first():
    rows = read_gift_rows(
        [{"contact_id": "1", "receive_date": "03/01/2025", "total_amount": "5",
          "contribution_status": "Completed"}],
        source="civicrm",
    )
    assert rows.loc[0, "gift_date"] == pd.Timestamp("2025-03-01")


def test_cli_check_accepts_dayfirst(tmp_path, capsys):
    from philanthropy.datasets import make_donor_panel

    gifts = make_donor_panel(n_donors=400, n_years=5, random_state=0)["gifts"]
    path = tmp_path / "gifts.csv"
    out = gifts.rename(columns={
        "donor_id": "Constituent ID", "gift_date": "Gift Date", "gift_amount": "Gift Amount",
    })[["Constituent ID", "Gift Date", "Gift Amount"]].assign(**{"Gift Type": "Cash"})
    out["Gift Date"] = pd.to_datetime(out["Gift Date"]).dt.strftime("%d/%m/%Y")
    out.to_csv(path, index=False)
    main(["check", "--task", "lapse", "--source", "raisers_edge", "--data", str(path), "--dayfirst"])
    assert capsys.readouterr().out.startswith("verdict:")


def test_cli_features_dayfirst_reads_day_first(tmp_path, capsys):
    path = tmp_path / "gifts.csv"
    path.write_text("Constituent ID,Gift Date,Gift Amount,Gift Type\n1,03/01/2025,5,Cash\n")
    main(["features", "--source", "raisers_edge", "--data", str(path), "--dayfirst"])
    assert "2025-01-03" in capsys.readouterr().out
    main(["features", "--source", "raisers_edge", "--data", str(path)])
    assert "2025-03-01" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["features", "check", "train"])
def test_dayfirst_flag_is_on_features_check_and_train(command):
    parser = _build_parser()
    base = {
        "features": ["features", "--source", "civicrm", "--data", "x.csv"],
        "check": ["check", "--task", "lapse", "--source", "civicrm", "--data", "x.csv"],
        "train": ["train", "--data", "x.csv", "--out", "o"],
    }[command]
    assert parser.parse_args(base).dayfirst is False
    assert parser.parse_args(base + ["--dayfirst"]).dayfirst is True
