"""
Tests for the philanthropy.ingest Givebutter transactions bridge.
"""

import warnings

import pytest

from philanthropy.cli import main
from philanthropy.ingest import (
    DEFAULT_INCLUDED_GIVEBUTTER_STATUSES,
    givebutter_transactions_to_features,
    read_givebutter_transactions,
)
from philanthropy.ingest._civicrm import _FEATURE_DTYPES


def _tx(contact, date, amount, status="succeeded", **extra):
    return {"Contact ID": contact, "Transaction Date (UTC)": date,
            "Amount": amount, "Status Friendly": status, **extra}


def _total(rows, donor, **kw):
    return float(givebutter_transactions_to_features(rows, **kw).loc[donor, "total_gift_amount"])


def test_only_succeeded_is_counted_by_default():
    rows = [_tx("7", "2025-01-01", "50", s)
            for s in ("succeeded", "authorized", "canceled", "failed")]
    assert _total(rows, "7") == 50.0


@pytest.mark.parametrize("status", ["Succeeded", "SUCCEEDED", "  succeeded "])
def test_status_matching_ignores_case_and_spacing(status):
    assert _total([_tx("7", "2025-01-01", "50", status)], "7") == 50.0


def test_default_set_is_documented_and_overridable():
    assert DEFAULT_INCLUDED_GIVEBUTTER_STATUSES == ("succeeded",)
    rows = [_tx("7", "2025-01-01", "50"), _tx("7", "2025-01-02", "5", "authorized")]
    assert _total(rows, "7", include_statuses=("authorized",)) == 5.0


@pytest.mark.parametrize("disabled", [None, ()])
def test_none_or_empty_keeps_every_row(disabled):
    rows = [_tx("7", "2025-01-01", "50"), _tx("7", "2025-01-02", "5", "failed")]
    assert _total(rows, "7", include_statuses=disabled) == 55.0


def test_missing_status_column_warns_and_none_does_not():
    rows = [{"Contact ID": "7", "Transaction Date (UTC)": "2025-01-01", "Amount": "50"}]
    with pytest.warns(UserWarning, match="no status column"):
        assert _total(rows, "7") == 50.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        givebutter_transactions_to_features(rows, include_statuses=None)


def test_contact_id_is_the_donor_key_when_present():
    rows = [_tx("7", "2025-01-01", "10", Email="a@x.org"),
            _tx("7", "2025-01-02", "10", Email="other@x.org")]
    feats = givebutter_transactions_to_features(rows)
    assert list(feats.index) == ["7"]
    assert int(feats.loc["7", "gift_count"]) == 2


def test_email_is_the_fallback_key_stripped_and_lowercased():
    rows = [_tx("", "2025-01-01", "10", Email=" Ada@X.org "),
            _tx("", "2025-01-02", "15", Email="ada@x.org"),
            _tx("7", "2025-01-03", "20", Email="ada@x.org")]
    feats = givebutter_transactions_to_features(rows)
    assert sorted(feats.index) == ["7", "ada@x.org"]
    assert float(feats.loc["ada@x.org", "total_gift_amount"]) == 25.0


def test_two_emails_for_one_person_count_as_two_donors():
    rows = [_tx("", "2025-01-01", "10", Email="ada@home.org"),
            _tx("", "2025-01-02", "10", Email="ada@work.org")]
    assert len(givebutter_transactions_to_features(rows)) == 2


def test_email_alone_is_enough_when_there_is_no_contact_id_column():
    rows = [{"Email": "A@x.org", "Transaction Date (UTC)": "2025-01-01",
             "Amount": "10", "Status Friendly": "succeeded"}]
    assert _total(rows, "a@x.org") == 10.0


def test_amount_is_gross_not_donated_or_payout():
    rows = [_tx("7", "2025-01-01", "100.00", Fee="3.20", Donated="96.80",
                Payout="96.80")]
    assert _total(rows, "7") == 100.0


def test_api_field_names_are_accepted():
    rows = [{"contact_id": "7", "transacted_at": "2025-01-01T10:00:00Z",
             "amount": "50", "status": "succeeded", "email": "a@x.org"},
            {"contact_id": "7", "transacted_at": "2025-01-02T10:00:00Z",
             "amount": "9", "status": "failed", "email": "a@x.org"}]
    assert _total(rows, "7") == 50.0


def test_currency_formatted_amounts_parse():
    assert _total([_tx("7", "2025-01-01", "$1,250.00")], "7") == 1250.0


def test_schema_and_dtypes():
    feats = givebutter_transactions_to_features([_tx("7", "2025-01-01", "5")])
    assert list(feats.columns) == list(_FEATURE_DTYPES)
    assert feats.index.name == "contact_id"


def test_empty_and_fully_filtered_input_give_a_typed_empty_frame():
    for rows in ([], [_tx("7", "2025-01-01", "5", "failed")]):
        feats = givebutter_transactions_to_features(rows)
        assert feats.empty
        assert list(feats.columns) == list(_FEATURE_DTYPES)


def test_missing_required_column_names_the_givebutter_fields():
    with pytest.raises(KeyError) as excinfo:
        givebutter_transactions_to_features([{"Contact ID": "7", "Amount": "5"}])
    message = str(excinfo.value)
    assert "Givebutter" in message and "Transaction Date (UTC)" in message
    assert "CiviCRM" not in message


def test_read_csv_and_directory(tmp_path):
    header = "Contact ID,Transaction Date (UTC),Amount,Status Friendly\n"
    (tmp_path / "a.csv").write_text(header + "7,2025-01-10,100.00,succeeded\n")
    (tmp_path / "b.csv").write_text(
        header + "7,2025-02-10,40.00,failed\n7,2025-02-11,10.00,succeeded\n")
    assert len(read_givebutter_transactions(tmp_path / "a.csv")) == 1
    feats = givebutter_transactions_to_features(read_givebutter_transactions(tmp_path))
    assert float(feats.loc["7", "total_gift_amount"]) == 110.0


def test_givebutter_check_runs_end_to_end(tmp_path, capsys):
    from philanthropy.datasets import make_donor_panel

    gifts = make_donor_panel(n_donors=400, n_years=5, random_state=0)["gifts"]
    path = tmp_path / "transactions.csv"
    out = gifts.rename(columns={
        "donor_id": "Contact ID", "gift_date": "Transaction Date (UTC)",
        "gift_amount": "Amount",
    })[["Contact ID", "Transaction Date (UTC)", "Amount"]]
    out["Status Friendly"] = "succeeded"
    out.to_csv(path, index=False)
    main(["check", "--task", "lapse", "--source", "givebutter", "--data", str(path)])
    assert capsys.readouterr().out.startswith("verdict:")
