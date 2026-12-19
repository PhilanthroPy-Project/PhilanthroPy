"""The in-browser check page runs philanthropy._try; pin it to the CLI."""

import pytest

from philanthropy._try import run_check_from_csv_text, sample_gift_export_csv
from philanthropy.cli import main


@pytest.fixture(scope="module")
def sample_csv():
    return sample_gift_export_csv()


def test_try_page_runner_matches_cli(sample_csv, tmp_path, capsys):
    path = tmp_path / "gifts.csv"
    path.write_text(sample_csv, encoding="utf-8")
    main(["check", "--task", "lapse", "--source", "civicrm",
          "--data", str(path)])
    cli_out = capsys.readouterr().out
    page_out = run_check_from_csv_text(sample_csv, "civicrm", "lapse", 7)
    assert page_out + "\n" == cli_out
    assert page_out.startswith("verdict: ")


def test_try_page_runner_honours_fiscal_year_start(sample_csv, tmp_path, capsys):
    path = tmp_path / "gifts.csv"
    path.write_text(sample_csv, encoding="utf-8")
    main(["check", "--task", "lapse", "--source", "civicrm",
          "--data", str(path), "--fiscal-year-start", "1"])
    cli_out = capsys.readouterr().out
    assert run_check_from_csv_text(
        sample_csv, "civicrm", "lapse", 1) + "\n" == cli_out


def test_try_page_runner_says_what_is_missing():
    with pytest.raises(ValueError, match="missing"):
        run_check_from_csv_text("a,b\n1,2\n", "civicrm", "lapse")


def test_try_page_runner_rejects_unknown_source(sample_csv):
    with pytest.raises(ValueError, match="Unknown source"):
        run_check_from_csv_text(sample_csv, "nope", "lapse")
