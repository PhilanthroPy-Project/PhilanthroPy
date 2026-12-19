"""tests/test_report.py: the HTML call list behind `philanthropy report`."""

import html
import re

import pandas as pd

from philanthropy._report import reason_sentences, render_report
from philanthropy.cli import main
from philanthropy.datasets import generate_synthetic_donor_data
from philanthropy.inspection import compare_to_training, explain_donor_scores
from philanthropy.models import DonorPropensityModel
from philanthropy.utils import save_model

FEATURES = ["total_gift_amount", "years_active", "event_attendance_count"]
WARNING = "looks unlike the training data"


def _fitted(n=300):
    df = generate_synthetic_donor_data(n_samples=n, random_state=1)
    df["contact_id"] = [f"d{i}" for i in range(len(df))]
    model = DonorPropensityModel(random_state=0).fit(df[FEATURES], df["is_major_donor"])
    return df, model


def _page(df, model, top=10, **kw):
    X = df[FEATURES].set_axis(df["contact_id"])
    scores = pd.Series(model.predict_affinity_score(X), index=X.index)
    ids = scores.sort_values(ascending=False).head(top).index
    reasons = explain_donor_scores(
        model, X.loc[ids], "predict_affinity_score", baseline=X, top_k=3
    )
    return render_report(scores, reasons, top=top, **kw), reasons


def test_report_escapes_html_in_names():
    df, model = _fitted()
    evil = "<script>alert(1)</script>"
    page, _ = _page(df, model, names={i: evil for i in df["contact_id"]})
    assert evil not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script" not in page


def test_report_reasons_come_from_explain_output():
    df, model = _fitted()
    page, reasons = _page(df, model)
    shown = sorted(html.unescape(s) for s in re.findall(r"<li>(.*?)</li>", page))
    expected = sorted(s for v in reason_sentences(reasons).values() for s in v)
    assert shown == expected
    # One sentence per non-zero top-k contribution, and no more.
    assert len(shown) == int((reasons["contribution"] != 0).sum())
    assert all("(pushes the score up)" in s or "(pulls the score down)" in s for s in shown)


def test_report_without_names_shows_ids():
    df, model = _fitted()
    page, _ = _page(df, model)
    assert "<td>d" in page
    assert "has not been checked against the simple rule" in page


def test_report_drift_box_appears_only_with_training():
    df, model = _fitted()
    shifted = df[FEATURES] * 100 + 1000
    without, _ = _page(df, model)
    shifted_page, _ = _page(df, model, drift=compare_to_training(df[FEATURES], shifted))
    calm, _ = _page(df, model, drift=compare_to_training(df[FEATURES], df[FEATURES]))
    assert WARNING not in without
    assert WARNING in shifted_page
    assert WARNING not in calm


def test_cli_report_writes_file(tmp_path, capsys):
    df, model = _fitted()
    data = tmp_path / "f.csv"
    df.to_csv(data, index=False)
    bundle = tmp_path / "m.joblib"
    save_model(model, bundle, features=FEATURES, target="is_major_donor")
    names = tmp_path / "names.csv"
    pd.DataFrame({"contact_id": df["contact_id"], "display_name": "A & B"}).to_csv(
        names, index=False
    )
    out = tmp_path / "report.html"
    main(["report", "--model", str(bundle), "--data", str(data), "--out", str(out),
          "--top", "5", "--names", str(names), "--training", str(data)])
    page = out.read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert page.count("A &amp; B") == 5
    assert "<script" not in page
    assert "Training file given: 300 rows." in page
    assert "Wrote call list of 5 donors" in capsys.readouterr().out
