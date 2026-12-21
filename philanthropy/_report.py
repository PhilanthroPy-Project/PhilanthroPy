"""
philanthropy._report
====================
One-page HTML call list behind ``philanthropy report``. Standard library only:
every value goes through :func:`html.escape`, there is no JavaScript, and the
CSS is inline so the file can be mailed, opened offline and printed.
"""

from __future__ import annotations

import html
import math
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

# A column counts as drifted "badly" past these. About 2% of an unchanged
# sample is outside the 1st-99th percentile by construction (see
# compare_to_training), so 10% is five times the normal rate.
_OUT_OF_RANGE_LIMIT = 0.10
_MISSING_RISE_LIMIT = 0.10

_COMMAND_HINT = (
    "philanthropy check --task &lt;upgrade|lapse|ask|response&gt; "
    "--source &lt;your CRM&gt; --data &lt;gift export&gt;"
)


def _num(v: Any) -> str:
    f = float(v)
    return f"{f:,.0f}" if f == int(f) else f"{f:,.1f}"


# Phrasings for the columns `features` / `read_gifts` produce. Anything else
# falls back to a generic sentence in _reason_text.
_PHRASES: Dict[str, Callable[[Any], str]] = {
    "total_gift_amount": lambda v: f"Lifetime giving of ${float(v):,.0f}",
    "gift_count": lambda v: f"Has made {_num(v)} gifts",
    "largest_gift_amount": lambda v: f"Largest single gift was ${float(v):,.0f}",
    "years_active": lambda v: f"Has been giving for {_num(v)} years",
    "recency_days": lambda v: f"Last gift was {_num(v)} days ago",
    "distinct_financial_types": lambda v: f"Has given through {_num(v)} different gift types",
    "event_attendance_count": lambda v: f"Attended {_num(v)} events",
}


def _reason_text(feature: Any, value: Any, baseline: Any, contribution: float) -> str:
    direction = "pushes the score up" if contribution > 0 else "pulls the score down"
    try:
        if pd.isna(value):
            body = f"{feature} is missing"
        elif feature in _PHRASES:
            body = _PHRASES[feature](value)
        else:
            body = f"{feature} is {'higher' if value > baseline else 'lower'} than a typical donor"
    except (TypeError, ValueError):  # non-numeric value or baseline
        body = f"{feature} differs from a typical donor"
    return f"{body} ({direction})"


def reason_sentences(reasons: pd.DataFrame) -> Dict[Any, List[str]]:
    """Per-donor sentences, one per non-zero row of ``explain_donor_scores``."""
    out: Dict[Any, List[str]] = {}
    for r in reasons.sort_values(["row", "rank"], kind="stable").itertuples():
        if r.contribution == 0:  # nothing moved the score: not a reason
            continue
        out.setdefault(r.row, []).append(
            _reason_text(r.feature, r.value, r.baseline, r.contribution)
        )
    return out


def _bands(scores: pd.Series) -> pd.Series:
    # Deciles of the whole scored file: 1-2 High, 3-5 Medium, 6-10 Low.
    pos = scores.rank(method="first", ascending=False)
    decile = (pos * 10 / len(scores)).apply(math.ceil)
    return decile.map(lambda d: "High" if d <= 2 else "Medium" if d <= 5 else "Low")


def _drifted(drift: pd.DataFrame) -> List[str]:
    notes = []
    for r in drift.itertuples():
        if r.present != "both":
            notes.append(f"{r.feature}: {r.present}")
            continue
        parts = []
        if pd.notna(r.out_of_range_rate) and r.out_of_range_rate > _OUT_OF_RANGE_LIMIT:
            parts.append(f"{r.out_of_range_rate:.0%} of values outside the training range")
        if r.missing_rate_new - r.missing_rate_train > _MISSING_RISE_LIMIT:
            parts.append(
                f"missing values rose from {r.missing_rate_train:.0%} to {r.missing_rate_new:.0%}"
            )
        if r.new_categories:
            parts.append("categories the model never saw")
        if parts:
            notes.append(f"{r.feature}: " + "; ".join(parts))
    return notes


_CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px auto;max-width:960px;padding:0 16px;color:#1a1a1a}
h1{font-size:22px;margin:0 0 4px}
.sub{color:#555;margin:0 0 16px}
.box{border:1px solid #bbb;border-radius:6px;padding:10px 14px;margin:0 0 14px;background:#f6f6f6}
.warn{border-color:#b45309;background:#fff4e0}
.box h2{font-size:14px;margin:0 0 4px}
.box p,.box ul{margin:4px 0}
table{border-collapse:collapse;width:100%}
th,td{text-align:left;vertical-align:top;border-bottom:1px solid #ddd;padding:6px 8px}
th{font-size:12px;text-transform:uppercase;color:#555}
tr{page-break-inside:avoid}
td ul{margin:0;padding-left:18px}
.band{font-weight:600}
.raw{font-size:12px;color:#666}
@media print{body{margin:0;max-width:none}}
"""


def render_report(
    scores: pd.Series,
    reasons: pd.DataFrame,
    *,
    names: Optional[Dict[Any, str]] = None,
    drift: Optional[pd.DataFrame] = None,
    verdict: Optional[str] = None,
    top: int = 50,
    training_note: Optional[str] = None,
) -> str:
    """Return the call list as one HTML string.

    ``scores`` is every scored donor (index = donor id), so deciles are over
    the whole file; the ``top`` highest are listed. ``reasons`` is the output
    of ``explain_donor_scores`` for those donors with ``row`` holding the id.
    """
    e = html.escape
    bands = _bands(scores)
    listed = scores.sort_values(ascending=False, kind="stable").head(top)
    sentences = reason_sentences(reasons)

    if verdict:
        verdict_html = f"Check against the simple rule: {e(verdict)}"
    else:
        verdict_html = (
            "This model has not been checked against the simple rule on your "
            f"own gift history. To check it, run <code>{_COMMAND_HINT}</code>."
        )
    trust = [
        f"<p>{e(training_note) if training_note else 'Training data size and dates are not stored in the model file.'}</p>",
        f"<p>{verdict_html}</p>",
        "<p>Scores rank donors; they are not probabilities of giving. Use "
        "this list to decide who to call first, not as a promise of a gift.</p>",
    ]
    warn = ""
    if drift is not None:
        bad = _drifted(drift)
        if bad:
            items = "".join(f"<li>{e(b)}</li>" for b in bad)
            warn = (
                '<div class="box warn"><h2>Warning: this file looks unlike the training data</h2>'
                f"<ul>{items}</ul><p>Treat the scores below with extra caution.</p></div>"
            )
        else:
            trust.append("<p>No column looks badly different from the training data.</p>")

    rows = []
    for i, (donor, score) in enumerate(listed.items(), start=1):
        label = names.get(str(donor), str(donor)) if names else str(donor)
        why = "".join(f"<li>{e(s)}</li>" for s in sentences.get(donor, []))
        rows.append(
            f"<tr><td>{i}</td><td>{e(label)}</td>"
            f'<td class="band">{e(bands[donor])}</td>'
            f'<td class="raw">{e(f"{score:.3f}")}</td>'
            f"<td><ul>{why}</ul></td></tr>"
        )

    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>Call list</title><style>{_CSS}</style></head><body>"
        f"<h1>Call list</h1><p class=\"sub\">Top {len(listed)} of {len(scores)} scored donors. "
        "This page is a donor list: store and share it like one.</p>"
        f"{warn}"
        f'<div class="box"><h2>How far to trust this list</h2>{"".join(trust)}</div>'
        "<table><thead><tr><th>#</th><th>Donor</th><th>Band</th><th>Score</th>"
        "<th>Why</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></body></html>"
    )
