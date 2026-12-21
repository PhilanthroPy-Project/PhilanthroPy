"""
philanthropy._try
=================
Python glue for the in-browser ``check`` page (``docs/try/``). Private: the
page runs it under Pyodide, with the visitor's CSV passed in as text.

:func:`run_check_from_csv_text` builds the same argument namespace as
``philanthropy check`` and prints the same lines through the CLI's own
formatter, so the page and the command cannot word a verdict differently.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

__all__ = ["run_check_from_csv_text", "sample_gift_export_csv"]


def run_check_from_csv_text(
    text: str,
    source: str,
    task: str,
    fiscal_year_start: int = 7,
) -> str:
    """Return what ``philanthropy check`` prints for a gift export held in
    memory as CSV text.

    Raises
    ------
    ValueError
        With a plain-language message when the export cannot be read for
        ``source`` (missing date, donor or amount column), or when ``source`` is unknown.
    """
    from .cli import _build_parser, _check_lines
    from .ingest import GIFT_SOURCES

    if source not in GIFT_SOURCES:
        raise ValueError(
            f"Unknown source {source!r}; choose one of {list(GIFT_SOURCES)}."
        )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gifts.csv"
        path.write_text(text, encoding="utf-8")
        args = _build_parser().parse_args([
            "check", "--task", task, "--source", source,
            "--data", str(path), "--fiscal-year-start", str(fiscal_year_start),
        ])
        try:
            return "\n".join(_check_lines(args))
        except SystemExit as exc:  # the CLI reports read errors this way
            raise ValueError(str(exc.code)) from None


def sample_gift_export_csv() -> str:
    """A synthetic CiviCRM-style gift export, for the page's sample button."""
    from .datasets import make_donor_panel

    gifts = make_donor_panel(n_donors=1500, random_state=0)["gifts"]
    export = gifts.rename(columns={
        "donor_id": "Contact ID", "gift_date": "Date Received",
        "gift_amount": "Total Amount", "appeal": "Financial Type",
    })
    export["Contribution Status"] = "Completed"
    return export[["Contact ID", "Date Received", "Total Amount",
                   "Financial Type", "Contribution Status"]].to_csv(index=False)
