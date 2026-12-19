"""
philanthropy.cli
================
A CSV-in / CSV-out command line for analysts who aren't primarily Python
engineers. Subcommands:

    philanthropy features --source raisers_edge --data gifts.csv --out features.csv
    philanthropy train    --data features.csv --target is_major_donor \\
                          --features total_gift_amount,years_active --out model.joblib
    philanthropy score    --model model.joblib --data prospects.csv --out scores.csv
    philanthropy validate --model model.joblib --data holdout.csv --target is_major_donor
    philanthropy check    --task lapse --source npsp --data gifts.csv
    philanthropy report   --model model.joblib --data features.csv --out report.html

`features` rolls a raw CRM gift export up into the donor-level table the models
consume, so the path from an export to a scored CSV needs no Python. It does not
invent a label: `train` still needs a `--target` column, and constructing one
from your own definition of a major donor stays your job. `features` also
accepts repeated `--activity TYPE=PATH` flags to fold engagement data in
alongside the gift features (see `activities_to_features`).

`train` saves a self-describing bundle (the fitted model, the feature list, and
the scikit-learn / philanthropy versions used); `score` and `validate` reuse the
feature list stored in that bundle unless you override it with `--features`.
`train --task leadership` is a different shape entirely: it reads a raw gift
export (not a pre-built features CSV) and calls
`philanthropy.models.score_leadership_prospects` directly, which trains on
history and scores today's prospects in one call, so `--out` there is a
scored CSV, not a saved model bundle.
`check` runs `philanthropy.model_selection.compare_to_rule` on a raw gift
export: it tests the model against fixed simple rules on the file's own last
complete fiscal year and prints the verdict and which list to use.
`report` writes the top donors as a one-page HTML call list with a score band
and plain-English reasons each. The page is a donor list: treat it like one.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import __version__

# The donor-level columns `features` emits, in order. Named here so
# `philanthropy features --help` answers "what do I pass to --features?"
# without a guess; tests/test_cli.py checks it against the real frame.
_FEATURE_COLUMNS = (
    "contact_id, constituent_email, first_name, last_name, total_gift_amount, "
    "gift_count, largest_gift_amount, first_gift_date, last_gift_date, "
    "years_active, recency_days, distinct_financial_types"
)

_MODEL_CHOICES = (
    "DonorPropensityModel",
    "MajorGiftClassifier",
    "LapsePredictor",
    "PlannedGivingIntentScorer",
)


def _resolve_model(name: str) -> type:
    # argparse already rejects anything outside _MODEL_CHOICES, so there is no
    # unknown-name branch to handle here.
    from . import models

    return getattr(models, name)


def _read_csv(path: str) -> pd.DataFrame:
    from .utils._validation import ensure_local_path

    ensure_local_path(path, "data")
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(f"Data file not found: {path}")


def _require_columns(
    df: pd.DataFrame, columns: Sequence[str], path: str
) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Column(s) {missing} not found in {path}. "
            f"Available: {list(df.columns)}."
        )


def _split_features(features: Optional[str]) -> Optional[List[str]]:
    if not features:
        return None
    return [f.strip() for f in features.split(",") if f.strip()]


def _read_activities(activity_specs: Sequence[str]) -> pd.DataFrame:
    """Read every ``--activity TYPE=PATH`` flag into one long activity table.

    Each file is tagged with its own ``TYPE`` (overwriting any
    ``activity_type`` column it already has) before the files are
    concatenated, so a donor's engagement across sources lands in one table
    keyed like ``activities_to_features`` expects.
    """
    from .utils._validation import ensure_local_path

    frames = []
    for spec in activity_specs:
        if "=" not in spec:
            raise SystemExit(f"--activity must be TYPE=PATH, got {spec!r}.")
        activity_type, path = spec.split("=", 1)
        ensure_local_path(path, "activity")
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            raise SystemExit(f"Data file not found: {path}")
        df["activity_type"] = activity_type
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _read_raw_gifts(source: str, path: str, dayfirst: bool = False) -> pd.DataFrame:
    """Read a raw CRM gift export as ``donor_id`` / ``gift_date`` /
    ``gift_amount`` rows, the shape ``score_leadership_prospects`` and
    ``compare_to_rule`` need, through :func:`philanthropy.ingest.read_gift_rows`,
    so it keeps exactly the rows ``features`` counts for the same source.
    """
    from .ingest import read_gift_rows
    from .utils._validation import ensure_local_path

    ensure_local_path(path, "data")
    try:
        return read_gift_rows(path, source=source, dayfirst=dayfirst)
    except ValueError as exc:  # unknown source
        raise SystemExit(str(exc))
    except FileNotFoundError:
        raise SystemExit(f"Data file not found: {path}")
    except KeyError as exc:
        # Same as `features`: the bridge names the missing export fields.
        raise SystemExit(str(exc.args[0] if exc.args else exc))


def _load_bundle(path: str) -> Dict[str, Any]:
    from .utils import load_model

    try:
        return load_model(path)
    except FileNotFoundError:
        raise SystemExit(f"Model file not found: {path}")
    except ValueError as exc:
        raise SystemExit(str(exc))


def _bundle_features(args: argparse.Namespace, bundle: Dict[str, Any]) -> List[str]:
    features = _split_features(args.features) or bundle.get("features")
    if not features:
        raise SystemExit(
            f"{args.model} stores no feature list (it was saved without "
            "`features=`); pass --features."
        )
    return list(features)


def _score_array(model: Any, X: Any) -> np.ndarray:
    if hasattr(model, "predict_affinity_score"):
        return model.predict_affinity_score(X)
    return model.predict_proba(X)[:, 1]


_CSV_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralise_csv_injection(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix an apostrophe to object-dtype cells beginning with a spreadsheet
    formula trigger (=, +, -, @, tab, CR).

    The scored CSV echoes donor-controlled string fields (name, email, …) that
    originate from third-party advancement webhooks. Without this, a cell like
    ``=cmd|'/c calc'!A1`` executes when an analyst opens scores.csv in Excel or
    Google Sheets (CSV formula injection, CWE-1236). Column headers come from
    the input file too and are escaped the same way. Returns a copy; numeric
    columns are untouched.
    """
    out = df.copy()
    out.columns = [
        "'" + c if isinstance(c, str) and c.startswith(_CSV_INJECTION_PREFIXES) else c
        for c in out.columns
    ]
    # Iterate every column and let the isinstance guard below decide. Selecting
    # by dtype is not stable across pandas versions: pandas 4 stops returning
    # `str`-dtype columns for include=["object"], which would silently switch
    # neutralisation off for exactly the donor-supplied text this protects.
    for col in out.columns:
        mask = out[col].map(
            lambda v: isinstance(v, str) and v.startswith(_CSV_INJECTION_PREFIXES)
        )
        if mask.any():
            out.loc[mask, col] = "'" + out.loc[mask, col]
    return out


def _cmd_train(args: argparse.Namespace) -> None:
    if args.task == "leadership":
        _cmd_train_leadership(args)
        return

    features = _split_features(args.features)
    # Falsy, not `is None`: "--features ' , '" parses to [] and used to reach
    # fit() with a zero-column matrix.
    if not features:
        raise SystemExit("train requires --features (comma-separated column names).")
    if not args.target:
        raise SystemExit("train requires --target.")
    df = _read_csv(args.data)
    _require_columns(df, features + [args.target], args.data)

    from .utils import save_model

    model = _resolve_model(args.model)(random_state=args.random_state)
    model.fit(df[features], df[args.target].to_numpy())

    save_model(model, args.out, features=features, target=args.target)
    print(f"Trained {args.model} on {len(df)} rows; saved to {args.out}")


def _cmd_train_leadership(args: argparse.Namespace) -> None:
    if not args.source:
        raise SystemExit("train --task leadership requires --source.")

    from .models import score_leadership_prospects

    gifts = _read_raw_gifts(args.source, args.data, getattr(args, "dayfirst", False))
    activities = _read_activities(args.activity) if args.activity else None

    donors = None
    if args.donors:
        donors = _read_csv(args.donors)
        if "donor_id" not in donors.columns:
            raise SystemExit(
                f"--donors file must have a 'donor_id' column; got {list(donors.columns)}."
            )
        donors = donors.set_index("donor_id")

    scores, report = score_leadership_prospects(
        gifts,
        activities=activities,
        donors=donors,
        threshold=args.threshold,
        band=tuple(args.band),
        fiscal_year_start=args.fiscal_year_start,
        as_of=args.as_of,
        random_state=args.random_state,
    )

    out = _neutralise_csv_injection(scores.reset_index())
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Wrote {len(out)} scored rows to {args.out}")
    else:
        out.to_csv(sys.stdout, index=False)

    for key, value in report.items():
        print(f"{key}: {value}")


def _cmd_score(args: argparse.Namespace) -> None:
    bundle = _load_bundle(args.model)
    features = _bundle_features(args, bundle)
    df = _read_csv(args.data)
    _require_columns(df, features, args.data)

    out = df.copy()
    out["score"] = _score_array(bundle["model"], df[features])
    out = _neutralise_csv_injection(out)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Wrote {len(out)} scored rows to {args.out}")
    else:
        out.to_csv(sys.stdout, index=False)


def _parse_top_n(top_n: str, n_rows: int) -> int:
    top_n = top_n.strip()
    if top_n.endswith("%"):
        pct = float(top_n[:-1])
        return max(1, round(n_rows * pct / 100))
    return max(1, int(top_n))


def _cmd_validate(args: argparse.Namespace) -> None:
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    bundle = _load_bundle(args.model)
    features = _bundle_features(args, bundle)
    target = args.target or bundle.get("target")
    if target is None:
        raise SystemExit(
            "validate requires --target (no target stored in the model bundle)."
        )
    df = _read_csv(args.data)
    _require_columns(df, features + [target], args.data)
    n_missing = int(df[target].isna().sum())
    if n_missing:
        raise SystemExit(
            f"{n_missing} row(s) in {args.data} have no {target!r} label; "
            "drop or fill them before validating."
        )

    model = bundle["model"]
    X = df[features]
    y = df[target].to_numpy()
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    n_rows = len(y)
    base_rate = y.mean()
    top_n = _parse_top_n(args.top_n, n_rows)

    print(f"precision (at threshold 0.5) {precision_score(y, y_pred, zero_division=0):.3f}")
    print(f"recall    (at threshold 0.5) {recall_score(y, y_pred, zero_division=0):.3f}")
    print(f"f1        (at threshold 0.5) {f1_score(y, y_pred, zero_division=0):.3f}")
    print(f"roc_auc                      {roc_auc_score(y, y_proba):.3f}")
    print(f"average_precision            {average_precision_score(y, y_proba):.3f}")
    print(f"base_rate                    {base_rate:.3f}")

    order = np.argsort(-y_proba)
    y_sorted = y[order]

    print()
    print("decile  n     positives  hit_rate  lift")
    for decile, chunk in enumerate(np.array_split(y_sorted, 10), start=1):
        n = len(chunk)
        positives = int(chunk.sum())
        hit_rate = positives / n if n else 0.0
        lift = hit_rate / base_rate if base_rate else 0.0
        print(f"{decile:>6}  {n:<5} {positives:<10} {hit_rate:.3f}     {lift:.2f}x")

    top_chunk = y_sorted[:top_n]
    top_hit_rate = top_chunk.mean() if top_n else 0.0
    total_positives = y_sorted.sum()
    captured_share = top_chunk.sum() / total_positives if total_positives else 0.0
    print()
    print(f"top {top_n} of {n_rows}: hit_rate {top_hit_rate:.3f}, captures {captured_share:.3f} of all positives")


def _cmd_features(args: argparse.Namespace) -> None:
    from . import ingest
    from .utils._validation import ensure_local_path

    ensure_local_path(args.data, "data")
    try:
        features = ingest.read_gifts(
            args.data, source=args.source, dayfirst=getattr(args, "dayfirst", False)
        )
    except FileNotFoundError:
        raise SystemExit(f"Data file not found: {args.data}")
    except KeyError as exc:
        # The aggregators name the missing export fields; that message is the
        # whole answer, so surface it instead of a traceback.
        raise SystemExit(str(exc.args[0] if exc.args else exc))

    if args.activity:
        activities = _read_activities(args.activity)
        as_of = args.as_of or pd.to_datetime(activities["activity_date"], errors="coerce").max()
        act_feats = ingest.activities_to_features(activities, as_of=as_of, donors=features)
        # Both sides already key on contact_id: a plain left join, no rename.
        features = features.join(act_feats, how="left")

    # reset_index first: contact_id is the index, and _neutralise_csv_injection
    # only walks columns, so an index left in place would skip the escaping and
    # then be written to the CSV anyway by to_csv(index=True).
    out = _neutralise_csv_injection(features.reset_index())
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Wrote {len(out)} donor rows to {args.out}")
    else:
        out.to_csv(sys.stdout, index=False)


def _check_lines(args: argparse.Namespace) -> List[str]:
    """The lines ``check`` prints. Shared with the browser page's helper
    (``philanthropy._try``) so the two cannot word the verdict differently.
    """
    from .model_selection import compare_to_rule

    gifts = _read_raw_gifts(args.source, args.data, getattr(args, "dayfirst", False))
    r = compare_to_rule(
        gifts,
        task=args.task,
        as_of=args.as_of,
        fiscal_year_start=args.fiscal_year_start,
        threshold=args.threshold,
        band=tuple(args.band),
        random_state=args.random_state,
    )
    lines = [
        f"verdict: {r['verdict']}",
        f"use: {'the model' if r['method'] == 'model' else 'the rule'}",
    ]
    if r["rule"] is None:  # can't test: nothing was scored
        return lines
    lines.append(f"rule: {r['rule']} (best of {r['n_rules_tried']})")
    lines.append(f"test fiscal year: {r['test_fiscal_year']} "
                 f"({r['n_train']} training rows, {r['n_test']} test rows)")

    def num(v: Optional[float]) -> str:
        return "not fit" if v is None else f"{v:.3f}"

    lines.append(f"{r['metric']}: model {num(r['model_value'])}, "
                 f"rule {num(r['rule_value'])}")
    ci = r["difference_ci"]
    lines.append("model - rule, 95% interval: "
                 + ("none" if ci is None else f"{ci[0]:.3f} to {ci[1]:.3f}"))
    return lines


def _cmd_check(args: argparse.Namespace) -> None:
    for line in _check_lines(args):
        print(line)


def _cmd_report(args: argparse.Namespace) -> None:
    from ._report import render_report
    from .inspection import compare_to_training, explain_donor_scores

    bundle = _load_bundle(args.model)
    model = bundle["model"]
    features = _bundle_features(args, bundle)
    df = _read_csv(args.data)
    _require_columns(df, features, args.data)
    ids = df["contact_id"].astype(str) if "contact_id" in df.columns else pd.Series(
        df.index.astype(str), index=df.index
    )
    if ids.duplicated().any():
        raise SystemExit(f"{args.data} has duplicate contact_id values; one row per donor is needed.")
    X = df[features].set_axis(ids)
    scores = pd.Series(_score_array(model, X), index=ids)

    train = None
    if args.training:
        train = _read_csv(args.training)
        _require_columns(train, features, args.training)
        train = train[features]
    # "Typical donor" is the training median when given, else the scored file's.
    method = "predict_affinity_score" if hasattr(model, "predict_affinity_score") else "predict_proba"
    top_ids = scores.sort_values(ascending=False, kind="stable").head(args.top).index
    reasons = explain_donor_scores(
        model, X.loc[top_ids], method, baseline=X if train is None else train, top_k=3
    )

    names = None
    if args.names:
        nm = _read_csv(args.names)
        _require_columns(nm, ["contact_id", "display_name"], args.names)
        names = dict(zip(nm["contact_id"].astype(str), nm["display_name"].astype(str)))

    drift = compare_to_training(train, X.reset_index(drop=True)) if train is not None else None
    note = f"Training file given: {len(train)} rows." if train is not None else None
    page = render_report(
        scores, reasons, names=names, drift=drift, verdict=args.verdict,
        top=args.top, training_note=note,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"Wrote call list of {min(args.top, len(scores))} donors to {args.out}")


def _build_parser() -> argparse.ArgumentParser:
    from .ingest import GIFT_SOURCES

    parser = argparse.ArgumentParser(
        prog="philanthropy",
        description="Train, score, and validate PhilanthroPy models from CSV files.",
    )
    parser.add_argument(
        "--version", action="version", version=f"philanthropy {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    features = sub.add_parser(
        "features",
        help="Roll a CRM gift export up into the donor-level feature table.",
        description=(
            "Aggregate a raw CRM gift export into the one-row-per-donor table "
            "the models consume, then feed that to `train` and `score`. "
            "Emitted columns, in order: " + _FEATURE_COLUMNS + ". Commitment "
            "rows (pledges, recurring gift templates) are dropped for "
            "raisers_edge. For npsp only closed/won stages (Closed Won, "
            "Awarded, Posted) are kept, so Pledged, open pipeline, and "
            "Closed Lost are not counted as gifts. Only Paid rows are kept "
            "for nonprofit_cloud, so Unpaid, Cancelled, Pending, Failed, "
            "Written Off, and Fully Refunded are not counted as gifts. "
            "Test-mode and non-Completed rows are dropped for civicrm. No "
            "label is produced: `train --target` needs a column you define "
            "yourself. "
        ),
    )
    features.add_argument(
        "--source", required=True, choices=GIFT_SOURCES,
        help="which CRM the export came from",
    )
    features.add_argument(
        "--data", required=True, help="gift export CSV, or a directory of them"
    )
    features.add_argument("--dayfirst", action="store_true",
                          help="read slash dates day-first (03/01/2025 is 3 January), for UK and other non-US exports")
    features.add_argument(
        "--activity", action="append", default=[], metavar="TYPE=PATH",
        help="an activity log CSV tagged with its type, e.g. event=events.csv; "
        "repeatable. Adds activities_to_features columns to the output.",
    )
    features.add_argument(
        "--as-of", default=None, dest="as_of",
        help="cutoff date for --activity features (default: the latest "
        "activity_date in the combined activity log)",
    )
    features.add_argument("--out", default=None, help="output CSV path (default: stdout)")
    features.set_defaults(func=_cmd_features)

    train = sub.add_parser("train", help="Train a model from a labelled CSV and save it.")
    train.add_argument("--task", choices=("plain", "leadership"), default="plain",
                        help="'plain': fit --model on --features/--target (default). "
                        "'leadership': read a raw gift export via --source and call "
                        "score_leadership_prospects, writing scored donors to --out.")
    train.add_argument("--data", required=True, help="labelled CSV (plain) or raw gift export (leadership)")
    train.add_argument("--target", default=None, help="name of the label column (plain)")
    train.add_argument("--features", default=None, help="comma-separated feature columns (plain)")
    train.add_argument("--model", default="DonorPropensityModel", choices=_MODEL_CHOICES)
    train.add_argument("--out", required=True, help="output model bundle (plain) or scored CSV (leadership)")
    train.add_argument("--random-state", type=int, default=0, dest="random_state")
    train.add_argument("--source", default=None, choices=GIFT_SOURCES,
                        help="which CRM the gift export came from (leadership)")
    train.add_argument("--dayfirst", action="store_true",
                        help="read slash dates day-first (03/01/2025 is 3 January) in a raw gift export")
    train.add_argument("--threshold", type=float, default=1000.0,
                        help="leadership-giving level an upgrade crosses into (leadership)")
    train.add_argument("--band", type=float, nargs=2, default=(100.0, 999.0),
                        metavar=("LOW", "HIGH"),
                        help="upgrade-candidate FY-total band (leadership)")
    train.add_argument("--fiscal-year-start", type=int, default=7, dest="fiscal_year_start",
                        help="month (1-12) the fiscal year begins (leadership)")
    train.add_argument("--activity", action="append", default=[], metavar="TYPE=PATH",
                        help="an activity log CSV tagged with its type; repeatable (leadership)")
    train.add_argument("--donors", default=None,
                        help="optional donor-attributes CSV with a donor_id column (leadership)")
    train.add_argument("--as-of", default=None, dest="as_of",
                        help="scoring cutoff (default: the latest gift date) (leadership)")
    train.set_defaults(func=_cmd_train)

    score = sub.add_parser("score", help="Score a CSV with a saved model.")
    score.add_argument(
        "--model",
        required=True,
        help="saved model bundle (.joblib). WARNING: a bundle is unpickled on "
        "load and can execute arbitrary code; only load bundles you trust.",
    )
    score.add_argument("--data", required=True, help="path to a CSV to score")
    score.add_argument("--features", default=None, help="override the bundle's features")
    score.add_argument("--out", default=None, help="output CSV path (default: stdout)")
    score.set_defaults(func=_cmd_score)

    validate = sub.add_parser(
        "validate",
        help="Report threshold, ranking, and decile metrics on a labelled CSV.",
    )
    validate.add_argument(
        "--model",
        required=True,
        help="saved model bundle (.joblib). WARNING: a bundle is unpickled on "
        "load and can execute arbitrary code; only load bundles you trust.",
    )
    validate.add_argument("--data", required=True, help="path to a labelled CSV")
    validate.add_argument("--target", default=None, help="label column (else bundle's)")
    validate.add_argument("--features", default=None, help="override the bundle's features")
    validate.add_argument(
        "--top-n", default="10%", dest="top_n",
        help="rows to report hit-rate/capture for, as a count or a percentage "
        "like '10%%' (default: 10%% of rows)",
    )
    validate.set_defaults(func=_cmd_validate)

    check = sub.add_parser(
        "check",
        help="Test the model against the simple rule on your own gift export.",
        description=(
            "Train on every labelled fiscal year but the last, then compare "
            "the model with the best of a few fixed rules on the last one. "
            "Prints the verdict (Beats the rule, About the same as the rule, "
            "Loses to the rule, not enough labels, or can't test) and which "
            "list to use. A tie goes to the rule."
        ),
    )
    check.add_argument("--task", required=True, choices=("upgrade", "lapse", "ask", "response"))
    check.add_argument("--source", required=True, choices=GIFT_SOURCES,
                        help="which CRM the gift export came from")
    check.add_argument("--data", required=True, help="raw gift export CSV")
    check.add_argument("--dayfirst", action="store_true",
                        help="read slash dates day-first (03/01/2025 is 3 January), for UK and other non-US exports")
    check.add_argument("--threshold", type=float, default=1000.0,
                        help="leadership-giving level an upgrade crosses into (upgrade)")
    check.add_argument("--band", type=float, nargs=2, default=(100.0, 999.0),
                        metavar=("LOW", "HIGH"),
                        help="upgrade-candidate FY-total band (upgrade)")
    check.add_argument("--fiscal-year-start", type=int, default=7, dest="fiscal_year_start",
                        help="month (1-12) the fiscal year begins")
    check.add_argument("--as-of", default=None, dest="as_of",
                        help="ignore gifts after this date (default: the latest gift date)")
    check.add_argument("--random-state", type=int, default=0, dest="random_state")
    check.set_defaults(func=_cmd_check)

    report = sub.add_parser(
        "report",
        help="Write a one-page HTML call list with plain-English reasons.",
        description=(
            "Score a features CSV and write the top donors as one HTML page: "
            "a High/Medium/Low band by decile, two or three reasons taken "
            "from explain_donor_scores, and a note on how far to trust the "
            "list. The page contains donor ids (and names with --names); "
            "store and share it like a donor list. Nothing leaves your machine."
        ),
    )
    report.add_argument(
        "--model", required=True,
        help="saved model bundle (.joblib). WARNING: a bundle is unpickled on "
        "load and can execute arbitrary code; only load bundles you trust.",
    )
    report.add_argument("--data", required=True, help="features CSV to score")
    report.add_argument("--out", required=True, help="output HTML path")
    report.add_argument("--top", type=int, default=50, help="donors to list (default: 50)")
    report.add_argument("--features", default=None, help="override the bundle's features")
    report.add_argument("--names", default=None,
                        help="optional CSV of contact_id,display_name, joined into the page only")
    report.add_argument("--training", default=None,
                        help="the features CSV the model was trained on; adds a drift "
                        "warning and is the 'typical donor' for the reasons")
    report.add_argument("--verdict", default=None,
                        help="the verdict line from `philanthropy check`, shown in the trust note")
    report.set_defaults(func=_cmd_report)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Execute the philanthropy command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments passed to the parser. If None, defaults to sys.argv[1:].
    """
    args = _build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
