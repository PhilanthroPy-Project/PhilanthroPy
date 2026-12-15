"""tests/test_inspection.py: permutation feature importance helper."""

import numpy as np
import pandas as pd
import pytest

from philanthropy.datasets import generate_synthetic_donor_data
from philanthropy.inspection import donor_feature_importance
from philanthropy.models import DonorPropensityModel, MajorGiftClassifier

FEATURES = ["total_gift_amount", "years_active", "event_attendance_count"]


def _xy(n=300):
    df = generate_synthetic_donor_data(n_samples=n, random_state=0)
    return df[FEATURES].to_numpy(), df["is_major_donor"].to_numpy()


def test_returns_ranked_frame():
    X, y = _xy()
    model = DonorPropensityModel(n_estimators=50, random_state=0).fit(X, y)
    imp = donor_feature_importance(
        model, X, y, feature_names=FEATURES, random_state=0
    )
    assert list(imp.columns) == ["feature", "importance_mean", "importance_std"]
    assert len(imp) == len(FEATURES)
    assert set(imp["feature"]) == set(FEATURES)
    # sorted descending by mean importance
    assert imp["importance_mean"].is_monotonic_decreasing
    assert np.isfinite(imp["importance_mean"]).all()


def test_infers_names_from_dataframe():
    df = generate_synthetic_donor_data(n_samples=300, random_state=0)
    X = df[FEATURES]  # DataFrame
    y = df["is_major_donor"].to_numpy()
    model = DonorPropensityModel(n_estimators=50, random_state=0).fit(X, y)
    imp = donor_feature_importance(model, X, y, random_state=0)
    assert set(imp["feature"]) == set(FEATURES)


def test_works_on_calibrated_model_without_feature_importances():
    # MajorGiftClassifier wraps CalibratedClassifierCV and exposes no
    # feature_importances_, so permutation importance is the only option.
    X, y = _xy()
    model = MajorGiftClassifier(random_state=0).fit(X, y)
    assert not hasattr(model, "feature_importances_")
    imp = donor_feature_importance(model, X, y, feature_names=FEATURES, random_state=0)
    assert len(imp) == len(FEATURES)


def test_feature_names_length_mismatch_raises():
    X, y = _xy()
    model = DonorPropensityModel(n_estimators=10, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="feature_names"):
        donor_feature_importance(model, X, y, feature_names=["only_one"])


def test_defaults_to_positional_names():
    X, y = _xy()
    model = DonorPropensityModel(n_estimators=10, random_state=0).fit(X, y)
    imp = donor_feature_importance(model, X, y, random_state=0)
    assert set(imp["feature"]) == {"x0", "x1", "x2"}


# ---------------------------------------------------------------------------
# explain_donor_scores: per-donor median-substitution contributions
# ---------------------------------------------------------------------------

from sklearn.compose import make_column_transformer  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402

from philanthropy.inspection import explain_donor_scores  # noqa: E402
from philanthropy.models import (  # noqa: E402
    AskAmountRecommender,
    FinancialForecastModel,
    LapsePredictor,
    MovesManagementClassifier,
    PlannedGivingIntentScorer,
    PropensityScorer,
    ShareOfWalletRegressor,
)


def _driver_data(n=400):
    # Only column 2 drives the target; the rest are noise.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    return X, (X[:, 2] > 0).astype(int), 5 * X[:, 2] + 0.1 * X[:, 0]


def test_explain_ranks_driving_feature_first_linear():
    X, _, y = _driver_data()
    model = LinearRegression().fit(X, y)
    out = explain_donor_scores(model, X, "predict", baseline=X, top_k=2)
    assert list(out.columns) == [
        "row", "rank", "feature", "value", "baseline", "contribution"
    ]
    assert len(out) == 2 * len(X)
    top = out[out["rank"] == 1]
    # wherever the driver is not itself near-typical, it ranks first
    off_median = np.abs(X[:, 2] - np.median(X[:, 2])) > 0.1
    assert (top["feature"].to_numpy()[off_median] == 2).all()
    # additive model: contribution is exactly coef * (value - median)
    full = explain_donor_scores(model, X, "predict", baseline=X, top_k=None)
    driver = full[full["feature"] == 2]
    expected = 5 * (X[:, 2] - np.median(X[:, 2]))
    np.testing.assert_allclose(driver["contribution"], expected, atol=1e-6)


def test_explain_ranks_driving_feature_first_classifier():
    X, y, _ = _driver_data()
    model = MajorGiftClassifier(random_state=0).fit(X, y)
    out = explain_donor_scores(model, X, "predict_affinity_score", baseline=X)
    top = out[out["rank"] == 1].set_index("row")
    # Donors scored high are high because of the driver: setting it back to
    # the (negative-side) median flips them, so it ranks first, with a
    # positive sign. Low scorers already sit on the median's side, so
    # substitution leaves them unchanged and carries no signal.
    high = X[:, 2] > 0.1
    assert (top.loc[high, "feature"] == 2).all()
    assert (top.loc[high, "contribution"] > 0).all()


SCORERS = [
    (DonorPropensityModel(n_estimators=20, random_state=0), "predict_affinity_score"),
    (DonorPropensityModel(n_estimators=20, random_state=0), "decision_function"),
    (MajorGiftClassifier(random_state=0), "predict_proba"),
    (LapsePredictor(random_state=0), "predict_lapse_score"),
    (LapsePredictor(random_state=0), "predict_retention_score"),
    (PlannedGivingIntentScorer(n_estimators=20, random_state=0), "predict_intent_score"),
    (PropensityScorer(), "predict_proba"),
    (MovesManagementClassifier(max_iter=20, random_state=0), "predict_proba"),
    (AskAmountRecommender(max_iter=20, random_state=0), "predict"),
    (ShareOfWalletRegressor(max_iter=20, random_state=0), "predict"),
    (FinancialForecastModel(random_state=0), "predict"),
]


@pytest.mark.parametrize("model,method", SCORERS, ids=lambda p: getattr(p, "__name__", str(p)))
def test_explain_works_with_every_scorer(model, method):
    X, y, y_reg = _driver_data(200)
    if isinstance(model, MovesManagementClassifier):
        target = np.digitize(X[:, 2], [-0.5, 0.5])  # three stages
    elif hasattr(model, "predict_proba"):
        target = y
    else:
        target = np.abs(y_reg) + 1
    model.fit(X, target)
    out = explain_donor_scores(model, X[:10], method, baseline=X)
    assert len(out) == 30
    assert np.isfinite(out["contribution"].astype(float)).all()


def test_explain_uses_stored_fill_values():
    X, _, y = _driver_data(200)
    model = FinancialForecastModel(random_state=0).fit(X, y)
    out = explain_donor_scores(model, X[:5], "predict", top_k=None)
    np.testing.assert_allclose(
        out.sort_values(["row", "feature"])["baseline"].to_numpy(dtype=float),
        np.tile(model.fill_values_, 5),
    )


def test_explain_handles_nan():
    X, y, _ = _driver_data()
    model = LapsePredictor(random_state=0).fit(X, y)
    Xq = X[:5].copy()
    Xq[0, 2] = np.nan
    out = explain_donor_scores(model, Xq, "predict_lapse_score", baseline=X, top_k=None)
    assert np.isfinite(out["contribution"]).all()
    assert np.isnan(out.query("row == 0 and feature == 2")["value"].iloc[0])


def test_explain_categorical_dataframe_pipeline():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "region": rng.choice(["north", "south", "east"], size=300),
            "years_active": rng.integers(0, 20, size=300),
        }
    )
    y = (df["region"] == "north").astype(int)
    pipe = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(), ["region"]), remainder="passthrough"
        ),
        LapsePredictor(random_state=0),
    ).fit(df, y)
    out = explain_donor_scores(pipe, df.iloc[:20], baseline=df, top_k=1)
    mode = df["region"].mode().iloc[0]
    assert set(out["baseline"]) <= {mode, df["years_active"].median()}
    # rows whose region differs from the mode are explained by region
    differs = (df["region"].iloc[:20] != mode).to_numpy()
    assert (out.loc[differs, "feature"] == "region").all()
    assert list(out["row"]) == list(df.index[:20])


def test_explain_missing_baseline_raises():
    X, y, _ = _driver_data(100)
    model = LapsePredictor(n_estimators=5, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="baseline=X_train"):
        explain_donor_scores(model, X, "predict_lapse_score")
    with pytest.raises(ValueError, match="baseline has 2"):
        explain_donor_scores(model, X, "predict_lapse_score", baseline=[0, 0])


def test_explain_class_index_override():
    X, _, _ = _driver_data(200)
    target = np.digitize(X[:, 2], [-0.5, 0.5])
    model = MovesManagementClassifier(max_iter=20, random_state=0).fit(X, target)
    a = explain_donor_scores(model, X[:5], baseline=X, class_index=0, top_k=None)
    b = explain_donor_scores(model, X[:5], baseline=X, class_index=2, top_k=None)
    assert not np.allclose(a["contribution"], b["contribution"])


def test_explain_int_array_keeps_fractional_median():
    # An integer array (gift counts) with median 2.5 must not substitute 2.
    X = np.array([[1, 0], [2, 0], [3, 0], [4, 0]])
    model = LinearRegression().fit(X, 2.0 * X[:, 0])
    out = explain_donor_scores(model, X, "predict", baseline=X, top_k=1)
    np.testing.assert_allclose(out["baseline"].astype(float), 2.5)
    np.testing.assert_allclose(out["contribution"], 2.0 * (X[:, 0] - 2.5))


def test_explain_aligns_a_dataframe_baseline_by_column_name():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, 50), "b": rng.normal(100, 1, 50)})
    model = LinearRegression().fit(X, 2 * X["a"] + X["b"])
    row = X.iloc[[0]]
    same = explain_donor_scores(model, row, "predict", baseline=X, top_k=None)
    swapped = explain_donor_scores(
        model, row, "predict", baseline=X[["b", "a"]], top_k=None
    )
    pd.testing.assert_frame_equal(same, swapped)
    with pytest.raises(ValueError, match="missing column"):
        explain_donor_scores(model, row, "predict", baseline=X[["a"]].assign(c=1.0))


# ---------------------------------------------------------------------------
# compare_to_training: column-by-column drift report of new data
# ---------------------------------------------------------------------------

from philanthropy.inspection import compare_to_training  # noqa: E402


def _donor_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.normal(50, 10, n),
        "gift": rng.normal(100, 20, n),
        "region": rng.choice(["North", "South"], n),
    })


def test_drift_report_has_the_documented_columns():
    X = _donor_frame()
    report = compare_to_training(X, X)
    assert list(report.columns) == [
        "feature", "present", "missing_rate_train", "missing_rate_new",
        "out_of_range_rate", "new_categories",
    ]
    assert list(report["feature"]) == ["age", "gift", "region"]
    assert report.loc[[0, 1], "new_categories"].isna().all()
    assert np.isnan(report.loc[2, "out_of_range_rate"])


def test_drift_does_not_modify_the_inputs():
    X = _donor_frame()
    train, new = X.copy(), X.copy()
    compare_to_training(train, new)
    compare_to_training(train, new.to_numpy())
    pd.testing.assert_frame_equal(train, X)
    pd.testing.assert_frame_equal(new, X)


def test_drift_unchanged_sample_shows_no_shift():
    # The 1st-99th percentile leaves exactly 2% of the same rows outside.
    X = _donor_frame()
    same = compare_to_training(X, X)
    assert same.loc[0, "out_of_range_rate"] == pytest.approx(0.02, abs=0.001)
    report = compare_to_training(X, _donor_frame(seed=1))
    assert (report["present"] == "both").all()
    assert (report["missing_rate_new"] == 0.0).all()
    assert (report.loc[[0, 1], "out_of_range_rate"] <= 0.04).all()
    assert report.loc[2, "new_categories"] == []


@pytest.mark.parametrize("shift", [60, -60])
def test_drift_mean_shift_is_flagged(shift):
    # gift has a standard deviation of 20, so 60 is three of them.
    X = _donor_frame()
    report = compare_to_training(X, X.assign(gift=X["gift"] + shift))
    assert report.loc[1, "out_of_range_rate"] > 0.5
    assert report.loc[0, "out_of_range_rate"] <= 0.04


def test_drift_missing_values_are_not_counted_as_out_of_range():
    X = _donor_frame()
    new = X.copy()
    new.loc[:199, "gift"] = np.nan
    report = compare_to_training(X, new)
    assert report.loc[1, "missing_rate_new"] == pytest.approx(0.1)
    assert report.loc[1, "out_of_range_rate"] <= 0.04


def test_drift_column_that_turns_all_nan_is_flagged():
    X = _donor_frame()
    report = compare_to_training(X, X.assign(age=np.nan))
    assert report.loc[0, "missing_rate_train"] == 0.0
    assert report.loc[0, "missing_rate_new"] == 1.0
    # An all-NaN training column leaves no range to compare against.
    reverse = compare_to_training(X.assign(age=np.nan), X)
    assert np.isnan(reverse.loc[0, "out_of_range_rate"])


def test_drift_empty_new_data_gives_nan_rates():
    X = _donor_frame()
    report = compare_to_training(X, X.iloc[:0])
    assert report["missing_rate_new"].isna().all()
    assert report["out_of_range_rate"].isna().all()
    assert report.loc[2, "new_categories"] == []


def test_drift_unseen_category_is_flagged():
    X = _donor_frame()
    new = X.copy()
    new.loc[:9, "region"] = "West"
    new.loc[10:19, "region"] = "East"
    new.loc[20:29, "region"] = None
    report = compare_to_training(X, new)
    assert report.loc[2, "new_categories"] == ["West", "East"]
    assert report.loc[2, "missing_rate_new"] == pytest.approx(0.005)


def test_drift_boolean_columns_are_compared_as_categories():
    train = pd.DataFrame({"is_member": [True] * 50})
    new = pd.DataFrame({"is_member": [True] * 40 + [False] * 10})
    report = compare_to_training(train, new)
    assert report.loc[0, "new_categories"] == [False]
    assert np.isnan(report.loc[0, "out_of_range_rate"])


def test_drift_text_in_a_numeric_column_counts_as_out_of_range():
    # 100 of 2000 rows (5%) are text, on top of the ~2% baseline.
    X = _donor_frame()
    new = X.astype({"gift": object})
    new.loc[:99, "gift"] = "n/a"
    report = compare_to_training(X, new)
    assert report.loc[1, "out_of_range_rate"] >= 0.05


def test_drift_date_columns_are_skipped():
    # Also with a time zone, and when only one side was read as dates.
    train = pd.DataFrame({"last_gift": pd.date_range("2020-01-01", periods=50)})
    new = pd.DataFrame({"last_gift": pd.date_range("2024-01-01", periods=50)})
    with_tz = new.assign(last_gift=new["last_gift"].dt.tz_localize("UTC"))
    as_text = new.astype({"last_gift": str})
    pairs = [(train, new), (with_tz, with_tz), (train, as_text), (as_text, train)]
    for old, recent in pairs:
        report = compare_to_training(old, recent)
        assert np.isnan(report.loc[0, "out_of_range_rate"])
        assert report.loc[0, "new_categories"] is None
        assert report.loc[0, "missing_rate_new"] == 0.0


def test_drift_columns_are_matched_by_name_not_order():
    X = _donor_frame()
    report = compare_to_training(X, X[["region", "gift", "age"]])
    assert list(report["feature"]) == ["age", "gift", "region"]
    assert (report["present"] == "both").all()
    assert (report.loc[[0, 1], "out_of_range_rate"] <= 0.04).all()
    assert report.loc[2, "new_categories"] == []


def test_drift_unnamed_arrays_are_matched_by_position():
    X = _donor_frame()
    report = compare_to_training(X, X.to_numpy())
    assert list(report["feature"]) == [0, 1, 2]
    assert (report["present"] == "both").all()
    assert report.loc[2, "new_categories"] == []
    narrower = compare_to_training(X.to_numpy(), X.to_numpy()[:, :2])
    assert list(narrower["present"]) == ["both", "both", "train only"]
    wider = compare_to_training(X.to_numpy()[:, :2], X.to_numpy())
    assert list(wider["present"]) == ["both", "both", "new only"]
    one_column = compare_to_training(np.arange(10.0), np.arange(10.0))
    assert list(one_column["feature"]) == [0]


def test_drift_mismatched_columns_get_their_own_rows():
    X = _donor_frame()
    new = X.drop(columns="age").assign(source="event", channel="web")
    report = compare_to_training(X, new)
    assert list(report["feature"]) == [
        "age", "gift", "region", "source", "channel"
    ]
    assert list(report["present"]) == [
        "train only", "both", "both", "new only", "new only"
    ]
    assert np.isnan(report.loc[0, "missing_rate_new"])
    assert np.isnan(report.loc[3, "missing_rate_train"])
    assert np.isnan(report.loc[0, "out_of_range_rate"])


def test_drift_duplicate_column_names_raise():
    X = _donor_frame()
    dup = X.set_axis(["age", "age", "region"], axis=1)
    with pytest.raises(ValueError, match="duplicate"):
        compare_to_training(dup, X)
    with pytest.raises(ValueError, match="duplicate"):
        compare_to_training(X, dup)
    # Against an array the columns are matched by position, not by name.
    by_position = compare_to_training(dup, X.to_numpy())
    assert (by_position["present"] == "both").all()
    