# Check whether a donor score is calibrated

A score of 0.3 should mean that about 30% of the donors who get it give. Before a gift officer reads the number that way, check it on a year the model never saw. This page does that with `DonorPropensityModel` and scikit-learn's `calibration_curve`, on the synthetic panel from `make_donor_panel`, so it needs no download.

!!! note "Ranking is not calibration"
    A model can order donors well and still be off on the level. Ranking decides who goes on the mailing list. Calibration decides whether "0.3" can be quoted as a rate. Check the one you plan to use.

## Build one row per donor, labelled by the next year

Each snapshot describes what was known at the end of a fiscal year and is labelled with whether the donor gave in the year after. Training uses the earlier years, one snapshot is held back for calibration, and the last year is the one you score.

```python
import numpy as np
import pandas as pd
from philanthropy.datasets import make_donor_panel

gifts = make_donor_panel(n_donors=6000, random_state=0)["gifts"]


def snapshot(as_of_fy):
    """One row per donor who had given by `as_of_fy`, labelled with the next year."""
    past = gifts[gifts["fiscal_year"] <= as_of_fy]
    X = past.groupby("donor_id").agg(
        n_gifts=("gift_amount", "size"),
        total=("gift_amount", "sum"),
        last_fy=("fiscal_year", "max"),
        first_fy=("fiscal_year", "min"),
    )
    X["years_since_last"] = as_of_fy - X.pop("last_fy")
    X["tenure"] = as_of_fy - X.pop("first_fy")
    gave_next = set(gifts.loc[gifts["fiscal_year"] == as_of_fy + 1, "donor_id"])
    y = X.index.isin(gave_next).astype(int)
    return X, y


train = [snapshot(fy) for fy in (2020, 2021)]
X_train = pd.concat([X for X, _ in train])
y_train = np.concatenate([y for _, y in train])
X_cal, y_cal = snapshot(2022)    # kept aside for the fix further down
X_test, y_test = snapshot(2023)  # scored against what happened in FY2024
```

On your own file, replace `gifts` with your gift export and keep the shape of the idea: features from before the cutoff, label from after it.

## Compare predicted and actual, decile by decile

```python
from sklearn.calibration import calibration_curve
from philanthropy.models import DonorPropensityModel

model = DonorPropensityModel(random_state=0).fit(X_train, y_train)
p = model.predict_proba(X_test)[:, 1]


def decile_table(y, p):
    actual, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return pd.DataFrame({
        "decile": range(1, len(actual) + 1),
        "predicted": predicted.round(3),
        "actual": actual.round(3),
        "gap": (predicted - actual).round(3),
    })


print(decile_table(y_test, p))
```

`strategy="quantile"` puts the same number of donors in each bin, so decile 10 is your top tenth of the list. Output:

| decile | predicted | actual | gap |
|---|---|---|---|
| 1 | 0.279 | 0.201 | 0.079 |
| 2 | 0.387 | 0.264 | 0.123 |
| 3 | 0.458 | 0.320 | 0.138 |
| 4 | 0.537 | 0.367 | 0.171 |
| 5 | 0.590 | 0.436 | 0.154 |
| 6 | 0.621 | 0.485 | 0.136 |
| 7 | 0.652 | 0.511 | 0.141 |
| 8 | 0.729 | 0.583 | 0.146 |
| 9 | 0.793 | 0.716 | 0.077 |
| 10 | 0.826 | 0.804 | 0.022 |

`gap` is predicted minus actual.

## Read the table

* **A positive gap means the model is over-confident** in that decile: it said more donors would give than did. Here, middle deciles promise 0.65 and deliver 0.51. A mailing budget planned on the predicted response would be short by about a fifth.
* **A negative gap means it is under-confident**: more donors gave than the score implied. You would be under-investing in that group.
* The order is still right (actual rises with every decile), so the list ranks well. It is the level that cannot be quoted. This panel has a sector-wide drop in giving in later years, which is exactly what a model trained on earlier years cannot know.
* Each decile holds a few hundred donors, so gaps of a point or two are noise. On a small file, use fewer bins.

## Fix the level with a sigmoid recalibration, on a fold the model has not seen

If you do need the score to read as a rate, fit a calibrator on a later fold that the model was not trained on. Calibrating on the training rows would learn the model's overfitting, not its real hit rate.

scikit-learn 1.6 deprecated `cv="prefit"`. Wrap the already-fitted model in `FrozenEstimator` instead, so only the calibrator is fitted:

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
calibrated.fit(X_cal, y_cal)

p_cal = calibrated.predict_proba(X_test)[:, 1]
print(decile_table(y_test, p_cal))
```

| decile | predicted | actual | gap |
|---|---|---|---|
| 1 | 0.221 | 0.201 | 0.021 |
| 2 | 0.312 | 0.264 | 0.048 |
| 3 | 0.383 | 0.320 | 0.063 |
| 4 | 0.467 | 0.367 | 0.100 |
| 5 | 0.525 | 0.436 | 0.089 |
| 6 | 0.559 | 0.485 | 0.074 |
| 7 | 0.592 | 0.511 | 0.081 |
| 8 | 0.670 | 0.583 | 0.088 |
| 9 | 0.729 | 0.716 | 0.013 |
| 10 | 0.757 | 0.804 | -0.047 |

The gaps shrink but do not vanish, because the calibration fold (FY2022 to FY2023) is itself a year earlier than the one being scored. Recalibration corrects the level the model had at the calibration date, not a year that drifted again. Calibrate on the most recent year you have labels for, and re-run this check each year.

## Check you are not calibrating twice

The library already calibrates in one place and deliberately not in another:

* `MajorGiftClassifier` is Platt-calibrated internally, over 5 folds. Do not wrap it again. Run the decile table on it as it is.
* `DonorPropensityModel` is a random forest and its probabilities are not calibrated. Its docstring records that an isotonic wrapper (`CalibratedClassifierCV(method="isotonic", cv=5)`) lowered the top-10% hit rate on all five KDD Cup 1998 seeds. If you only use the model to rank, leave it alone.

So the default is to check calibration on a later year of your own file, and re-fit a calibrator only when you need the score to read as a rate and the table shows a gap that matters.
