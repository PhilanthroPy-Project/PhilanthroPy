# Write a model audit

Before a donor score is used, a board, a compliance officer or (for grateful-patient programs) an IRB will ask two things: how do you know it works, and how do you know it is fair? This page runs the four checks the package already has, then puts the results into one fill-in page a non-technical reader can sign off on.

Every number below comes from `make_donor_panel(random_state=0)`, a synthetic panel. The numbers show the shape of the audit, not what your program will see.

## What this audit is not

It is not a legal review and not a HIPAA determination. A passing fairness ratio does not certify a model as non-discriminatory, and nothing here tells you whether you may use a given data field. Read [Compliance considerations](../explanation/compliance_considerations.md) and involve your compliance and equity stakeholders before the score reaches production.

## The worked example

```python
import numpy as np
import pandas as pd

from philanthropy.datasets import make_donor_panel
from philanthropy.inspection import compare_to_training
from philanthropy.metrics import (
    demographic_parity_difference,
    disparate_impact_ratio,
    selection_rate_by_group,
)
from philanthropy.model_selection import compare_to_rule
from philanthropy.models import DonorPropensityModel
from philanthropy.preprocessing import RFMTransformer

panel = make_donor_panel(random_state=0)
gifts, donors = panel["gifts"], panel["donors"]
print(len(donors), len(gifts), gifts["gift_date"].min().date(), gifts["gift_date"].max().date())
```

```
3000 10378 2017-07-01 2024-06-29
```

That is the training-data line of the template: 3,000 donors, 10,378 gifts, 1 July 2017 to 29 June 2024.

### Does it beat the rule?

`compare_to_rule` is what `philanthropy check` runs. It trains on every labelled fiscal year but the last, then compares the model with the best of a few fixed rules on that last year. The loop below prints the same lines the CLI does. The CLI needs a CRM export in one of its supported formats, so on a file of your own, run `philanthropy check` instead (see [Use the CLI](use_the_cli.md#check-the-model-against-the-simple-rule-on-your-own-file)).

```python
r = compare_to_rule(gifts, task="response")
print(f"verdict: {r['verdict']}")
print(f"use: {'the model' if r['method'] == 'model' else 'the rule'}")
print(f"rule: {r['rule']} (best of {r['n_rules_tried']})")
print(f"test fiscal year: {r['test_fiscal_year']} ({r['n_train']} training rows, {r['n_test']} test rows)")
print(f"{r['metric']}: model {r['model_value']:.3f}, rule {r['rule_value']:.3f}")
lo, hi = r["difference_ci"]
print(f"model - rule, 95% interval: {lo:.3f} to {hi:.3f}")
```

```
verdict: Loses to the rule
use: the rule
rule: lifetime total (best of 4)
test fiscal year: 2022 (8852 training rows, 2675 test rows)
top10pct_hit_rate: model 0.769, rule 0.825
model - rule, 95% interval: -0.097 to -0.004
```

On this panel the model loses: the whole interval sits below zero. A board should hear that before anything else. The rest of the audit still has a use, because it is what you would run on a model that did beat the rule, and it is shown here on the model so the template has numbers in every section.

### Is it fair?

The panel has no demographic columns, so the group here is whether a donor has a wealth estimate on file, which is a real column in `donors`. On your file, use the protected attribute your compliance team names, joined in for the audit only and never as a model feature. Build the score as of 30 June 2022, using only gifts dated on or before that day, and judge it on the next fiscal year.

```python
def snapshot(cutoff):
    g = gifts[gifts["gift_date"] <= cutoff]
    return RFMTransformer(reference_date=cutoff, as_of=cutoff).fit_transform(g).set_index("donor_id")


def gave_in(fy):
    return set(gifts.loc[gifts["fiscal_year"] == fy, "donor_id"])


cols = ["recency", "frequency", "monetary"]
train, new = snapshot("2022-06-30"), snapshot("2023-06-30")
y = train.index.isin(gave_in(2023)).astype(int)
model = DonorPropensityModel(n_estimators=50, random_state=0).fit(train[cols].to_numpy(), y)

# Flag the top 10% of the file being scored.
scores = model.predict_affinity_score(new[cols].to_numpy())
flag = (scores >= np.quantile(scores, 0.9)).astype(int)

has_estimate = donors.set_index("donor_id").loc[new.index, "wealth_estimate"].notna()
group = has_estimate.map({True: "on file", False: "missing"}).to_numpy()
print(len(train), len(new), flag.sum())
print({k: round(v, 3) for k, v in selection_rate_by_group(flag, group).items()})
print(round(disparate_impact_ratio(flag, group), 3), round(demographic_parity_difference(flag, group), 3))
```

```
2675 2744 275
{'missing': 0.112, 'on file': 0.095}
0.849 0.017
```

Donors without a wealth estimate are selected at 11.2% and donors with one at 9.5%. The disparate-impact ratio is 0.849, above the four-fifths line of 0.8, and the difference is 1.7 percentage points. See [Audit score fairness](audit_score_fairness.md) for the threshold sweep and per-group accuracy. Say in the audit which groups you could not check because your CRM does not hold the attribute.

### Is it still valid?

`compare_to_training` compares the file about to be scored with the file the model was trained on. It only reports.

```python
print(compare_to_training(train[cols], new[cols]).round(3).to_string(index=False))
```

```
  feature present  missing_rate_train  missing_rate_new  out_of_range_rate new_categories
  recency    both                 0.0               0.0              0.053           None
frequency    both                 0.0               0.0              0.108           None
 monetary    both                 0.0               0.0              0.031           None
```

Nothing is missing on either side. A year on, 5.3%, 10.8% and 3.1% of donors fall outside the training 1st to 99th percentile, which is the number to watch from year to year.

### Is it calibrated?

Calibration asks whether a 0.3 means about 30%. A dedicated calibration how-to is not part of the package docs yet. Today, `DonorPropensityModel.predict_affinity_score` is a 0 to 100 ranking score, not a probability, and its docstring says so. For a probability check, compare the predicted share with the observed share in score bins on the following year, using scikit-learn's `calibration_curve`:

```python
from sklearn.calibration import calibration_curve

y_next = new.index.isin(gave_in(2024)).astype(int)
p = model.predict_proba(new[cols].to_numpy())[:, 1]
observed, predicted = calibration_curve(y_next, p, n_bins=5, strategy="quantile")
print(pd.DataFrame({"mean_predicted": predicted.round(3), "observed": observed.round(3)}).to_string(index=False))
```

```
 mean_predicted  observed
          0.253     0.281
          0.368     0.355
          0.487     0.414
          0.609     0.546
          0.805     0.703
```

The model runs high in the upper bins (0.805 predicted against 0.703 observed). That goes under known limits, not under a pass.

## The template

Copy this block, fill the brackets, and attach the printed output of each check. The filled-in values are from the example above.

````markdown
# Model audit: [score name]

**Date:** [date of audit]  **Prepared by:** [name, role]

## 1. Purpose and audience
What the score is for: [for example, ranking donors for a spring appeal]
What it must not be used for: [for example, deciding who is excluded from stewardship]
Who will see the score: [roles]

## 2. Training data
Source system: [CRM and export name]
Date range: [2017-07-01 to 2024-06-29]
Rows: [3,000 donors, 10,378 gifts]
Cutoff used to build features: [2022-06-30]

## 3. Does it beat the simple rule?
Verdict: [Loses to the rule]  Use: [the rule]
Best rule: [lifetime total]  Test year: [FY2022, 2,675 test rows]
Model minus rule, 95% interval: [-0.097 to -0.004]

## 4. Is it fair?
Decision threshold audited: [top 10% of scores]
Groups checked: [wealth estimate on file / missing]
Selection rate by group: [missing 11.2%, on file 9.5%]
Disparate-impact ratio: [0.849]  Difference: [1.7 percentage points]
Groups not checked, and why: [attribute not held in the CRM]

## 5. Is it still valid?
Compared against: [training features as of 2022-06-30]
Columns with missing values or new categories: [none]
Largest share outside the training range: [10.8%, frequency]

## 6. Is it calibrated?
Method: [predicted vs observed share by score quintile, next fiscal year]
Result: [runs high in upper bins: 0.805 predicted, 0.703 observed]

## 7. Known limits
[Bullets: groups too small to judge, fields that proxy for protected traits,
years the model has not seen, anything a reader could misuse the score for.]

## 8. Review
Reviewed by: [names and roles]  Date: [date]
Next review due: [date, or the event that triggers one, such as a CRM migration]
Compliance review done separately: [yes/no, by whom]
````
