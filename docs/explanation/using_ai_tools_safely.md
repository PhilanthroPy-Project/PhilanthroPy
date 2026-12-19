---
description: "What is safe to give a generative AI chat tool when working with donor data, what never to paste, and how PhilanthroPy outputs let the tool see reasons and aggregates instead of records."
---

# Using AI chat tools with donor data safely

Advancement offices are being asked to "use AI", and the easiest route is pasting a donor list into a chat tool to draft briefs, summarise giving history or pick prospects. That hands donor personal data to a third party. For an academic medical center foundation it can also hand over protected health information. Most shops have no written line between what is fine and what is not. This page draws one.

It is not legal or compliance advice, and it does not endorse or warn against any particular tool. For the regulatory side, read [Responsible Use & Compliance](compliance_considerations.md).

## Two kinds of AI

A donor score is **predictive AI**: a model you train on your own history that returns a number per donor. PhilanthroPy exists to check that kind of model. Does it beat a simple rule (`compare_to_rule`, or `philanthropy check` on the command line)? Is it fair across groups (`philanthropy.metrics`)? Is it still valid on this year's export (`compare_to_training`)? Why did each donor get their score (`explain_donor_scores`)? All of that runs on your machine and sends nothing anywhere.

A **generative chat tool** is a different risk. It sees whatever you paste, and what happens to that text afterwards is set by the vendor's terms, not by you.

## What not to paste

* Donor names, emails, phone numbers and addresses.
* Gift histories at the row level, including the amounts and dates for one named or identifiable donor.
* Wealth-screening results for specific people.
* Any clinical or encounter field: dates of service, departments, diagnoses, provider names, anything from a grateful-patient feed.
* Free-text fields such as contact notes and call reports. They name people, family members and health details, and they re-identify a donor even when the id column is gone.

For grateful-patient programs, pasting PHI into a tool you have no business associate agreement (BAA) with is a disclosure, not a shortcut. Dropping a column name is not de-identification either; see [Responsible Use & Compliance](compliance_considerations.md) for what the package does and does not do, and take specific questions to your privacy officer.

## What is generally safe to share, and why

Each of these is an aggregate or a rule, so none of them carries a donor row. "Generally" matters: look at the actual output before you paste it, because a small group or a rare value can still point at a person.

* **The `check` verdict and interval.** One line saying whether the model beat the best rule on the last complete year, with a confidence interval. It describes the model, not any donor.
* **`donor_feature_importance` output.** One row per feature with an importance score.
* **Fairness summaries by group**, with small groups suppressed.
* **`compare_to_training` drift tables.** One row per column with rates, not values.
* **An audit written from the model-audit template.** It is prose about the model and its checks. The template is being added to these docs separately; whatever you write from it should still contain no donor rows.

The snippets below share one setup. They use the synthetic panel from `make_donor_panel(random_state=0)`, train a lapse model on every year before 2023 and treat 2023 as the new export.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

from philanthropy.datasets import make_donor_panel
from philanthropy.ingest import build_snapshots

panel = make_donor_panel(random_state=0)
snap = build_snapshots(panel["gifts"], kind="lapse")
cols = ["period_total", "largest_gift", "consecutive_periods_given",
        "gift_count", "months_since_last_gift"]
train, new = snap[snap["period"] < 2023], snap[snap["period"] == 2023]
model = HistGradientBoostingClassifier(random_state=0).fit(train[cols], train["target"])
```

### Feature importance

```python
from philanthropy.inspection import donor_feature_importance

imp = donor_feature_importance(
    model, train[cols], train["target"], n_repeats=5, random_state=0
)
print(imp.round(3).to_string(index=False))
```

Output:

```text
                  feature  importance_mean  importance_std
             period_total            0.110           0.003
   months_since_last_gift            0.076           0.002
consecutive_periods_given            0.032           0.002
             largest_gift            0.000           0.000
               gift_count            0.000           0.000
```

This is a table of five feature names and five numbers. Nothing in it identifies a donor.

### Fairness summaries, with small groups suppressed

A rate computed on four people is close to a description of those four people. Count the members of each group and blank the rate where the count is below a floor you choose. The floor is a policy decision, not a package default; the example uses 20.

```python
import pandas as pd

from philanthropy.metrics import selection_rate_by_group

donors = panel["donors"].astype({"donor_id": str}).set_index("donor_id").loc[new.index]
wealth = pd.qcut(donors["wealth_estimate"], 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(object).fillna("none")
cohort = "wealth " + wealth + " / FY" + donors["first_gift_fy"].astype(int).astype(str)
flagged = (model.predict_proba(new[cols])[:, 1] > 0.5).astype(int)
rates = pd.Series(selection_rate_by_group(flagged, cohort.to_numpy()))

MIN_N = 20  # your policy; pick it with your privacy officer
report = pd.DataFrame({"n": cohort.value_counts(), "flagged_rate": rates})
report.loc[report["n"] < MIN_N, "flagged_rate"] = float("nan")
print(report.sort_values("n").iloc[[0, 1, 10, 11, -2, -1]].round(3))
print(f"{report['flagged_rate'].isna().sum()} of {len(report)} groups suppressed")
```

Output:

```text
                        n  flagged_rate
wealth Q3 / FY2023      2           NaN
wealth Q4 / FY2021      4           NaN
wealth Q1 / FY2022     11           NaN
wealth Q1 / FY2021     15           NaN
wealth Q4 / FY2018    199         0.070
wealth none / FY2018  288         0.132
13 of 28 groups suppressed
```

Groups are a wealth quartile crossed with the fiscal year of first gift (`wealth none` means no estimate on file). Counts are still shown for the suppressed rows so the reader knows why the rate is missing. If even the counts are sensitive in your setting, drop the `n` column from what you share. The same rule applies to any other breakdown: by gift officer, by region, by program.

### Drift

```python
from philanthropy.inspection import compare_to_training

print(compare_to_training(train[cols], new[cols]).round(3).to_string(index=False))
```

Output:

```text
                  feature present  missing_rate_train  missing_rate_new  out_of_range_rate new_categories
             period_total    both                 0.0               0.0              0.020           None
             largest_gift    both                 0.0               0.0              0.020           None
consecutive_periods_given    both                 0.0               0.0              0.218           None
               gift_count    both                 0.0               0.0              0.000           None
   months_since_last_gift    both                 0.0               0.0              0.010           None
```

The table reports rates, never values. `consecutive_periods_given` is a small whole number, so its training 1st to 99th percentile range is narrow and a large out-of-range share is expected there; read the column against how it is built before concluding anything.

## Drafting donor briefs without sending the donor

A gift officer often wants a few readable sentences for a call sheet. You can get them without sending the donor. Take one donor's top reasons from `explain_donor_scores`, replace the id with a placeholder, and give the tool the reasons rather than the record. Add the name back locally, after the text comes back.

The prompt below carries direction and size of effect, not the donor's actual gift amounts: "above the typical donor" instead of the dollar figure, because the figure is exactly the row-level gift history the previous section said to keep out.

```python
from philanthropy.inspection import explain_donor_scores

donor = new[cols].iloc[[0]]
reasons = explain_donor_scores(model, donor, baseline=train[cols], top_k=3)
reasons["row"] = "DONOR_A"  # the real id never leaves this machine

lines = []
for r in reasons.itertuples():
    side = "above" if r.value > r.baseline else "below"
    push = "raises" if r.contribution > 0 else "lowers"
    lines.append(
        f"- {r.feature}: {side} the typical donor, which {push} the score "
        f"by about {abs(r.contribution):.2f}"
    )
prompt = (
    f"Write a three-sentence prospect brief for {reasons['row'].iloc[0]} "
    "from these model reasons only. Do not invent facts.\n" + "\n".join(lines)
)
print(prompt)
```

Output:

```text
Write a three-sentence prospect brief for DONOR_A from these model reasons only. Do not invent facts.
- period_total: above the typical donor, which raises the score by about 0.18
- months_since_last_gift: above the typical donor, which raises the score by about 0.10
- consecutive_periods_given: above the typical donor, which lowers the score by about 0.01
```

The pattern is: score locally, explain locally, send only the prompt text printed above, and keep the mapping from `DONOR_A` back to a real person on your side. Keep a copy of what you sent, so you can answer later for what left the building.

Two limits to respect. First, never add a notes or call-report field to the prompt "for color". Free text is where re-identification happens. Second, the reasons describe the model, not the donor, so the brief can only say what the model weighed; ask the tool not to invent facts and read what comes back before it goes in a donor file.

## Questions to ask an AI vendor before using it with donor data

Get written answers before any donor data goes in, and keep them with your vendor file.

1. **Retention.** How long are inputs and outputs stored, and can retention be set to zero?
2. **Training.** Are your inputs used to train or improve models, by default or at all?
3. **Region.** Where is data processed and stored, and does that match your policy or contract?
4. **Agreements.** Will they sign a data processing agreement (DPA), and, if PHI could be involved, a BAA?
5. **Access logging.** Who at the vendor can read your inputs, and is that access logged?
6. **Deletion.** Can you have your data deleted on request, and how do you confirm it happened?

If an answer is "we don't know" or "see our marketing page", treat it as a no.

## What this page is not

It is not legal or compliance advice. Your counsel and privacy officer decide what is allowed at your institution. It is also not an endorsement of any tool: it names none, on purpose, because the right answer depends on the contract you sign, not on a product.
