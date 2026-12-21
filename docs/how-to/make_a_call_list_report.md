# Make a call list report

`philanthropy score` gives you a CSV of numbers. A gift officer wants a short list of who to call and why. `philanthropy report` scores a features file and writes one self-contained HTML page: the top donors, a High / Medium / Low band for each, two or three plain-English reasons, and a note on how far to trust the list.

!!! warning "The page is a donor list"
    The HTML holds donor ids, and donor names if you pass `--names`. Store it, email it and print it the way you would any donor list. Nothing is sent anywhere: the file is written to the path you give and the page has no JavaScript and loads nothing from the internet.

## Run it

You need a saved model and a features CSV (see [Use the CLI](use_the_cli.md) for `features` and `train`).

```bash
philanthropy train --data features_train.csv --target is_major_donor \
    --features total_gift_amount,years_active,event_attendance_count --out model.joblib

philanthropy report --model model.joblib --data features.csv --out report.html \
    --top 20 --names names.csv --training features_train.csv
```

```text
Trained DonorPropensityModel on 200 rows; saved to model.joblib
Wrote call list of 20 donors to report.html
```

Open `report.html` in a browser; it prints on paper.

| Flag | What it does |
|---|---|
| `--top` | How many donors to list (default 50). |
| `--names` | Optional CSV with `contact_id` and `display_name`. Names are joined into the page only and never reach the model. Without it the page shows ids (the `contact_id` column, else the row number). |
| `--training` | The features CSV the model was trained on. Adds a warning box at the top if a column looks badly different (see below) and is used as the "typical donor" for the reasons. Without it the median of the scored file is used instead. |
| `--verdict` | The verdict line from `philanthropy check`, copied into the trust note. |

## How to read it

**Bands.** Donors are ranked across the whole scored file, not just the list. The top 20% of the file is High, the next 30% Medium and the rest Low. The raw score sits in a smaller column. It ranks donors; it is not a probability of giving.

**Reasons.** Each reason comes from [`explain_donor_scores`](explain_a_donor_score.md): the three features that moved that donor's score most, with the donor's own value, for example "Attended 15 events (pushes the score up)". Features the page has no wording for read "`column` is higher than a typical donor". A feature that did not change the score is not listed.

**Trust note.** Always shown. The model file does not store the training date range or row count, so the note gives the row count of the `--training` file when you pass one. If you did not pass `--verdict`, it says the model has not been checked against the simple rule and shows the `philanthropy check` command to run. See [Run the check on your own donor score](run_the_check_on_your_donor_score.md).

**Drift warning.** With `--training`, an orange box appears when a column has more than 10% of its new values outside the training 1st to 99th percentile range, missing values up by more than 10 points, new categories, or a column present on only one side. Scores on such a file deserve extra caution.
