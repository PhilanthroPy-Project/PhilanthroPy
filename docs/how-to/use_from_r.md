---
description: "Use PhilanthroPy from R with reticulate: read a CRM gift export, check the model against the rule, fit and score, explain, and get data.frames back. Or call the CLI and read CSVs."
---

# Use PhilanthroPy from R

PhilanthroPy is a Python package, but the whole workflow runs from R through [`reticulate`](https://rstudio.github.io/reticulate/): read a CRM export, check the model against the simple rule, score donors, explain a score, and get a `data.frame` back at each step. If you would rather not touch Python objects at all, [the last section](#or-skip-python-objects-entirely) drives the command line from R and reads the CSVs it writes.

Every snippet below was run in one R session against the synthetic panel from `datasets$make_donor_panel(random_state = 0L)`, so you can reproduce the output without a file. Versions used: R 4.6.1, reticulate 1.48.0, Python 3.13.11, philanthropy 0.10.0. Your numbers will match only if the library version does; the dates print in your own time zone (see step 2).

## 1. Setup

Install `reticulate`, then give it a Python that has `philanthropy`. Either let it create the environment:

```r
install.packages("reticulate")
library(reticulate)

virtualenv_create("r-philanthropy")
py_install("philanthropy", envname = "r-philanthropy")
use_virtualenv("r-philanthropy", required = TRUE)
```

or point it at a virtualenv you already have (`pip install philanthropy` run inside it; this form was not run for this page, the `py_install` form above was):

```r
library(reticulate)
use_virtualenv("~/venvs/philanthropy", required = TRUE)   # or use_python("/path/to/bin/python", required = TRUE)
```

Call this before the first `import()`; once Python has started in an R session it cannot be switched. Confirm which Python you got and that it can see the package:

```r
py_config()$python
#> [1] "/Users/me/venvs/philanthropy/bin/python"
py_module_available("philanthropy")
#> [1] TRUE
```

Then import the pieces used on this page:

```r
datasets        <- import("philanthropy.datasets")
ingest          <- import("philanthropy.ingest")
model_selection <- import("philanthropy.model_selection")
models          <- import("philanthropy.models")
inspection      <- import("philanthropy.inspection")
```

!!! warning "Write `1000L`, not `1000`"

    `reticulate` passes a bare R number as a double, and scikit-learn rejects a float wherever it expects an integer (`n_estimators`, `random_state`, `top_k`, ...). Write `100L`, `0L`, `2L`. The failure surfaces inside the library and does not mention R:

    ```
    InvalidParameterError: The 'n_estimators' parameter of RandomForestClassifier must be an int in the range [1, inf). Got 100.0 instead.
    ```

## 2. Read a gift export

The synthetic panel has gift rows as a `data.frame`. This writes them out in the shape of a CiviCRM contribution export, so there is a real CSV to read:

```r
panel <- datasets$make_donor_panel(random_state = 0L)
g <- panel$gifts

gifts <- data.frame(
  contact_id          = g$donor_id,
  receive_date        = format(g$gift_date, "%Y-%m-%d", tz = "UTC"),
  total_amount        = round(g$gift_amount, 2),
  contribution_status = "Completed"
)
write.csv(gifts, "gifts.csv", row.names = FALSE)
head(read.csv("gifts.csv"), 3)
#>   contact_id receive_date total_amount contribution_status
#> 1        516   2017-07-01       922.84           Completed
#> 2        481   2017-07-01       657.98           Completed
#> 3       2194   2017-07-01      2112.72           Completed
```

`read_gifts` reads the file and rolls it up to one row per donor. Use your own CRM's name for `source` (see `ingest$GIFT_SOURCES` for the list):

```r
feats <- ingest$read_gifts("gifts.csv", source = "civicrm")
class(feats)
#> [1] "data.frame"
```

It is already a plain `data.frame`. `import()` converts pandas objects to R automatically, so you do not need `py_to_r` here. If you want the Python object (to chain pandas methods), import with `convert = FALSE` and convert yourself:

```r
raw <- import("philanthropy.ingest", convert = FALSE)$read_gifts("gifts.csv", source = "civicrm")
class(raw)[1]
#> [1] "pandas.DataFrame"
class(py_to_r(raw))
#> [1] "data.frame"
```

### The `contact_id` index becomes row names

The donor id is the pandas index, and R has no index, so it arrives as row names (as character):

```r
head(rownames(feats))
#> [1] "0"    "1"    "10"   "100"  "1000" "1001"
```

Move it into a column so it survives a `merge` or a `write.csv`. In base R:

```r
feats$contact_id <- rownames(feats)
rownames(feats) <- NULL
head(feats[, c("contact_id", "total_gift_amount", "gift_count")], 3)
#>   contact_id total_gift_amount gift_count
#> 1          0           2721.28          4
#> 2          1           2613.88          5
#> 3         10            973.38          2
```

With the tidyverse, `tibble::rownames_to_column(feats, "contact_id")` does the same in one call.

### Dates arrive as a time zone away

Date columns come across as `POSIXct` timestamps at midnight UTC. R prints them in your local zone, so in the US they look like the evening before:

```r
feats$first_gift_date[1:2]
#> [1] "2019-03-11 19:00:00 CDT" "2017-10-10 19:00:00 CDT"
as.Date(feats$first_gift_date[1:2])
#> [1] "2019-03-12" "2017-10-11"
```

`as.Date()` on a `POSIXct` reads it in UTC, which gives the right calendar day. Use it before you group by date or join to anything else.

## 3. Check before you trust

Before relying on a model's ranking, ask whether it beats a rule that costs nothing. `compare_to_rule` takes a gift log (`donor_id`, `gift_date`, `gift_amount`) and returns a Python dict, which reticulate hands back as a named R `list`:

```r
gift_log <- data.frame(
  donor_id    = g$donor_id,
  gift_date   = as.Date(g$gift_date),
  gift_amount = g$gift_amount
)
res <- model_selection$compare_to_rule(
  gift_log, task = "lapse", n_bootstrap = 200L, random_state = 0L
)
class(res)
#> [1] "list"
res$verdict
#> [1] "About the same as the rule"
res$rule
#> [1] "months since last gift"
c(model = res$model_value, rule = res$rule_value)
#>     model      rule 
#> 0.5185185 0.4814815 
unlist(res$difference_ci)
#> [1] -0.07171296  0.13333333
```

The interval on `model - rule` spans zero, so the verdict is a tie, and a tie goes to the rule. That is the rule from [Run the check on your own donor score](run_the_check_on_your_donor_score.md): use the model only when its whole interval is above the rule's. A tuple such as `difference_ci` becomes a two-element list, hence `unlist()`.

## 4. Fit and score

Build one row per donor from gifts through fiscal 2023, and label whether the donor gave in fiscal 2024. The second argument to `read_gifts` takes a `data.frame` directly, and `reference_date` pins recency to the cutoff:

```r
past <- gifts[g$fiscal_year <= 2023, ]
train_feats <- ingest$read_gifts(past, source = "civicrm", reference_date = "2023-06-30")
train_feats$donor_id <- as.integer(rownames(train_feats))
rownames(train_feats) <- NULL
train_feats$gave_next_year <- as.integer(
  train_feats$donor_id %in% g$donor_id[g$fiscal_year == 2024]
)
df <- merge(train_feats, panel$donors, by = "donor_id")
df$employer <- factor(df$employer)
table(df$gave_next_year)
#> 
#>    0    1 
#> 1482 1262 
```

Fit `DonorPropensityModel` (note `100L` and `0L`). Passing the `data.frame` as it stands fails, because the `factor` column reaches Python as strings and the model wants numbers:

```r
cols  <- c("total_gift_amount", "gift_count", "years_active", "recency_days", "wealth_estimate")
model <- models$DonorPropensityModel(n_estimators = 100L, random_state = 0L)
model$fit(df[c(cols, "employer")], df$gave_next_year)
#> Error in py_call_impl(callable, call_args$unnamed, call_args$named) : 
#>   ValueError: could not convert string to float: 'Kestrel Capital'
```

Encode the factor first. `model.matrix` turns it into 0/1 columns, but by default it silently drops every row that has an `NA`, and `wealth_estimate` has 802 of them here. Build the matrix through `model.frame(..., na.action = na.pass)` so no donor disappears (the model handles `NaN` itself):

```r
X <- model.matrix(~ . - 1, model.frame(~ ., df[c(cols, "employer")], na.action = na.pass))
dim(X)
#> [1] 2744   10
nrow(df)
#> [1] 2744
X <- as.data.frame(X)   # keeps column names for the explanation in step 5
invisible(model$fit(X, df$gave_next_year))
df$score <- as.numeric(model$predict_affinity_score(X))
summary(df$score)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>   10.84   30.51   44.16   45.99   60.04   91.86 
head(df[order(-df$score), c("donor_id", "score")], 3)
#>      donor_id score
#> 1296     1405 91.86
#> 1486     1612 90.37
#> 46         48 90.07
```

Scores are 0 to 100 affinity scores, returned as a numeric vector. Without the `na.pass` step the matrix has 1,942 rows against 2,744 labels, and `fit` stops with "inconsistent numbers of samples".

## 5. Explain

`explain_donor_scores` says which features moved each donor's score. Give it the rows to explain, the scoring method name, and the training matrix as the baseline. It returns a long `data.frame`, `top_k` rows per donor:

```r
top <- order(-df$score)[1:3]
why <- inspection$explain_donor_scores(
  model, X[top, ], "predict_affinity_score", baseline = X, top_k = 2L
)
class(why)
#> [1] "data.frame"
why$donor_id <- df$donor_id[as.integer(why$row)]
why
#>    row rank           feature    value  baseline contribution donor_id
#> 1 1296    1 total_gift_amount  6988.65  1631.155        28.55     1405
#> 2 1296    2   wealth_estimate 309479.4 61809.275        20.45     1405
#> 3 1486    1 total_gift_amount  6616.53  1631.155        29.03     1612
#> 4 1486    2   wealth_estimate 265238.1 61809.275        23.76     1612
#> 5   46    1 total_gift_amount  8861.17  1631.155        32.11       48
#> 6   46    2   wealth_estimate 280563.5 61809.275        25.91       48
```

`row` is the R row name of the matrix you passed, so it joins back to the donor table. Read the contribution as "points of score this feature added compared with a typical donor". See [Explain a donor's score](explain_a_donor_score.md) for what that does and does not mean.

## Or skip Python objects entirely

If you only want the answers, call the command line and read the CSVs. This needs no `import()`, no `L` suffixes and no type conversion. `philanthropy` has to be on the `PATH` of the R session (for a virtualenv, put its `bin` directory there, or pass the full path to the executable as the first argument of `system2`).

```r
out <- system2(
  "philanthropy",
  c("check", "--task", "lapse", "--source", "civicrm", "--data", "gifts.csv"),
  stdout = TRUE
)
cat(out, sep = "\n")
#> verdict: About the same as the rule
#> use: the rule
#> rule: months since last gift (best of 3)
#> test fiscal year: 2022 (3693 training rows, 1350 test rows)
#> top10pct_hit_rate: model 0.504, rule 0.481
#> model - rule, 95% interval: -0.086 to 0.124
```

The numbers differ slightly from step 3 because the CLI reads the rounded amounts in `gifts.csv` and uses 1000 bootstrap resamples, but the verdict is the same. Build the donor-level feature table the same way and read it back:

```r
status <- system2(
  "philanthropy",
  c("features", "--source", "civicrm", "--data", "gifts.csv", "--out", "features.csv")
)
status
#> [1] 0
f <- read.csv("features.csv")
dim(f)
#> [1] 2781   12
head(f[, c("contact_id", "total_gift_amount", "gift_count", "recency_days")], 3)
#>   contact_id total_gift_amount gift_count recency_days
#> 1          0           2721.28          4          118
#> 2          1           2613.88          5          706
#> 3         10            973.38          2         1019
```

Here `contact_id` is an ordinary column, so there is no row-name step. `system2` returns the exit status (`0` is success); with `stdout = TRUE` it returns the output lines and puts the status in an attribute, which is non-zero when the command fails. See [Use the CLI](use_the_cli.md) for `train`, `score` and `validate`, which work the same way.
