# API Reference

The API reference is generated automatically from the Python docstrings. Select a specific module below or from the sidebar navigation.

* [Preprocessing](preprocessing.md)
* [Models](models.md)
* [Metrics](metrics.md)
* [Model Selection](model_selection.md)
* [Inspection](inspection.md)
* [Datasets](datasets.md)
* [Ingest](ingest.md)
* [Visualisation](visualisation.md)
* [Utils](utils.md)
* [Experimental](experimental.md)
* [CLI](cli.md)

## Stability tiers

PhilanthroPy follows [Semantic Versioning](https://semver.org). Which promise applies to a symbol depends on its tier.

| Tier | Promise | Breaking change requires |
|---|---|---|
| **Tier 1: Stable** | The signature and the meaning of the return value are fixed. | A major release, preceded by one full published minor emitting `DeprecationWarning`. |
| **Tier 2: Beta** | Works and is tested, but the shape may still move. | A minor release, called out under **Breaking** in [CHANGELOG.md](https://github.com/PhilanthroPy-Project/PhilanthroPy/blob/main/CHANGELOG.md). |
| **Tier 3: Experimental** | No guarantees at all. May change or disappear without a deprecation cycle. | Nothing. |

Everything reachable from `philanthropy.__all__` is listed below. A symbol not listed here is not public, whatever its name looks like.

### Tier 1: Stable

| Symbol | Module |
|---|---|
| `CRMCleaner`, `FiscalYearTransformer`, `RFMTransformer` | `preprocessing` |
| `WealthScreeningImputer`, `WealthScreeningImputerKNN`, `WealthPercentileTransformer` | `preprocessing` |
| `ShareOfWalletScorer`, `PlannedGivingSignalTransformer` | `preprocessing` |
| `DonorPropensityModel`, `MajorGiftClassifier`, `LapsePredictor` | `models` |
| `PlannedGivingIntentScorer`, `ShareOfWalletRegressor`, `MovesManagementClassifier` | `models` |
| `PropensityScorer` | `models` |
| every function in `philanthropy.metrics` | `metrics` |
| `FiscalYearGroupedSplitter`, `compare_to_rule` | `model_selection` |
| `generate_synthetic_donor_data`, `load_ciob_fundraising` | `datasets` |
| `save_model`, `load_model`, `make_donor_dataset` | `utils` |
| `donor_feature_importance` | `inspection` |

### Tier 2: Beta

| Symbol | Module | Why not Tier 1 |
|---|---|---|
| `EncounterTransformer`, `EncounterRecencyTransformer` | `preprocessing` | Clinical schema conventions are still settling across AMCs. |
| `GratefulPatientFeaturizer` | `preprocessing` | Default service-line capacity weights are illustrative, not benchmarked. |
| `DischargeToSolicitationWindowTransformer` | `preprocessing` | Window bounds and the position-score curve may be re-tuned. |
| `SolicitationWindowTransformer` | `preprocessing` | Supported alias of the above; shares its tier. |
| `MatchingGiftFeaturizer` | `preprocessing` | The employer-normalisation rules will grow. |
| `AskAmountRecommender` | `models` | The ask-ladder multipliers are a heuristic. |
| `suggest_ask` | `models` | New; the default `stretch` (10%) and `round_to` ($25) are policy choices, not estimates, and may change. |
| `constituent_events_to_features`, `read_constituent_events` | `ingest` | Tracks the UniSchema `ConstituentEvent` schema, which is versioned upstream. |
| `civicrm_contributions_to_features`, `read_civicrm_contributions` | `ingest` | Tracks CiviCRM's contribution export labels and APIv4 field names, which move with the CRM. |
| `raisers_edge_gifts_to_features`, `read_raisers_edge_gifts`, `DEFAULT_EXCLUDED_GIFT_TYPES` | `ingest` | Tracks Raiser's Edge export labels and the RE NXT gift-type vocabulary; the excluded-type default will grow as real exports arrive. |
| `blackbaud_crm_revenue_to_features`, `read_blackbaud_crm_revenue`, `DEFAULT_INCLUDED_REVENUE_TYPES` | `ingest` | Tracks Blackbaud CRM's export labels and the revenue-type vocabulary; the allowlist default will grow as real exports arrive. |
| `npsp_opportunities_to_features`, `read_npsp_opportunities`, `DEFAULT_INCLUDED_STAGES` | `ingest` | Tracks NPSP Opportunity export labels and a per-org-configurable stage vocabulary; the closed/won allowlist will grow as real exports arrive. |
| `nonprofit_cloud_gifts_to_features`, `read_nonprofit_cloud_gifts`, `DEFAULT_INCLUDED_GIFT_TRANSACTION_STATUSES` | `ingest` | Tracks Nonprofit Cloud GiftTransaction export labels and a gift status vocabulary; the status allowlist will grow as real exports arrive. |
| `bloomerang_transactions_to_features`, `read_bloomerang_transactions`, `DEFAULT_EXCLUDED_ENTRY_TYPES` | `ingest` | Tracks Bloomerang's REST API entry-type vocabulary and export labels; the excluded-type default will grow as real exports arrive. |
| `donorperfect_gifts_to_features`, `read_donorperfect_gifts`, `DEFAULT_EXCLUDED_RECORD_TYPES` | `ingest` | Tracks DonorPerfect's `record_type` vocabulary and export labels; the excluded-type default will grow as real exports arrive. |
| `little_green_light_gifts_to_features`, `read_little_green_light_gifts`, `DEFAULT_EXCLUDED_LGL_GIFT_TYPES` | `ingest` | Tracks Little Green Light gift export labels and gift-type vocabulary; the excluded-type default may grow as documented LGL export variants are encountered. |
| `ellucian_advance_gifts_to_features`, `read_ellucian_advance_gifts`, `DEFAULT_EXCLUDED_ADVANCE_TRANSACTION_TYPES` | `ingest` | Tracks Ellucian CRM Advance transaction export labels and its pledge-type vocabulary, which each site validates against its own `tms_pledge_type` table; the excluded-type default will grow as real exports arrive. |
| `neon_donations_to_features`, `read_neon_donations`, `DEFAULT_EXCLUDED_NEON_DONATION_TYPES` | `ingest` | Tracks Neon CRM's donation export labels and its Donation Type vocabulary; the report-builder column labels are accepted as documented aliases and may grow as real exports arrive. |
| `givebutter_transactions_to_features`, `read_givebutter_transactions`, `DEFAULT_INCLUDED_GIVEBUTTER_STATUSES` | `ingest` | Tracks Givebutter's transactions export column labels and Status Friendly vocabulary; the status allowlist and the email fallback for donor identity may change as real exports arrive. |
| `virtuous_gifts_to_features`, `read_virtuous_gifts`, `DEFAULT_EXCLUDED_VIRTUOUS_GIFT_TYPES` | `ingest` | Tracks the Virtuous CRM+ API Gift field names and gift-type vocabulary; Virtuous publishes no in-app export column list, so the accepted aliases and the excluded-type default may grow as real exports arrive. |
| `beacon_payments_to_features`, `read_beacon_payments`, `DEFAULT_EXCLUDED_BEACON_PAYMENT_TYPES` | `ingest` | Tracks Beacon CRM payment export labels and payment-type vocabulary; the excluded-type default may grow as real exports arrive. |
| `rule_scores` | `model_selection` | New in 0.10.0; its rule sets are `compare_to_rule`'s and change when those do. |
| `map_columns` | `ingest` | The one-error-per-missing-column message shape may still change. |
| `activities_to_features` | `ingest` | The activity-type feature set (`_count_12m`, `_distinct`, ...) may grow as more source types are onboarded. |
| `engagement_mode_features` | `ingest` | The four mode columns follow CASE's mode names; the counting rules may change if CASE revises its definitions. |
| `read_gifts`, `read_gift_rows`, `GIFT_SOURCES` | `ingest` | A thin preset registry over the CRM bridges above; it inherits their tier and grows a new preset name as they do. `read_gift_rows` returns the gift rows `read_gifts` counts, before the per-donor roll-up. |
| `build_leadership_snapshots` | `ingest` | The gift-derived feature set (trend, consecutive years given, ...) is a minimal starting recipe and is likely to be refined. |
| `build_snapshots` | `ingest` | The kinds (`upgrade`, `lapse`, `response_next_year`, `next_amount`), their populations and the shared column set are new and may grow; the scale-free block stays opt-in until a validation fold adopts it. |
| `score_leadership_prospects` | `models` | The top-reasons heuristic (z-score within the scored population weighted by global permutation importance) and the top-N/lift report shape are a starting recipe over `build_leadership_snapshots`, likely to be refined; `suggested_ask` is left `NaN` pending a real ask-amount training signal. |
| `plot_affinity_distribution`, `plot_retention_waterfall`, `plot_score_explanation` | `visualisation` | Chart composition is presentation, not contract. |
| `fetch_kdd98_donors`, `fetch_kdd98_val_donors` | `datasets` | Return the raw upstream columns untyped; may gain as-of date parsing as the real-data leakage replication in #124 lands. The validation fetcher shares the learning fetcher's tier and will follow any change to it. |
| `make_donor_panel` | `datasets` | The returned dict may gain keys (pledges, appeals, soft credits) as more of the library needs panel-shaped fixtures; existing keys and their columns will not change silently. |
| `load_donorschoose` | `datasets` | Reads the ICPSR 37898 DS0001 variable names (`DONOR_ID`, `AMOUNT`, `CREATED_MONTH`, ...); may grow a configurable column mapping if a later ICPSR version renames them. |
| `load_karlan_list` | `datasets` | Reads the published `AERtables1-5.dta` variable names (`gave`, `HPA`, `MRM2`, ...); the returned column names may still be adjusted while the Results rows built on them settle. |
| `load_psid_philanthropy` | `datasets` | Reads a fixed list of PSID ER/S variables for 2001-2023; an extract that omits some of them skips those waves (or raises KeyError for a partially selected wave). |
| `explain_donor_scores` | `inspection` | New; the one-feature-at-a-time median substitution may gain an interaction-aware option, and the output columns may grow. |
| `GiftIntervalCalibrator`, `GiftInterval` | `models` | The conformity-score menu is expected to grow (conformalised quantile regression is not shipped), which adds `score` values rather than changing existing ones. |
| `BetaGeoModel`, `GammaGammaModel`, `repeat_giving_summary` | `models` | New. The BG/NBD and gamma-gamma likelihoods are the published ones and reproduce the CDNOW parameters, but neither has been checked against a real gift file's holdout year yet, and the summary's same-day merge and default time unit (years) may change. |
| `trailing_slope_features` | `utils` | New, off-by-default helper; the bin width, window set and NaN threshold are a starting recipe and may be refined. |
| `check_label_floor`, `LABEL_FLOORS` | `utils` | The floor values come from validation-fold learning curves (lapse: PSID and DonorsChoose; major gift: KDD Cup 1998 and PSID, on ROC-AUC and the top-10% hit rate) and will move as more real files are measured; the `"run"` / `"not enough labels"` return values will not. |

### Tier 3: Experimental

| Symbol | Module | Why |
|---|---|---|
| `FinancialForecastModel` | `models` | The hybrid LSTM-ARIMA surrogate is an approximation of a method the dependency policy rules out; its accuracy characteristics are not established. |
| `UpliftTLearner` | `experimental` | `fit(X, y, treatment)` breaks the sklearn signature and the estimator is not `check_estimator` compliant. |
| `compare_to_training` | `inspection` | New; the report columns may still change after review, and a `shifted` flag with a threshold may be added. |

## Score scales

Every domain method returns a number on its own scale. None of them are calibrated probabilities.

| Method | Returns | Scale |
|---|---|---|
| `DonorPropensityModel.predict_affinity_score` | `(n,)` float | 0–100, monotone in `predict_proba` |
| `MajorGiftClassifier.predict_affinity_score` | `(n,)` float | 0–100, from calibrated probabilities |
| `LapsePredictor.predict_lapse_score` | `(n,)` float | 0–100, higher = more likely to lapse |
| `PlannedGivingIntentScorer.predict_intent_score` | `(n,)` float | 0–100 |
| `UpliftTLearner.predict_uplift_score` | `(n,)` float | **−1 to 1**, negative means the appeal suppresses giving |
| `ShareOfWalletScorer.transform` | `(n, 2)` float | `capacity_utilisation_ratio` 0–1; `capacity_tier` in {0, 1, 2} |
| `ShareOfWalletRegressor.capacity_ratio` | `(n,)` float | Unbounded ratio ≥ 0 (capacity ÷ historical giving) |
| `DischargeToSolicitationWindowTransformer.transform` | `(n, 2)` float | `in_solicitation_window` in {0, 1}; `window_position_score` 0–1 |
| `GratefulPatientFeaturizer.transform` | `(n, 4)` float | Unbounded counts and weighted sums, all ≥ 0 |
| `AskAmountRecommender.ask_ladder` | `(n, 3)` float | **Dollars**, not a score: conservative / target / stretch |
| `suggest_ask` | `(n,)` float | **Dollars**: max(last gift, average gift), stretched and rounded up; no model |
| `MovesManagementClassifier.action_priority` | `dict` | Not an array: `stage`, `confidence` (0–1), `portfolio_summary` |
| `score_leadership_prospects` | `DataFrame` | `affinity_score` 0–100 (from `MajorGiftClassifier`), plus `rank`, `decile`; `suggested_ask` is `NaN` (see the stability-tier note) |
| `FinancialForecastModel.predict_revenue_forecast` | `(horizon,)` float | **Dollars per future period**, length is `horizon`, not `len(X)` |
| `GiftIntervalCalibrator.predict_gift_interval` | `GiftInterval` | Not a score: two `(n,)` dollar bounds, plus the `attained_level` they certify, which is `r / (n + 1)` and not the requested `1 - alpha` |

## Deprecations

!!! info "This page is built from `main`, which is ahead of the release"
    `pip install philanthropy` currently gives you **0.11.0**. The tier tables
    above describe the API as it stands on `main`; the deprecations below are
    live in the version you actually have installed.

### Removed in 0.7.0

If you are upgrading from 0.6.0, these are gone, each after one full published
minor of `DeprecationWarning`:

| Removed | Use instead |
|---|---|
| `AskAmountRecommender.predict_ask_array` | `ask_ladder` |
| `ShareOfWalletRegressor.predict_capacity_ratio` | `capacity_ratio` |
| `MovesManagementClassifier.predict_action_priority` | `action_priority` |
| `PlannedGivingIntentScorer.predict_bequest_intent_score` | `predict_intent_score` |

The `predict_` prefix is reserved for methods that take `X` alone and return one
value per row. The first three returned a `(n, 3)` dollar matrix, required a
second argument, and returned a dict respectively.

Three constructor parameters that had no effect are gone too; passing any of
them is now a `TypeError`: `LapsePredictor(lapse_window_years=...)`,
`PropensityScorer(estimator=...)`, `FiscalYearGroupedSplitter(fiscal_year_start=...)`.

`donor_acquisition_cost`, `cost_per_dollar_raised` and `fundraising_roi` are now
**keyword-only**: they do not share an argument order, so a positional call was
silently accepted and returned a plausible wrong number. Write them with
keywords and the upgrade is a no-op.

Four accidental second import paths moved behind underscores, so 1.0 does not
freeze them: `metrics.scoring` → `metrics._scoring`,
`preprocessing.transformers` → `preprocessing._transformers`,
`models.propensity` → `models._propensity_baseline`, `utils.testing` →
`utils._testing`. Every public symbol they export is unchanged; import from the
subpackage (`from philanthropy.metrics import ...`), as the documented examples
always have, and nothing breaks.

### Removed or changed in 0.8.0

If you are upgrading from 0.7.x, these went after two published releases of
`DeprecationWarning`:

| Removed or changed | Use instead |
|---|---|
| `philanthropy.utils.make_donor_dataset` | `philanthropy.datasets.make_donor_dataset` |
| `WealthScreeningImputerKNN(group_col_idx=...)` | nothing; see below |
| `FiscalYearGroupedSplitter(drop_repeat_donors=...)` default is now `True` | pass donor ids, or `drop_repeat_donors=False` for a time-varying target |

`group_col_idx` has no replacement because there is nothing to replace. It was
documented for a long time as stratifying KNN imputation per group "improving
local accuracy" while being stored and never read, then implemented, and the
implementation is what retired it: measured across several synthetic two-group
pools and on five Python versions in CI, per-group and global KNN imputation
produce **bit-identical** output (`50263.48615163204` both ways). A donor's
nearest neighbours by feature distance almost always share their group already,
and `KNNImputer` weights distance by column magnitude, so a 0/1 group flag
barely registers. Passing it is now a `TypeError`.

If you need per-group behaviour, split the frame by group and fit one imputer per
part. That is explicit, and it costs nothing that the parameter was buying.

`FiscalYearGroupedSplitter` now drops, from each test fold, donors already seen
in that fold's training rows. That is the safe choice for a static per-donor
label such as `is_major_donor`, which a model can otherwise memorise from the
donor's earlier years. It needs `groups` as `(n_samples, 2)`: fiscal year, then
donor id. Code that passes fiscal years alone now raises a `ValueError` naming
both fixes. For a time-varying target such as "gave next year", where the same
donor correctly appears in both folds, pass `drop_repeat_donors=False`, which
gives exactly the 0.7.x behaviour.

### 0.10.0

Nothing is removed or newly deprecated. One default changed:
`LapsePredictor` now uses `backend="hist_gradient_boosting"`, which ranked
likely lapsers better on every held-out DonorsChoose and PSID test year. Pass
`backend="random_forest"` to keep the 0.9.x model; setting `n_estimators`
without it now warns, because the boosting backend ignores it.

### Removed in 0.9.0

If you are upgrading from 0.8.x, this went after two published releases of
`DeprecationWarning`:

| Removed | Use instead |
|---|---|
| `ShareOfWalletScorer.get_legacy_feature_names_out()` (the `sow_score` name) | `get_feature_names_out()`, which names column 0 `capacity_utilisation_ratio` |

`ShareOfWalletScorer.transform` column 0 has been named
`capacity_utilisation_ratio` since 0.7.1: the formula is capacity ÷ clipped
modelled wealth, which is capacity utilisation, not share of wallet. The
values, the column order, and the `capacity_tier` encoding are unchanged, so
code that reads the column positionally needs nothing. Only code that spelled
the old `sow_score` name has to change.
