---
title: 'PhilanthroPy: A scikit-learn-native toolkit for leakage-safe donor analytics in nonprofit and academic medical center fundraising'
tags:
  - Python
  - scikit-learn
  - philanthropy
  - nonprofit
  - fundraising
  - predictive analytics
  - healthcare
authors:
  - name: Shivam Ashokbhai Lalakiya
    orcid: "0009-0000-5110-6540"
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 19 December 2026
bibliography: paper.bib
---

# Summary

PhilanthroPy is a scikit-learn-native Python library for predictive fundraising
analytics at nonprofits and academic medical center (AMC) foundations. It covers
the workflow used by advancement and development offices: CRM cleaning,
wealth-screening imputation, RFM summarisation, donor-propensity and major-gift
scoring, lapse prediction, planned-giving intent, share-of-wallet estimation,
and revenue forecasting, exposed as `fit`/`transform`/`predict` estimators that
compose inside `sklearn.pipeline.Pipeline`. The one documented exception is
`RFMTransformer`, which aggregates gift rows to one row per donor and is
therefore a pre-pipeline step rather than a pipeline member.

Conformance is enforced as a mechanism, not asserted. A
`parametrize_with_checks` battery runs `sklearn.utils.estimator_checks` over 20
configured estimator instances, 1017 checks passing on scikit-learn 1.8.0. Four
classes cannot be built bare or are row-reducing
(`RFMTransformer`, `MatchingGiftFeaturizer`, `EncounterTransformer`,
`GratefulPatientFeaturizer`); each has hand-written equivalent coverage and a
written reason, and a test fails the build if any public estimator
appears in neither the battery nor that exemption registry. `UpliftTLearner`
(`philanthropy.experimental`) is outside the contract entirely, since its
`fit(X, y, treatment)` signature is not `fit(X, y)`.

A second, AMC-specific surface (`EncounterTransformer`,
`GratefulPatientFeaturizer`, `DischargeToSolicitationWindowTransformer`)
featurizes clinical-encounter data for grateful-patient programs, where
PHI-adjacent inputs raise the compliance bar.

# Statement of need

Advancement teams at nonprofits, universities, and AMC foundations routinely
build donor-scoring models, but their tooling sits at two extremes: proprietary
scoring add-ons sold alongside CRM platforms, which are not inspectable,
extensible, or portable; and ad hoc scripts written independently at each
institution, which are rarely tested for the temporal-leakage failure mode
endemic to donor data [@kaufman2012leakage; @kapoor2023leakage].

A `Pipeline` already prevents fitting a transformer on test rows, and
PhilanthroPy claims no credit for that. The part
nothing in the ecosystem solves is auxiliary-table timing. Clinical encounters,
event attendance, and wealth appends do not arrive as rows of `X`; they arrive
as a separate table passed to a transformer's constructor. Those rows are
never part of any train/test split, so `Pipeline`, `cross_val_score`, and
`GroupKFold` have no jurisdiction over them. Aggregating such a table
without a cutoff scores a 2020 gift against a 2024 discharge, and the resulting
backtest is optimistic in a way no splitter can detect.

On a seeded synthetic donor-year panel of 3000 donors over six panel years,
five seeds, that distinction dominates every other design choice measured
(`scripts/leakage_experiment.py`). Building features over the whole export
rather than as of each decision point inflates walk-forward cross-validated
ROC-AUC from 0.625 to 0.750, an inflation of **+0.126 AUC**. Choosing a random
`StratifiedKFold` over a walk-forward split, the mistake the folklore warns
about, costs an order of magnitude less: both understate a genuinely held-out
final year, by 0.030 and 0.014 respectively. PhilanthroPy's response is an
`as_of` parameter on the transformers that consume auxiliary tables, which
drops rows observed after a stated cutoff before any aggregation runs.

The same two experiments were then replicated on a real donor file,
KDD Cup 1998 [@kddcup1998], 95,412 donors reshaped into a 22-period
mail/response panel (`scripts/real_data_leakage_experiment.py`). The effect
is not smaller on real data; it is larger. Whole-history feature construction
inflates walk-forward ROC-AUC by **+0.376 AUC** (0.482 to 0.858), roughly three
times the synthetic figure, because a donor's lifetime total is a stickier,
more identity-revealing signal in real heavy-tailed giving data than in the
synthetic generator. Splitter choice also matters more than the synthetic run
suggested: a random `StratifiedKFold` overstates a genuinely held-out final
period by +0.107 AUC, an order of magnitude larger than the synthetic 0.014-
0.030. The script's own docstring predicted both numbers would be *smaller*
than the synthetic figures; that prediction was wrong, and the disagreement is
reported rather than revised.

The model-benchmark figures elsewhere in the documentation remain synthetic.
The one other real dataset shipped, `load_ciob_fundraising`, is an institutional
affiliation registry with no donor rows, gift amounts, or labels, and no
estimator is fitted on it.

# State of the field

Most pieces of PhilanthroPy have an incumbent; the contribution is the
domain-specific assembly.
`feature-engine` [@featureengine] and scikit-lego provide general
imputation-with-indicator and grouped temporal splitters; `mlxtend`
[@mlxtend] and `sktime` [@sktime] both ship expanding-window grouped
splitters that generalise `FiscalYearGroupedSplitter`; `pymc-marketing`
[@pymcmarketing], successor to `lifetimes`, provides RFM summarisation and a
leakage-aware RFM train/test split built on the Fader-Hardie buy-till-you-die
tradition [@faderhardielee2005]; MAPIE [@mapie] and `crepes` [@crepes]
implement conformal prediction far beyond the single split-conformal p-value
exposed here; and `scikit-uplift` covers two-model uplift estimation.
PhilanthroPy's wealth imputers reduce to `SimpleImputer` or `KNNImputer` with a
missing indicator at their defaults, and its model classes are pipeline-safe,
domain-named adapters over scikit-learn ensembles rather than new estimators.

What has no open-source equivalent, to the author's knowledge, is the AMC
surface: encounter aggregation with an as-of cutoff on a constructor-passed
table, discharge-to-solicitation window encoding, service-line intensity, and a
compliance posture written against the HIPAA fundraising carve-out at 45 CFR
164.514(f) rather than against de-identification. Grateful-patient programs are
an established and ethically scrutinised practice [@collins2018grateful]
serviced almost entirely by proprietary vendor scores. That gap, plus the sector's canonical steps under one tested and citable API,
is the case for the package.

# Software design

The library is ten subpackages under one namespace, with public classes in
private modules re-exported through each subpackage's `__all__`. Three design
constraints shape everything else.

**Freeze at fit.** Every fitted statistic, imputation fill values and wealth
percentile lookups among them, is computed from training data inside `fit` and
frozen before `transform` or `predict` runs, so `transform` is idempotent and a
transformer cannot silently refit on the batch it is scoring. The rejected
alternative was a transformer that re-aggregates its encounter table on every
`transform` call, which would expose future discharge dates from held-out rows;
`tests/test_leakage.py` exists to catch that vector. It is a statement about fitted state, not a
guarantee about feature timing: bounding features to the decision point
additionally requires setting `as_of` on the transformers that take auxiliary
tables, and choosing donor-level rather than row-level holdout when the label is
static per donor.

**scikit-learn, pandas, numpy, and joblib only**, with matplotlib and seaborn
as an optional plotting extra. TensorFlow, Keras,
statsmodels, and torch are excluded by policy, so a true LSTM-ARIMA forecaster
was rejected rather than imported. The cost is stated rather than hidden:
`FinancialForecastModel` is a linear trend plus an `MLPRegressor` residual
correction, a decomposition in the spirit of hybrid linear-plus-nonlinear
forecasting [@zhang2003hybrid], not an LSTM-ARIMA model, and it sits in the
experimental stability tier because its accuracy is unestablished.

**Gates in CI, not conventions in prose.** Every pull request runs flake8,
mypy, the docstring examples, and the test suite against a 92% coverage floor
declared once in `pyproject.toml`, plus a separate 93% floor over the risk-tier
subtree defined once in the `Makefile` (preprocessing, models, ingest, the CLI,
and model persistence; `philanthropy.metrics` is outside that tier). The
conformance registry described in the Summary is enforced the same way, and its
exemption lists are frozen in a test, so adding an exemption needs a reviewed
diff instead of a silent edit. Coverage is traced on one CI leg instead of all
six, because tracing roughly doubled run time on older Pythons.

`philanthropy.metrics` also exposes `conformal_pvalue`, the non-smoothed
split-conformal p-value against a held-out calibration set, in the
`(1 + |{i : s_i >= s}|) / (n + 1)` form of eq. (3) of @bates2023outliers, whose
`+1` terms retain the test point [@vovk2005conformal]. Under exchangeability of
calibration and test scores the statistic is super-uniform, so thresholding
it at `alpha` bounds the expected selection rate at `alpha` in finite samples.
Reading that bound as a false-positive rate additionally requires a
calibration set of only nulls, the construction in @bates2023outliers, which is
documented as the user's responsibility.

# Research impact statement

PhilanthroPy has one documented third-party deployment. The public Giving
History Analysis tool of the aysra fundraising platform states that it is
built on PhilanthroPy and labels the donor lists it produces with the release
that made them (0.10.0) [@aysragivinghistory]. This is one production user, not
an independent evaluation. The leakage result has reached practitioners
through an article in *Apra Connections*, the publication of the
prospect-development professional association, which describes the check for
practitioners and links the preprint from its author note [@apraconnections2026]. That article is the author's own writing, as is a
related one on the aysra site [@aysraarticle], so both count as dissemination,
not as evidence. Beyond that use, what exists is the software, a
reproducible leakage experiment reported above and replicated on real donor
data (KDD Cup 1998 [@kddcup1998]), with its script output and environment archived
separately on Zenodo with its own DOI [@kddcup1998replicationzenodo], a
preprint reporting both experiments together, archived on Zenodo with its own
DOI [@leakagepreprint2026], a benchmark page that states its own synthetic-data
limitations and the Bayes-optimal ceiling of its generator, an archived release
on Zenodo, and fifty-six merged pull requests from twenty contributors
external to the project.
The author's prior conference paper on predictive donor analytics
[@lalakiya2025] is related work by the same author on
different data, not an independent evaluation of this software.

The intended audience is advancement-analytics practitioners and consultants
who rebuild these steps per engagement, and researchers of philanthropic giving who need an auditable, citable alternative
to vendor scores whose construction cannot be inspected. The library is built
on the standard scientific Python stack [@scikit-learn; @numpy; @pandas].

# AI usage disclosure

The design of this package is the author's, and the AI-assisted work was bounded
by constraints the author set in advance. The freeze-at-fit contract, the
dependency rule, the estimator conventions, the stability tiers, and the
compliance posture all predate any generated code, and generated code that
violated them was rejected rather than merged. The author made every core design
decision, and reviewed, edited, and validated all AI-assisted output, including
every claim and citation in this paper.

Within those constraints, generative AI assistance (Anthropic Claude
models used through Claude Code in an agentic workflow, among them Claude
Opus 5, Sonnet 5, Fable 5.1, Sonnet 5.5 and Opus 5.5)
was used during development across implementation, tests, documentation, and the
drafting of this paper. No numeric split between authored and AI-assisted output
is offered, because the author has not measured one and declines to estimate it;
the review gate is stated instead. Nothing lands without the full gate green:
flake8, mypy, the docstring examples, the test suite against the coverage floors
above, an OS and Python-version matrix, a dependency-floor install, a
packaging-metadata check, and the conformance battery.

# Acknowledgements

I thank the PhilanthroPy contributors credited in `CONTRIBUTORS.md`. This work
received no specific grant funding, and the author declares no competing
interests. The aysra platform runs PhilanthroPy in its Giving History Analysis
tool free of charge and hosts one of the author's articles; the author has no
financial relationship with aysra and was not paid for either.

# References
