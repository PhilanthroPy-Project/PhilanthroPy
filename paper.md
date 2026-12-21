---
title: 'PhilanthroPy: A scikit-learn-native toolkit for leakage-safe research on donor behaviour from administrative giving records'
tags:
  - Python
  - scikit-learn
  - philanthropy
  - nonprofit
  - fundraising
  - data leakage
  - health services research
authors:
  - name: Shivam Ashokbhai Lalakiya
    orcid: "0009-0000-5110-6540"
    affiliation: 1
affiliations:
  - name: Independent Researcher, United States
    index: 1
date: 19 December 2026
bibliography: paper.bib
---

# Summary

Charities, universities, and hospitals hold administrative records of who gave,
when, and how much. PhilanthroPy is a Python library for research on what such
records can predict about donor behaviour (who gives again, who stops, who
makes a much larger gift) and on how much of a model's reported accuracy comes
from information that did not exist when the prediction would have been made.

It provides readers for four publicly available datasets, transformers that build
donor features as of a stated date, a walk-forward splitter, predictive models,
and evaluation metrics. Its estimators follow the scikit-learn interface
[@scikit-learn], so researchers can swap in their own models and features. A
dedicated set of transformers handles hospital-encounter data for the study of
grateful-patient fundraising at academic medical centers (AMCs).

# Statement of need

Donor prediction is studied in philanthropic and nonprofit studies, in
field-experimental economics [@karlanlist2007], and in applied machine learning,
where the KDD Cup 1998 competition was built on a donor file [@kddcup1998]. Grateful-patient
fundraising, in which hospitals solicit former patients, is an established and
ethically scrutinised practice [@collins2018grateful]. In practice donor scores
come largely from proprietary products that researchers cannot inspect, or from
one-off scripts rarely tested for temporal leakage, a documented cause
of irreproducible results across sciences [@kaufman2012leakage; @kapoor2023leakage].

PhilanthroPy is for researchers in those fields asking questions such as:

- Which signals predict lapse or a first major gift, and do they beat a simple
  rule such as ranking by past giving?
- Do hospital-encounter features still relate to later giving once they are
  limited to what was known at the decision date?
- How much of a published or vendor-reported accuracy is a timing artifact?

These questions share one hazard. Gifts, encounters, and event attendance
arrive as separate dated tables that are aggregated into donor features. A
scikit-learn `Pipeline` prevents fitting on test rows, but it does not see the
dates inside an auxiliary table, so an aggregate can include events after the
decision date and no choice of splitter will reveal it. PhilanthroPy makes
that cutoff an explicit `as_of` parameter, which turns feature timing into
something a study can state, vary, and report. Advancement
analysts, who face the same questions, are a secondary audience.

# State of the field

General tools cover many of the parts. Featuretools [@featuretools] applies
cutoff times when aggregating related tables. `feature-engine` [@featureengine]
provides imputation; `mlxtend` [@mlxtend] and `sktime` [@sktime] ship
expanding-window splitters more general than `FiscalYearGroupedSplitter`;
`pymc-marketing` [@pymcmarketing] provides recency-frequency-monetary (RFM)
summaries and buy-till-you-die models [@faderhardielee2005]; MAPIE [@mapie] and
`crepes` [@crepes] go much further in conformal prediction. Earlier open-source
fundraising analytics exists mainly as R scripts and utilities.

PhilanthroPy does not replace these. Its models are domain-named adapters over
scikit-learn ensembles, not new algorithms. It was built separately because
the missing part is domain knowledge that a general library has no reason to
carry: which gift-record types count as gifts, fiscal-year windows, the
discharge-to-solicitation window, service-line intensity, a compliance posture
written against the HIPAA fundraising provision (45 CFR 164.514(f)), and
readers that turn the field's public datasets into comparable donor panels. To
the author's knowledge no other open-source package offers the
grateful-patient features.

# Software design

**Freeze at fit.** Every fitted statistic, such as an imputation fill value or
a wealth percentile, is computed from training data in `fit` and frozen before
`transform` or `predict`. The rejected alternative re-aggregated the
encounter table on every `transform` call, which would have exposed future
discharge dates from held-out rows; `tests/test_leakage.py` guards against it.

**Timing is explicit, not inferred.** Freezing says nothing about when a feature
was knowable. That depends on the study design, so the transformers that
aggregate dated tables take `as_of` from the user rather than guessing it.
The cost is that a user can omit it. When labels are static per donor,
the user must also hold out whole donors rather than rows.

**Conformance over convenience.** Estimators run under scikit-learn's own
`check_estimator` battery (1017 checks over 20 configured instances on
scikit-learn 1.8.0). Those that cannot, such as `RFMTransformer`, which turns
gift rows into donor rows and so runs before a pipeline, are listed in a registry with
a written reason, and a test fails if a public estimator is in neither place.
The one exception is the experimental `UpliftTLearner`, whose `fit` also needs a
treatment column.

**A small dependency set.** Only scikit-learn, pandas [@pandas], numpy [@numpy],
and joblib are required; heavier frameworks are excluded by policy. The
trade-off is that deep-learning models are out of reach: `FinancialForecastModel` approximates a hybrid
linear-plus-nonlinear forecaster [@zhang2003hybrid] and is marked experimental.

`conformal_pvalue` implements the split-conformal p-value of
@bates2023outliers [see also @vovk2005conformal] by counting ranks directly,
because converting a quantile to an index can select the wrong rank
[@lalakiya2026level].

# Research impact statement

**Research use.** The library was used for a study of temporal leakage in donor
models, reported in a preprint [@leakagepreprint2026]. The study
compares features built as of each decision date with the same features built
over the full history, on a synthetic panel and on 95,412 real donors from KDD
Cup 1998. Full-history features, which include the outcome period, raised
walk-forward ROC-AUC by 0.126 and 0.376 respectively; changing the
splitter mattered less on both panels. The script, output, and environment for the real-data
run are archived [@kddcup1998replicationzenodo], and the repository scripts
rebuild both panels, features, and splits with the library.

**Reusable benchmark.** The documentation compares the library's models with simple
rules on KDD Cup 1998, DonorsChoose [-@donorschoose], the PSID Philanthropy Panel
Study [@psid], and the Karlan and List field experiment, wherever a dataset
can answer the question. Results where the simple rule wins, as for
suggested gift amounts, are published with the rest, as are questions
no public dataset can test. The code is included, so other
researchers can add a model or dataset.

**External use and contribution.** The Giving History Analysis tool of the aysra
fundraising platform states that it is built on PhilanthroPy
[@aysragivinghistory]. The author described the leakage check for practitioners in
*Apra Connections* [@apraconnections2026]. Twenty external contributors have
had fifty-six pull requests merged. The author knows of no publication by an independent
research group that uses it yet. The author's earlier conference paper [@lalakiya2025]
used different data and did not evaluate it.

# AI usage disclosure

Generative AI (Anthropic Claude models used through Claude Code in an agentic
workflow, among them Claude Opus 5, Sonnet 5, Fable 5.1, Sonnet 5.5, Opus 5.5,
and Opus 5.6) was used for code generation, refactoring, tests, and
documentation, and for drafting and editing the text of this paper.

The author designed the package and set its constraints: the freeze-at-fit
contract, the dependency rule, the estimator conventions, the stability tiers,
and the compliance posture. AI-generated code that broke them was rejected. The
author reviewed and edited the AI-assisted output and checked every claim and
citation in this paper. Every change, authored or AI-assisted, must pass the same
continuous-integration gate: linting, type checks, documentation examples, the
test suite with a coverage floor, multiple operating systems and Python versions, and the conformance
battery.

# Acknowledgements

I thank the PhilanthroPy contributors credited in `CONTRIBUTORS.md`. This work
received no specific grant funding, and the author declares no competing
interests. The aysra platform runs PhilanthroPy in its Giving History Analysis
tool free of charge and hosts one of the author's articles [@aysraarticle]; the author has no
financial relationship with aysra and was not paid for either.

# References
