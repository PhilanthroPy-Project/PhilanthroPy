# Contributors

Everyone who has landed a change in PhilanthroPy, in order of first
contribution. Code, docs, tests, and review all count.

## Maintainer

- **Shivam Lalakiya** ([@shivamlalakiya](https://github.com/shivamlalakiya)):
  author and maintainer.

## Contributors

- **Leyn.cx** ([@laichouchi](https://github.com/laichouchi)): fixed Windows
  drive-letter paths being rejected as URI schemes (closes #217).

- **Chris Chen** ([@fuleinist](https://github.com/fuleinist)): replaced a
  tautological doctest in `FiscalYearGroupedSplitter` with one that can actually
  fail, and added the missing no-leakage test for the default `gap_years=0`
  ([#30](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/30)).
- [@BortnikMaxim](https://github.com/BortnikMaxim): documented the output-column
  contracts of the preprocessing transformers' `get_feature_names_out` methods.
- **Sebastian Legarraga** ([@slegarraga](https://github.com/slegarraga)): documented
  `fit`/`transform` on the preprocessing transformers and `fit`/`predict`/`predict_proba`
  on the model estimators, wrote the `make_donor_dataset` docstring, and covered two
  transform-time input guards that had no tests
  ([#40](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/40),
  [#42](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/42),
  [#43](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/43),
  [#44](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/44)).
- [@AsavariCharati](https://github.com/AsavariCharati): added test coverage for
  two untested guards in `constituent_events_to_features`: the all-unparseable-
  timestamps empty-frame path and the `distinct_source_systems` default when
  `sourceSystem` is absent.
- [@AsavariCharati](https://github.com/AsavariCharati): documented the Windows-specific
  gaps in the local test/CI gate (`make`/`sh` unavailable by default, and the
  pre-push hook not firing from plain PowerShell) in `CONTRIBUTING.md` and
  `docs/how-to/develop_and_test.md` (closes
  [#195](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/195)).
- [@shubhrai23](https://github.com/shubhrai23): added missing docstrings to
  `UpliftTLearner` and `cli.main`, `Raises` sections to five metrics functions,
  and fallback-path coverage for `predict_affinity_score`
  ([#64](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/64),
  [#65](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/65),
  [#66](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/66)).
- **Harikrishna KP** ([@Mr-Neutr0n](https://github.com/Mr-Neutr0n)): added a
  regression test pinning the `donor_id` error that `RFMTransformer.fit` raises
  for non-DataFrame input
  ([#139](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/139)).
- [@stoppo22](https://github.com/stoppo22): added DataFrame feature-name
  coverage for `MovesManagementClassifier.fit`
  ([#146](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/146)).
- [@Mohd-Hamza-Khan](https://github.com/Mohd-Hamza-Khan): added the missing
  single-class fallback coverage for
  `PlannedGivingIntentScorer.predict_intent_score`
  ([#149](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/149)).
- **Lars** ([@Larslllllll](https://github.com/Larslllllll)): added the missing
  unit-test coverage for `WealthPercentileTransformer`'s all-missing and
  partially-missing column branches in `WealthPercentileTransformer` (closes
  [#169](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/169)).
- [@HeaTTap](https://github.com/HeaTTap): independently identified and fixed the
  dead `hasattr(X, "columns")` branch in `WealthPercentileTransformer.fit`
  ([#175](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/175)), later
  subsumed by [#179](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/179),
  which carried the same fix (closes
  [#168](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/168)).
- [@be-student](https://github.com/be-student): made `EncounterTransformer`
  accept parsed gift dates and report invalid dates with a column-specific
  error (closes [#163](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/163)).
- [@be-student](https://github.com/be-student): made explicit wealth-column
  schema mismatches fail with actionable diagnostics and preserved automatic
  and partial-match behavior (closes
  [#156](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/156)).
- [@be-student](https://github.com/be-student): aligned the missing service-line
  fallback with its `general` category and added regression coverage for
  missing service-line and physician columns (closes
  [#151](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/151)).
- [@Utkarsh3725](https://github.com/Utkarsh3725): removed the unreachable
  timezone-localisation fallback in `EncounterRecencyTransformer`, preserving
  the useful invalid-timezone error, and added coverage for the optional
  `RFMTransformer(include_tenure=True)` output contract, then linked the
  temporal-leakage tutorial to the measured KDD Cup 1998 replication result,
  and added the Ellucian CRM Advance gift reader
  ([#241](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/241))
  and the Neon CRM donation reader
  ([#237](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/237))
  (closes
  [#201](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/201),
  [#150](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/150),
  [#205](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/205)).

- **Harsh Raj Singhania** ([@HarshRajSinghania](https://github.com/HarshRajSinghania)):
  added DataFrame and array-fit tests so `MovesManagementClassifier.feature_names_in_`
  is exercised rather than only assigned (closes
  [#200](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/200));
  added a test for `PropensityScorer.predict_proba` on single-class training
  data (closes #50).
- [@Dikshant2965](https://github.com/Dikshant2965): added regression coverage for
  `PlannedGivingSignalTransformer` when transforming a NumPy array after fitting
  on a DataFrame (closes #154).
- [@Kaap10](https://github.com/Kaap10): added test coverage in
  `tests/test_encounter_timezone.py` guarding that
  `EncounterRecencyTransformer` raises a `KeyError` naming the invalid timezone
  and does not emit the misleading "Already tz-aware" error (closes
  [#204](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/204)).
- **Vardhman Gupta** ([@Kaap10](https://github.com/Kaap10)): removed the dead
  `philanthropy/preprocessing/_solicitation_window.py` module, preserving the
  deprecated `SolicitationWindowTransformer` alias via the subpackage's PEP 562
  `__getattr__` (closes
  [#153](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/153)).

- **Olayimika** ([@jimoholayinka01](https://github.com/jimoholayinka01)): added
  docstrings to `RFMTransformer.fit` and `RFMTransformer.transform` in
  `philanthropy/preprocessing/_rfm.py` with detailed Parameters, Returns, and
  Raises (closes
  [#52](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/52)); added
  the Little Green Light gift ingest reader and registry preset, with tests and
  documentation (closes
  [#238](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/238)).
- [@vridhib](https://github.com/vridhib): added a Salesforce Nonprofit Cloud GiftTransaction ingest reader (closes [#234](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/234)), and added a Blackbaud CRM Revenue ingest reader (closes
  [#240](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/240))

- [@ShahadatTest](https://github.com/ShahadatTest): CLI gift-source registry support
  and regression tests for `features --source` (#338; AI-assisted).
- [@Sudhakar7J](https://github.com/Sudhakar7J): extended `philanthropy check` and `philanthropy train --task leadership` to every `read_gifts` source, reading each through the same row filter `features` uses (closes #341).
- [@manosfnt](https://github.com/manosfnt): added
  `philanthropy.inspection.compare_to_training`, a column-by-column drift
  report of new data against the training data
  ([#387](https://github.com/PhilanthroPy-Project/PhilanthroPy/pull/387)).

- [@XristosPapadopoulos](https://github.com/XristosPapadopoulos): added the
  Beacon CRM payment-export ingest preset (`beacon_payments_to_features`,
  `read_beacon_payments`, and `source="beacon"` in `read_gifts` /
  `read_gift_rows`).

## Getting listed

Add yourself here in the same pull request as your change: one line, your name
or handle and what you did. If you would rather not be listed, that is fine
too; say so in the PR and it stays out.

Not sure where to start? See
[CONTRIBUTING.md](CONTRIBUTING.md) and the
[good first issues](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
