---
description: "Use PhilanthroPy for research on donor behaviour: the questions it supports, the public datasets it reads, how to rerun the leakage study, and how to cite it."
---

# For researchers

PhilanthroPy is a toolkit for studying what giving records can and cannot
predict. This page is for people in philanthropic and nonprofit studies,
health services research, and applied machine learning. If you work in a
fundraising office, [Start here](start_here.md) is the better first page.

## Questions it supports

| Research question | What to use |
|---|---|
| How much of a model's accuracy comes from information recorded after the decision date? | `RFMTransformer(as_of=...)` or `EncounterTransformer(as_of=...)`, varied against `as_of=None`, with `FiscalYearGroupedSplitter` |
| Which signals predict lapse, repeat giving, or a first $1,000 gift, and do they beat a simple rule? | The models on the [Results](results/index.md) pages, or any scikit-learn estimator of your own |
| Do hospital-encounter features still relate to later giving under a strict cutoff? | `EncounterTransformer`, `GratefulPatientFeaturizer` and `DischargeToSolicitationWindowTransformer`, on your own approved data |

No public dataset contains linked encounter and giving records, so the last
question needs data from your own institution and its approvals. Read
[Compliance considerations](explanation/compliance_considerations.md) first.

## Datasets it reads

| Dataset | Function | Access |
|---|---|---|
| KDD Cup 1998 (95,412 donors to one charity) | `fetch_kdd98_donors` | Downloaded when you call it |
| DonorsChoose Open Data, ICPSR 37898 | `load_donorschoose` | You download it from ICPSR |
| PSID Philanthropy Panel Study | `load_psid_philanthropy` | You register and build an extract |
| Karlan and List matching-grant experiment, openICPSR 113224 | `load_karlan_list` | You download it from openICPSR |

[The datasets behind these pages](results/datasets.md) lists what each one can
and cannot test, and its terms. For method development without real data,
`make_donor_panel` generates a seeded multi-year gift log.

## Rerun the leakage study

The [preprint](https://doi.org/10.5281/zenodo.22665386) compares features built
as of each decision date with the same features built over the full history.

```bash
git clone https://github.com/PhilanthroPy-Project/PhilanthroPy.git
cd PhilanthroPy
pip install -e .
python scripts/leakage_experiment.py            # synthetic panel
python scripts/real_data_leakage_experiment.py  # KDD Cup 1998, downloads ~36 MB
```

| Walk-forward ROC-AUC | As of each date | Full history | Inflation |
|---|---:|---:|---:|
| Synthetic panel | 0.625 | 0.750 | +0.126 |
| KDD Cup 1998 | 0.482 | 0.858 | +0.376 |

The full-history features include the outcome period itself, which is how this
mistake happens in practice: aggregate the whole export once, then split.
[Real-data replication](explanation/real_data_replication.md) covers the method
and its limits.

## Vary the cutoff in your own study

```python
import pandas as pd
from philanthropy.datasets import make_donor_panel
from philanthropy.preprocessing import RFMTransformer

gifts = make_donor_panel(n_donors=500, random_state=0)["gifts"]

known_then = RFMTransformer(as_of="2021-06-30").fit_transform(gifts)
full_history = RFMTransformer().fit_transform(gifts)

print(known_then["monetary"].sum() < full_history["monetary"].sum())
```

## Cite it

Cite the software with [`CITATION.cff`](https://github.com/PhilanthroPy-Project/PhilanthroPy/blob/main/CITATION.cff)
(DOI [10.5281/zenodo.21751096](https://doi.org/10.5281/zenodo.21751096)) and the
leakage result with the [preprint](https://doi.org/10.5281/zenodo.22665386).
If you use it in a study, a note on
[#369](https://github.com/PhilanthroPy-Project/PhilanthroPy/issues/369) is
welcome.
