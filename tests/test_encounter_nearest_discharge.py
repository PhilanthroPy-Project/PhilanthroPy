"""EncounterTransformer keys each gift to its nearest prior discharge (#384)."""
import pickle

import numpy as np
import pandas as pd

from philanthropy.preprocessing import EncounterTransformer


def _days(enc, gifts, **kw):
    t = EncounterTransformer(encounter_df=enc, **kw)
    t.fit(gifts)
    return t, t.transform(gifts)[:, 0]


ENC = pd.DataFrame(
    {"donor_id": [1, 1], "discharge_date": ["2022-01-01", "2023-01-01"]}
)


def test_each_gift_uses_nearest_prior_discharge():
    gifts = pd.DataFrame(
        {"donor_id": [1, 1], "gift_date": ["2022-06-01", "2023-03-01"]}
    )
    _, days = _days(ENC, gifts)
    assert days.tolist() == [151.0, 59.0]


def test_gift_before_any_discharge_is_nan_not_negative():
    gifts = pd.DataFrame({"donor_id": [1], "gift_date": ["2021-06-01"]})
    _, days = _days(ENC, gifts)
    assert np.isnan(days).all()


def test_single_encounter_matches_latest_discharge():
    enc = pd.DataFrame({"donor_id": [1], "discharge_date": ["2022-01-01"]})
    gifts = pd.DataFrame(
        {"donor_id": [1, 1, 1], "gift_date": ["2021-12-01", "2022-01-01", "2023-01-01"]}
    )
    _, days = _days(enc, gifts)
    assert np.isnan(days[0]) and days[1] == 0.0 and days[2] == 365.0
    _, neg = _days(enc, gifts, allow_negative_days=True)
    assert neg.tolist() == [-31.0, 0.0, 365.0]


def test_pickle_roundtrip_has_no_encounter_rows():
    gifts = pd.DataFrame(
        {"donor_id": [1, 1], "gift_date": ["2022-06-01", "2023-03-01"]}
    )
    t, days = _days(ENC, gifts)
    t2 = pickle.loads(pickle.dumps(t))
    assert t2.encounter_df is None
    assert not any(isinstance(v, pd.DataFrame) for v in t2.__dict__.values()
                   if v is not t2.encounter_summary_)
    assert (t2.transform(gifts)[:, 0] == days).all()


def test_discharges_after_as_of_never_enter_frozen_arrays():
    t = EncounterTransformer(encounter_df=ENC, as_of="2022-12-31")
    t.fit(pd.DataFrame({"donor_id": [1], "gift_date": ["2022-06-01"]}))
    assert t.discharge_dates_[1].astype("datetime64[D]").astype(str).tolist() == ["2022-01-01"]
