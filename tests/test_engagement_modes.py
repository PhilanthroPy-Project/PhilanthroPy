"""Tests for philanthropy.ingest.engagement_mode_features."""

import pytest

from philanthropy.ingest import engagement_mode_features

MAP = {"gift": "philanthropic", "shift": "volunteer", "rsvp": "experiential", "email": "communication"}


def _row(cid, date, typ):
    return {"contact_id": cid, "activity_date": date, "activity_type": typ}


def test_rows_after_as_of_are_dropped():
    out = engagement_mode_features(
        [_row("1", "2024-06-01", "gift"), _row("1", "2025-02-01", "gift")],
        as_of="2024-12-31", mode_map=MAP,
    )
    assert out.loc["1", "philanthropic_count"] == 1


def test_unmapped_type_raises_and_lists_types():
    with pytest.raises(ValueError, match="mystery"):
        engagement_mode_features(
            [_row("1", "2024-06-01", "gift"), _row("1", "2024-06-01", "Mystery")],
            as_of="2024-12-31", mode_map=MAP,
        )


def test_unmapped_ignore_drops_rows():
    out = engagement_mode_features(
        [_row("1", "2024-06-01", "gift"), _row("2", "2024-06-01", "mystery")],
        as_of="2024-12-31", mode_map=MAP, unmapped="ignore",
    )
    assert out.loc["1", "philanthropic_count"] == 1
    assert out.loc["2", "n_modes_engaged"] == 0 and not out.loc["2", "engaged"]


def test_n_modes_engaged_counts_distinct_modes():
    rows = [_row("1", "2024-06-01", "gift"), _row("1", "2024-07-01", "gift"),
            _row("1", "2024-08-01", "rsvp")]
    out = engagement_mode_features(rows, as_of="2024-12-31", mode_map=MAP)
    assert out.loc["1", "philanthropic_count"] == 2
    assert out.loc["1", "n_modes_engaged"] == 2
    assert bool(out.loc["1", "engaged"])


def test_window_years_excludes_older_rows():
    rows = [_row("1", "2024-06-01", "gift"), _row("1", "2023-06-01", "shift"),
            _row("1", "2023-12-31", "rsvp"), _row("1", "2024-01-01", "email")]
    one = engagement_mode_features(rows, as_of="2024-12-31", mode_map=MAP)
    two = engagement_mode_features(rows, as_of="2024-12-31", mode_map=MAP, window_years=2)
    assert one.loc["1", "n_modes_engaged"] == 2  # exactly 1 year back is outside
    assert two.loc["1", "n_modes_engaged"] == 4


def test_donors_without_activity_get_zero_rows():
    out = engagement_mode_features(
        [_row("1", "2024-06-01", "gift")], as_of="2024-12-31", mode_map=MAP,
        donors=["1", "2", "3"],
    )
    assert list(out.index) == ["1", "2", "3"]
    assert out.loc["3"].drop("engaged").sum() == 0 and not out.loc["3", "engaged"]


def test_bad_mode_name_raises():
    with pytest.raises(ValueError, match="mode_map values"):
        engagement_mode_features([_row("1", "2024-06-01", "gift")], as_of="2024-12-31",
                                 mode_map={"gift": "giving"})
