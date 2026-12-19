# Build alumni engagement features

University advancement offices report alumni engagement, not only giving. CASE's Alumni Engagement Metrics sort engagement into four modes: philanthropic, volunteer, experiential and communication. `engagement_mode_features` maps the activity types in your log onto those modes and counts them per donor, as of a cutoff date.

## Example

```python
import pandas as pd
from philanthropy.ingest import engagement_mode_features

log = pd.DataFrame({
    "contact_id": ["a", "a", "a", "b", "b", "c"],
    "activity_date": ["2024-03-01", "2024-05-10", "2024-11-02",
                      "2024-04-20", "2023-01-15", "2025-02-01"],
    "activity_type": ["gift", "event_rsvp", "email_click",
                      "volunteer_shift", "gift", "gift"],
})

mode_map = {
    "gift": "philanthropic",
    "volunteer_shift": "volunteer",
    "event_rsvp": "experiential",
    "email_click": "communication",
}

out = engagement_mode_features(
    log, as_of="2024-12-31", mode_map=mode_map, donors=["a", "b", "c", "d"],
)
print(out)
```

Donor `a` is engaged in three modes. Donor `b`'s 2023 gift falls outside the one-year window. Donor `c`'s only row is after `as_of`, so it is dropped, and `d` never appears in the log, so both get a row of zeros.

## The mode map

`mode_map` is required and has no default, because every school names its activity types differently. An activity type that is not in the map raises an error listing the unmapped types. Pass `unmapped="ignore"` to drop those rows instead. Types are matched ignoring case and surrounding spaces.

## Window and leakage

Rows dated after `as_of` are dropped, and only rows within the last `window_years` (default 1, matching CASE's most recently completed fiscal year) are counted. A row exactly `window_years` before `as_of` is outside the window.

## What this is not

CASE defines each mode narrowly (for example, volunteer means "formally defined and rewarding volunteer roles", not any sign-up) and publishes inclusion and exclusion lists. This function counts rows of the activity types you map. Its output is not CASE's official reported metric unless your mapping follows CASE's definitions exactly. It also counts activity rows, where CASE counts each person once per mode.

Definitions are in CASE's [Alumni Engagement survey guidance document](https://www.case.org/system/files/media/inline/CASE_Insights_on_Alumni_Engagement_Guidance_Document_2026_.pdf).
