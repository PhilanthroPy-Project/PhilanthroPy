# Get your CRM export in

One call, `read_gifts(path_or_rows, source=...)`, turns a gift export from
any of the ten tabs below into the donor-level feature table every model
in this library expects. Pick your CRM's tab for the exact column mapping
and a runnable example; export steps vary by CRM configuration and version,
so treat them as a starting point, not exact click-by-click instructions.

=== "Raiser's Edge / RE NXT"

    Run a gift export or query (Raiser's Edge NXT: **Reports > Gift
    reports**, or **Query** for a custom pull) and include at minimum the
    constituent ID, gift date, gift amount, and gift type columns, saved as
    CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Constituent ID` (or `constit_id`, `donor_id`) | `contact_id` | required |
    | `Gift Date` (or `Pledged on` for a pledge row) | `receive_date` | required |
    | `Gift Amount` | `total_amount` | required |
    | `Gift Type` | excluded via `exclude_gift_types` | pledges are excluded by default so a promise isn't double-counted with its payments |

    ```python
    from philanthropy.ingest import read_gifts

    rows = [
        {"Constituent ID": "88", "Gift Date": "2025-01-10",
         "Gift Amount": "1200.00", "Gift Type": "Pledge"},
        {"Constituent ID": "88", "Gift Date": "2025-02-10",
         "Gift Amount": "100.00", "Gift Type": "Pay-Cash"},
    ]
    features = read_gifts(rows, source="raisers_edge")
    print(features.loc["88", "total_gift_amount"])  # 100.0: the pledge is excluded
    ```

    A real export is a CSV file with these same column headers; pass its
    path instead of a list of rows: `read_gifts("gifts.csv",
    source="raisers_edge")`.

=== "Salesforce NPSP"

    Export your Opportunity report (**Reports > New Report**, an Opportunity
    report type) with the account/contact key, close date, amount, and
    stage columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Account ID` (or `AccountId`, `Primary Contact`) | `contact_id` | required |
    | `Close Date` | `receive_date` | required |
    | `Amount` | `total_amount` | required |
    | `Stage` | filtered via `include_stages` | only `Closed Won` counts as money received by default; `Pledged` is excluded |

    ```python
    from philanthropy.ingest import read_gifts

    rows = [
        {"Account ID": "88", "Close Date": "2025-01-10",
         "Amount": "100.00", "Stage": "Pledged"},
        {"Account ID": "88", "Close Date": "2025-02-10",
         "Amount": "100.00", "Stage": "Closed Won"},
    ]
    features = read_gifts(rows, source="npsp")
    print(features.loc["88", "total_gift_amount"])  # 100.0: the pledge is excluded
    ```

    A real export is a CSV file with these same column headers; pass its
    path instead of a list of rows: `read_gifts("gifts.csv", source="npsp")`.

=== "Bloomerang"

    Export your transaction list (**Transactions > Export**) with the
    account number, date, amount, and transaction type columns, saved as
    CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Account Number` (or `AccountId`) | `contact_id` | required |
    | `Date` | `receive_date` | required |
    | `Amount` | `total_amount` | required |
    | `Transaction Type` | filtered via `exclude_entry_types` | `Pledge` rows are excluded by default so the promise isn't double-counted with its `PledgePayment` rows |

    ```python
    from philanthropy.ingest import read_gifts

    rows = [
        {"Account Number": "88", "Date": "2025-01-10",
         "Amount": "1200.00", "Transaction Type": "Pledge"},
        {"Account Number": "88", "Date": "2025-02-10",
         "Amount": "100.00", "Transaction Type": "PledgePayment"},
    ]
    features = read_gifts(rows, source="bloomerang")
    print(features.loc["88", "total_gift_amount"])  # 100.0: the pledge is excluded
    ```

    A real export is a CSV file with these same column headers; pass its
    path instead of a list of rows: `read_gifts("gifts.csv",
    source="bloomerang")`.

=== "DonorPerfect"

    Export a gift report (**Reports > Report Writer**, or the "Gift/Pledge
    detail" canned report) with the donor ID, gift date, gift amount, and
    record type columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Donor ID` (or `DonorID`) | `contact_id` | required |
    | `Gift Date` | `receive_date` | required |
    | `Gift Amount` | `total_amount` | required |
    | `Record Type` | filtered via `exclude_record_types` | `P` (Pledge) and `M` (a split gift's Main total) are excluded by default; `G` (a regular gift or pledge payment) counts |

    ```python
    from philanthropy.ingest import read_gifts

    rows = [
        {"Donor ID": "88", "Gift Date": "2025-01-10",
         "Gift Amount": "1200.00", "Record Type": "P"},
        {"Donor ID": "88", "Gift Date": "2025-02-10",
         "Gift Amount": "100.00", "Record Type": "G"},
    ]
    features = read_gifts(rows, source="donorperfect")
    print(features.loc["88", "total_gift_amount"])  # 100.0: the pledge is excluded
    ```

    A real export is a CSV file with these same column headers; pass its
    path instead of a list of rows: `read_gifts("gifts.csv",
    source="donorperfect")`.

=== "Givebutter"

    Export **Transactions > Export > All Transactions** as CSV. Use "All
    Transactions", not the item-breakdown variant.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Contact ID` (else `Email`) | `contact_id` | required. A row with no contact id is keyed by its lower-cased email, so one person with two emails counts as two donors |
    | `Transaction Date (UTC)` | `receive_date` | required |
    | `Amount` | `total_amount` | required. The gross amount the donor gave; `Fee` and `Donated` (after fees) are not read |
    | `Status Friendly` | filtered via `include_statuses` | only `succeeded` counts by default; `authorized`, `canceled` and `failed` are dropped |

    ```python
    from philanthropy.ingest import read_gifts

    rows = [
        {"Contact ID": "7", "Transaction Date (UTC)": "2025-01-10",
         "Amount": "50.00", "Status Friendly": "succeeded"},
        {"Contact ID": "7", "Transaction Date (UTC)": "2025-02-10",
         "Amount": "50.00", "Status Friendly": "failed"},
    ]
    features = read_gifts(rows, source="givebutter")
    print(features.loc["7", "total_gift_amount"])  # 50.0: the failed charge is excluded
    ```

    Refunds are not subtracted: the export documents only a `Refund Date
    (UTC)` column, not how a refunded row's status or amount reads.

=== "CiviCRM"

    Export a contribution search result (**Search > Find Contributions**,
    or the equivalent APIv4 `Contribution.get` call) with the contact ID,
    contribution date, total amount, and contribution status columns, saved
    as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Contact ID` | `contact_id` | required |
    | `Contribution Date` (or `receive_date` from an APIv4 pull) | `receive_date` | required |
    | `Total Amount` | `total_amount` | required |
    | `Contribution Status` | filtered via `statuses` | only `Completed` counts by default; `Failed`, `Cancelled`, and pending statuses are excluded |

    ```python
    from philanthropy.ingest import read_gifts

    rows = [
        {"Contact ID": "101", "Contribution Date": "2025-01-15",
         "Total Amount": "250.00", "Contribution Status": "Completed"},
        {"Contact ID": "101", "Contribution Date": "2025-06-02",
         "Total Amount": "99.00", "Contribution Status": "Failed"},
    ]
    features = read_gifts(rows, source="civicrm")
    print(features.loc["101", "total_gift_amount"])  # 250.0: the failed contribution is excluded
    ```

    A real export is a CSV file with these same column headers; pass its
    path instead of a list of rows: `read_gifts("gifts.csv",
    source="civicrm")`.

=== "Salesforce Nonprofit Cloud"

    Export **GiftTransaction** rows with the donor key, transaction date, amount, and status columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Donor ID` (or `DonorId`, `AccountId`, `ContactId`) | `contact_id` | required |
    | `Transaction Date` | `receive_date` | required |
    | `Current Amount` | `total_amount` | required |
    | `Status` | filtered via `statuses` | only `Paid` counts by default; `Pending` and `Failed` are excluded (rows with a blank Status are kept) |

    ```python
    from philanthropy.ingest import read_gifts

    features = read_gifts("gift_transactions.csv", source="nonprofit_cloud")
    ```

=== "Blackbaud CRM"

    Export revenue rows with the constituent ID, revenue type, date, and amount columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Constituent ID` | `contact_id` | required |
    | `Date` | `receive_date` | required |
    | `Amount` | `total_amount` | required |
    | `Revenue Type` (or `Type`) | filtered via `revenue_types` | only `Payment` counts by default; `Pledge`, `Recurring gift`, `Matching gift claim`, and `Planned gift` are excluded (rows with a blank Revenue Type are kept) |

    ```python
    from philanthropy.ingest import read_gifts

    features = read_gifts("revenue.csv", source="blackbaud_crm")
    ```

=== "Ellucian Advance"

    Export Transaction List rows with the entity ID, date, legal amount, and type columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Entity ID` (or `ID Number`) | `contact_id` | required |
    | `Date` | `receive_date` | required |
    | `Legal` | `total_amount` | required |
    | `Type` | filtered via `exclude_gift_types` | pledge commitments are excluded by default (`Straight Pledge`, `Bequest Intention`, `Bequest Expectancy`, `EFT`, `Payroll Deduction`, `Telefund Pledge`, `Verbal Pledge`); `Pledge Payment` rows are kept |

    ```python
    from philanthropy.ingest import read_gifts

    features = read_gifts("gifts.csv", source="ellucian_advance")
    ```

=== "Little Green Light"

    Export gift rows with the constituent ID, gift date, amount, and gift type columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `LGL Constituent ID` | `contact_id` | required |
    | `Gift date` | `receive_date` | required |
    | `Amount` | `total_amount` | required |
    | `Gift type` | filtered via `exclude_gift_types` | only `Pledge` is excluded by default; `Pledge payment` rows are kept |

    ```python
    from philanthropy.ingest import read_gifts

    features = read_gifts("gifts.csv", source="little_green_light")
    ```

=== "Neon CRM"

    Export donation rows with the account ID, donation date, donation amount, and donation type columns, saved as CSV.

    | Your column | Maps to | Notes |
    |---|---|---|
    | `Account ID` | `contact_id` | required |
    | `Donation Date` | `receive_date` | required |
    | `Donation Amount` | `total_amount` | required |
    | `Donation Type` | filtered via `exclude_gift_types` | `Pledge` and `Match Pledge` are excluded by default; `Pledge Payment` and `Match Pledge Payment` rows are kept |

    ```python
    from philanthropy.ingest import read_gifts

    features = read_gifts("donations.csv", source="neon")
    ```

## One row per gift instead of per donor

`read_gift_rows` reads the same export with the same filters as `read_gifts`
(pledges, open stages, unpaid schedules, test-mode and non-`Completed`
CiviCRM rows are all dropped the same way), but returns one row per counted
gift with `donor_id`, `gift_date` and `gift_amount`. That is the input
`build_snapshots` and `compare_to_rule` take, so a fiscal-year model and its
rule check read the same gifts the donor-level features count.

```python
from philanthropy.ingest import build_snapshots, read_gift_rows

rows = [
    {"Constituent ID": "88", "Gift Date": "2023-09-10", "Gift Amount": "100", "Gift Type": "Cash"},
    {"Constituent ID": "88", "Gift Date": "2024-01-10", "Gift Amount": "1200", "Gift Type": "Pledge"},
    {"Constituent ID": "88", "Gift Date": "2024-09-10", "Gift Amount": "150", "Gift Type": "Pay-Cash"},
]
gifts = read_gift_rows(rows, source="raisers_edge")  # the pledge is dropped
snapshots = build_snapshots(gifts, kind="response_next_year")
print(snapshots[["period", "period_total", "target"]])  # FY2024, 100.0, gave again: 1
```

For a real export, pass its path: `read_gift_rows("gifts.csv", source="raisers_edge")`.

The source's filter option passes through the same way, for example
`read_gift_rows("gifts.csv", source="npsp", include_stages=("Closed Won",))`.

## Dates outside the US

A slash date such as `03/01/2025` is read month-first by default, so it
becomes 1 March. A UK, Irish, Australian or other day-first export means 3
January. Pass `dayfirst=True` to `read_gifts` and `read_gift_rows` (and
`--dayfirst` to `philanthropy features`, `check` and `train`) to read slash
dates day-first. ISO dates (`2025-01-03`) read the same either way.

```python
from philanthropy.ingest import read_gifts

rows = [{"contact_id": "1", "receive_date": "03/01/2025", "total_amount": "50"}]
features = read_gifts(rows, source="civicrm", dayfirst=True, statuses=None)
print(features.loc["1", "first_gift_date"])  # 2025-01-03
```

A file where every date happens to be `12/xx/yyyy` or earlier reads cleanly
either way, so the library cannot tell the two apart. It only warns when a
date proves the other reading: a first field above 12 when you did not pass
`dayfirst`, a second field above 12 when you did. Pass the flag whenever you
know where the export came from.

## Next step

`read_gifts` returns one row per donor, indexed by `contact_id`, with
columns like `total_gift_amount`, `gift_count`, and `recency_days`. Feed
that straight into a model, e.g. `DonorPropensityModel` or
`LapsePredictor`, the same way the [Results](../results/index.md) pages do,
or see [Use the CLI](use_the_cli.md) to run this from the command line
without writing any code. If your columns, category codes or weights need
handling, see [Fit Models to Your CRM Columns](fit_models_to_your_crm_columns.md);
to forecast each donor's future giving from the gift history alone, see
[Estimate Donor Lifetime Value](estimate_donor_lifetime_value.md).
