import numpy as np
import pandas as pd

from complaintwait.snapshot import BUSY_COLUMNS, busy, seen_on

CUT = pd.Timestamp("2024-07-01")


def with_another_future(table: pd.DataFrame, moment: pd.Timestamp) -> pd.DataFrame:
    """The same past, and a different story after `moment`: requests that were open then get other
    closing dates or none, and the requests made later are replaced."""
    past = table[table["created"] < moment].copy()
    unknown = ~(past["closed"] <= moment)
    past.loc[unknown, "closed"] = [
        moment + pd.Timedelta(hours=1 + i) if i % 2 else pd.NaT for i in range(unknown.sum())
    ]
    later = table[table["created"] >= moment].sample(frac=0.5, random_state=1).copy()
    later["closed"] = later["created"]
    later["type"] = "street condition"
    return pd.concat([past, later]).sort_values("created").reset_index(drop=True)


def test_a_request_closed_after_the_cut_off_counts_as_open(table):
    seen = seen_on(table, CUT)
    assert (seen["created"] < CUT).all()
    waiting = seen[~seen["done"]]
    assert table.loc[waiting.index, "closed"].notna().any()
    assert waiting["closed"].isna().all()
    np.testing.assert_allclose(
        waiting["days"], (CUT - waiting["created"]) / pd.Timedelta(days=1), rtol=1e-12
    )


def test_nothing_after_the_cut_off_reaches_the_training_table(table):
    other = with_another_future(table, CUT)
    assert not other.equals(table)
    pd.testing.assert_frame_equal(seen_on(table, CUT), seen_on(other, CUT))


def test_busy_counts_only_what_happened_before_each_request(table):
    rows = seen_on(table, CUT)
    now = rows["created"].iloc[-1]
    other = with_another_future(table, now)
    last = rows.tail(1)
    before = busy(table, last)
    assert before.notna().all().all()
    pd.testing.assert_frame_equal(before, busy(other, last))


def test_busy_notices_a_rush():
    calm = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    rush = pd.date_range("2024-03-25", "2024-03-31", freq="h")
    created = pd.Series(calm.append(rush)).sort_values(ignore_index=True)
    rows = pd.DataFrame({"created": created, "closed": pd.NaT, "agency": "DOT", "type": "pothole"})
    rows["closed"] = pd.to_datetime(rows["closed"])
    result = busy(rows, rows)
    assert list(result.columns) == BUSY_COLUMNS
    assert result["type_new"].iloc[-1] > 4
    assert abs(result.loc[rows["created"] == "2024-03-20", "type_new"].iloc[0] - 1) < 0.01
    assert result["type_new"].iloc[:50].isna().all()  # no history yet
