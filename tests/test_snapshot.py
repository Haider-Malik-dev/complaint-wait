import numpy as np
import pandas as pd

from complaintwait.snapshot import seen_on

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
