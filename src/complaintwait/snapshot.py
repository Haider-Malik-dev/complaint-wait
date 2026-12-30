"""What could be known on a given day: which requests were visible, and which were closed."""

from __future__ import annotations

import pandas as pd

DAY = pd.Timedelta(days=1)


def seen_on(table: pd.DataFrame, moment: pd.Timestamp) -> pd.DataFrame:
    """The table as it stood at `moment`.

    Later requests are absent. A request closed later counts as open, with the wait so far. Two
    columns are added: `days`, the wait up to closing or up to `moment`, and `done`.
    """
    rows = table[table["created"] < moment].copy()
    rows["closed"] = rows["closed"].where(rows["closed"] <= moment)
    rows["done"] = rows["closed"].notna()
    rows["days"] = (rows["closed"].fillna(moment) - rows["created"]) / DAY
    return rows
