"""What could be known on a given day: which requests were visible, and which were closed."""

from __future__ import annotations

import numpy as np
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


def _seconds(times: pd.Series) -> np.ndarray:
    return times.to_numpy(dtype="datetime64[s]").astype(np.int64)


def _between(times: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """How many sorted times fall in [start, end)."""
    return np.searchsorted(times, end) - np.searchsorted(times, start)


BUSY_COLUMNS = [
    f"{level}_{what}" for level in ("agency", "type") for what in ("new", "growth", "recent_wait")
]
HISTORY_DAYS = 56


def busy(table: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """How busy the agency was just before each request in `rows` was made.

    For the agency and for the kind of complaint: requests in the last 7 days against the usual
    week, the change in the pile of open requests over 28 days, and the usual wait of what was
    closed in the last 28 days. Only events strictly before the request count, so the full table
    may be passed in. Empty for the first weeks of the data, which have no history.
    """
    week = 7 * 86400
    history = HISTORY_DAYS * 86400
    begins = _seconds(table["created"].iloc[:1])[0] if len(table) else 0
    out = pd.DataFrame(index=rows.index, columns=BUSY_COLUMNS, dtype=float)
    for level, keys in (("agency", ["agency"]), ("type", ["agency", "type"])):
        groups = dict(list(table.groupby(keys)))
        for key, part in rows.groupby(keys):
            now = _seconds(part["created"])
            past = groups.get(key)
            if past is None:
                continue
            created = np.sort(_seconds(past["created"]))
            finished = past[past["closed"].notna()].sort_values("closed")
            closed = _seconds(finished["closed"])
            waits = np.log1p((finished["closed"] - finished["created"]) / DAY).to_numpy()
            total = np.concatenate([[0.0], np.cumsum(waits)])

            usual = _between(created, now - history, now) / (HISTORY_DAYS / 7)
            first, last = np.searchsorted(closed, now - 4 * week), np.searchsorted(closed, now)
            with np.errstate(invalid="ignore", divide="ignore"):
                new = _between(created, now - week, now) / usual
                growth = (_between(created, now - 4 * week, now) - (last - first)) / usual
                recent = (total[last] - total[first]) / (last - first)
            values = np.column_stack([new, growth, recent])
            values[~np.isfinite(values)] = np.nan
            values[now - history < begins] = np.nan
            out.loc[part.index, [f"{level}_{w}" for w in ("new", "growth", "recent_wait")]] = values
    return out


# Half of all closings on five days: these are closed in piles, not one by one.
BATCH_SHARE = 0.5


def share_on_busiest_days(seen: pd.DataFrame, days: int = 5, at_least: int = 50) -> pd.Series:
    """Per kind of complaint, the share of its closings that fell on its five busiest closing days.

    A high share means that somebody closes a pile of old requests at once, now and then.
    """
    closed = seen[seen["done"]]
    per_day = closed.groupby(["agency", "type", closed["closed"].dt.normalize()]).size()
    kinds = per_day.groupby(["agency", "type"])
    total = kinds.sum()
    return (kinds.apply(lambda counts: counts.nlargest(days).sum()) / total)[total >= at_least]
