"""Invented requests, so the tests need no download."""

import numpy as np
import pandas as pd
import pytest

KINDS = [
    # agency, type, usual wait in days
    ("DOT", "street light condition", 12.0),
    ("DOT", "street condition", 3.0),
    ("HPD", "heat/hot water", 1.5),
    ("NYPD", "noise - residential", 0.05),
]


def make_table(
    count: int = 1200,
    start: str = "2024-01-01",
    days: int = 300,
    never: float = 0.1,
    seed: int = 0,
):
    """Waits are exponential, twice as long in Queens. A share of the requests is never closed."""
    rng = np.random.default_rng(seed)
    kinds = [KINDS[i] for i in rng.integers(0, len(KINDS), count)]
    created = pd.Timestamp(start) + pd.to_timedelta(rng.uniform(0, days, count), unit="D")
    borough = rng.choice(["bronx", "queens"], count)
    usual = np.array([kind[2] for kind in kinds]) * np.where(borough == "queens", 2.0, 1.0)
    closed = pd.Series(created + pd.to_timedelta(rng.exponential(usual), unit="D"))
    table = pd.DataFrame(
        {
            "created": created,
            "closed": closed.mask(rng.random(count) < never),
            "agency": [kind[0] for kind in kinds],
            "type": [kind[1] for kind in kinds],
            "detail": rng.choice(["lamp out", "other"], count),
            "place": "street",
            "borough": borough,
            "channel": rng.choice(["online", "phone"], count),
        }
    )
    table[["created", "closed"]] = table[["created", "closed"]].apply(lambda c: c.dt.floor("s"))
    return table.sort_values("created").reset_index(drop=True)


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


@pytest.fixture(scope="session")
def table() -> pd.DataFrame:
    return make_table()
