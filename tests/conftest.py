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


def make_table(count: int = 1200, seed: int = 0, start: str = "2024-01-01", days: int = 300):
    """Waits are exponential, twice as long in Queens. One in ten requests is never closed."""
    rng = np.random.default_rng(seed)
    kinds = [KINDS[i] for i in rng.integers(0, len(KINDS), count)]
    created = pd.Timestamp(start) + pd.to_timedelta(rng.uniform(0, days, count), unit="D")
    borough = rng.choice(["bronx", "queens"], count)
    usual = np.array([kind[2] for kind in kinds]) * np.where(borough == "queens", 2.0, 1.0)
    closed = pd.Series(created + pd.to_timedelta(rng.exponential(usual), unit="D"))
    table = pd.DataFrame(
        {
            "created": created,
            "closed": closed.mask(rng.random(count) < 0.1),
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


@pytest.fixture(scope="session")
def table() -> pd.DataFrame:
    return make_table()
