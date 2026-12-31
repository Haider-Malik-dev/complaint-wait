"""Download a fixed sample of NYC 311 requests, and turn it into one clean table."""

from __future__ import annotations

import csv
import http.client
import io
import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ENDPOINT = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "borough",
    "status",
    "open_data_channel_type",
]
# Three of the hundred possible endings of a request number, so about 3% of all requests. The
# numbers are handed out in order, so the ending says nothing about the request.
ENDINGS = ("07", "41", "88")
FIRST_MONTH, LAST_MONTH = "2023-07", "2025-06"


class DataError(ValueError):
    """The input is not something this package can read, with a message that says why."""


class StaleError(DataError):
    """The months on disk are from an earlier day than the months asked for."""


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def month_query(month: str) -> str:
    """The SoQL condition for one month of the sample."""
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    endings = " or ".join(f"unique_key like '%{ending}'" for ending in ENDINGS)
    return f"created_date >= '{start:%Y-%m-%d}' and created_date < '{end:%Y-%m-%d}' and ({endings})"


def _url(**parameters: str) -> str:
    return ENDPOINT + "?" + urllib.parse.urlencode({f"${k}": v for k, v in parameters.items()})


def fetch_month(month: str, get: Callable[[str], bytes] = _get, tries: int = 4) -> bytes:
    """One month as CSV. The server sometimes ends a long answer early without an error, so the
    rows are counted against what the server says it has."""
    where = month_query(month)
    problem = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(2**attempt)
        try:
            expected = int(get(_url(select="count(*)", where=where)).split()[-1].strip(b'"'))
            body = get(
                _url(select=",".join(COLUMNS), where=where, order="unique_key", limit="50000")
            )
        except (OSError, http.client.HTTPException) as error:
            problem = str(error)
            continue
        found = sum(1 for _ in csv.reader(io.StringIO(body.decode("utf-8")))) - 1
        if found == expected and body.endswith(b"\n"):
            return body
        problem = f"got {found} rows, the server has {expected}"
        if found == expected:
            problem = "the last row is cut off"
    raise DataError(f"{month}: {problem}")


def _today() -> pd.Timestamp:
    return pd.Timestamp(f"{datetime.now(UTC):%Y-%m-%d}")


def _months(folder: Path) -> list[Path]:
    return sorted(folder.glob("20??-??.csv"))


def _fetched(folder: Path) -> pd.Timestamp:
    return pd.Timestamp(json.loads((folder / "snapshot.json").read_text())["fetched"])


def download(
    folder: Path,
    first: str = FIRST_MONTH,
    last: str = LAST_MONTH,
    get: Callable[[str], bytes] = _get,
    say: Callable[[str], None] = lambda text: None,
    again: bool = False,
) -> None:
    """Write one CSV per month and note the day of the download. Finished months are kept.

    All months together show the city on one day, and nothing later can be used. With `again` the
    months of an earlier day are replaced, including those outside `first` and `last`.
    """
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "snapshot.json"
    if note.exists() and _fetched(folder) < _today():
        after = pd.Timestamp(last + "-01") + pd.offsets.MonthBegin(1)
        if again:
            old = _months(folder)
            first, last = min([first, *(p.stem for p in old)]), max([last, *(p.stem for p in old)])
            for path in (note, *old):
                path.unlink()
        elif after > _fetched(folder):
            raise StaleError(
                f"the months in {folder} show the city on {_fetched(folder):%Y-%m-%d}, so requests "
                f"made after that day would be left out. Add --again to fetch every month anew"
            )
    if not note.exists():
        note.write_text(json.dumps({"fetched": f"{_today():%Y-%m-%d}"}) + "\n")
    for month in pd.period_range(first, last, freq="M").astype(str):
        path = folder / f"{month}.csv"
        if path.exists():
            continue
        partial = path.with_suffix(".part")
        partial.write_bytes(fetch_month(month, get))
        partial.replace(path)
        say(f"{month}: done")


def load(folder: Path) -> tuple[pd.DataFrame, pd.Timestamp, dict[str, int]]:
    """Every downloaded month as one clean table, the day it was fetched, and what was changed."""
    files = _months(folder)
    if not files or not (folder / "snapshot.json").exists():
        raise DataError(f"no downloaded months in {folder}")
    raw = pd.concat(
        [pd.read_csv(file, dtype=str, keep_default_na=False) for file in files], ignore_index=True
    )
    fetched = _fetched(folder)
    table, rules = clean(raw, fetched)
    return table, fetched, rules


# Half of the closed requests of this agency have no closing date, so its waits cannot be known.
NO_CLOSING_DATES = ("DHS",)
# This agency records the day of closing and no time.
DAY_ONLY = ("DOB",)
CLOCK_CHANGE = pd.Timedelta(hours=1)


def _tidy(column: pd.Series) -> pd.Series:
    return column.str.strip().str.lower()


def clean(raw: pd.DataFrame, fetched: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row per request, and how many rows each rule touched.

    `closed` is empty for a request that was still open when the data was fetched. The status
    column is not used: it shows today's state, without saying since when.
    """
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise DataError(f"missing columns: {', '.join(sorted(missing))}")
    rules = {"rows": len(raw)}
    rows = raw.drop_duplicates("unique_key", keep="last")
    rules["repeated request numbers, dropped"] = len(raw) - len(rows)

    left_out = rows["agency"].isin(NO_CLOSING_DATES)
    rules["agency without usable closing dates, dropped"] = int(left_out.sum())
    rows = rows[~left_out]

    created = pd.to_datetime(rows["created_date"], errors="coerce")
    closed = pd.to_datetime(rows["closed_date"], errors="coerce")
    impossible = created.isna() | (closed < created - CLOCK_CHANGE)
    rules["closed before it was made, dropped"] = int(impossible.sum())
    rows, created, closed = rows[~impossible], created[~impossible], closed[~impossible]

    # Clocks go back one hour in November, so a short wait across that hour comes out negative.
    turned_back = closed < created
    rules["negative by under an hour (clock change), set to zero"] = int(turned_back.sum())
    closed = closed.mask(turned_back, created)

    # A closing stamped 00:00:00 has a date and no time. Only at the end of that day is it certain
    # to have happened. The agency that never records a time repeats the time of the request when
    # it closes one on the same day.
    day_only = (closed == closed.dt.normalize()) | (
        rows["agency"].isin(DAY_ONLY) & (closed == created)
    )
    rules["closing date without a time, set to the end of that day"] = int(day_only.sum())
    closed = closed.mask(day_only, closed.dt.normalize() + pd.Timedelta(days=1))

    later = closed > fetched + pd.Timedelta(days=1)
    rules["closing date in the future, counted as open"] = int(later.sum())
    closed = closed.mask(later)

    rules["closed in the second it was made, kept"] = int((closed == created).sum())
    rules["still open when fetched"] = int(closed.isna().sum())
    rules["rows used"] = len(rows)
    table = pd.DataFrame(
        {
            "created": created,
            "closed": closed,
            "agency": rows["agency"].str.strip(),
            "type": _tidy(rows["complaint_type"]),
            "detail": _tidy(rows["descriptor"]),
            "place": _tidy(rows["location_type"]),
            "borough": _tidy(rows["borough"]),
            "channel": _tidy(rows["open_data_channel_type"]),
        }
    )
    return table.sort_values("created", kind="stable").reset_index(drop=True), rules
