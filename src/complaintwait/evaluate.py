"""Fit on the past as it looked then, choose on a later window, and report on a third one."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from complaintwait.curves import CurvePerGroup
from complaintwait.data import DataError
from complaintwait.hazard import HazardModel
from complaintwait.snapshot import BATCH_SHARE, busy, seen_on, share_on_busiest_days

TUNING_START = pd.Timestamp("2024-07-01")
TEST_START = pd.Timestamp("2025-01-01")
TEST_END = pd.Timestamp("2025-07-01")

# "Is it closed within ...": the questions a forecast is scored on, from an hour to three months.
HORIZONS = np.array([1 / 24, 0.25, 1, 3, 7, 14, 30, 60, 90])
# Waits are compared up to a year. Every request in the test period can be followed that long.
LONGEST = 365.0

TYPE = ["agency", "type"]
DETAIL = [*TYPE, "detail"]
BY_TYPE = [TYPE, ["agency"]]
BY_DETAIL_AND_BOROUGH = [[*DETAIL, "borough"], DETAIL, [*TYPE, "borough"], *BY_TYPE]


class ClosedOnly(CurvePerGroup):
    """The usual shortcut, kept to show what it costs: leave out whatever is still open."""

    def fit(self, rows: pd.DataFrame) -> CurvePerGroup:
        return super().fit(rows[rows["done"]])


CANDIDATES: dict[str, Callable] = {
    "one curve for everything": lambda: CurvePerGroup([]),
    "curve per type, open requests ignored": lambda: ClosedOnly(BY_TYPE),
    "curve per type": lambda: CurvePerGroup(BY_TYPE),
    "curve per type and borough": lambda: CurvePerGroup([[*TYPE, "borough"], *BY_TYPE]),
    "curve per detail": lambda: CurvePerGroup([DETAIL, *BY_TYPE]),
    "curve per detail and borough, 50 or more": lambda: CurvePerGroup(BY_DETAIL_AND_BOROUGH),
    "curve per detail and borough, 20 or more": lambda: CurvePerGroup(BY_DETAIL_AND_BOROUGH, 20),
    "curve per detail and borough, 10 or more": lambda: CurvePerGroup(BY_DETAIL_AND_BOROUGH, 10),
    "boosting, 75 trees": lambda: HazardModel(trees=75),
    "boosting, 150 trees": lambda: HazardModel(trees=150),
    "boosting, 300 trees": lambda: HazardModel(trees=300),
    "boosting, 150 trees, not told how busy": lambda: HazardModel(use_busy=False),
}


def squared_misses(forecast, rows: pd.DataFrame, moment: pd.Timestamp) -> np.ndarray:
    """(chance still open - really still open)^2, one line per request, one column per horizon.

    `rows` must come from `seen_on(..., moment)`. Whether a request was closed within 30 days is
    only known 30 days after it was made, so younger ones are left empty at that horizon. That
    depends on the day it was made and never on the wait, so it does not favour quick ones.
    """
    age = ((moment - rows["created"]) / pd.Timedelta(days=1)).to_numpy()
    still = rows["days"].to_numpy()[:, None] > HORIZONS
    misses = (forecast.still_open(HORIZONS) - still) ** 2
    return np.where(age[:, None] >= HORIZONS, misses, np.nan)


def brier(misses: np.ndarray) -> float:
    """Mean over requests, then over horizons, so each horizon counts the same."""
    return float(np.nanmean(misses, axis=0).mean())


def tune(table: pd.DataFrame, names: list[str], say: Callable[[str], None] = print) -> dict:
    """Fit on what was visible when the tuning window began, score as of the day it ended."""
    before = seen_on(table, TUNING_START)
    window = seen_on(table, TEST_START)
    window = window[window["created"] >= TUNING_START]
    if before.empty or window.empty:
        raise DataError("no requests in the training or the tuning period")
    before, window = (rows.join(busy(table, rows)) for rows in (before, window))
    scores = {}
    for name in names:
        forecast = CANDIDATES[name]().fit(before).predict(window)
        scores[name] = brier(squared_misses(forecast, window, TEST_START))
        say(f"{scores[name]:.5f}  {name}")
    return scores


# Chosen on the tuning window, before anything from 2025 was scored.
CHOSEN = "curve per detail and borough, 20 or more"
LEARNED = "boosting, 150 trees"
REDRAWN = "curve per detail and borough, redrawn every month"
REPORTED = [
    "one curve for everything",
    "curve per type, open requests ignored",
    "curve per type",
    CHOSEN,
    LEARNED,
]


def concordance(days: np.ndarray, done: np.ndarray, stated: np.ndarray) -> tuple[float, int]:
    """Pairs put in the right order, and the pairs that can be compared.

    A pair counts if one request was closed while the other was still open. Equal forecasts score
    half. Works through the waits from long to short with a Fenwick tree over the forecasts.
    """
    ranks = np.unique(stated, return_inverse=True)[1] + 1
    size = int(ranks.max())
    tree = [0] * (size + 1)
    order = np.lexsort((done, -days))
    days, done, ranks = days[order].tolist(), done[order].tolist(), ranks[order].tolist()

    def up_to(rank: int) -> int:
        total = 0
        while rank > 0:
            total += tree[rank]
            rank -= rank & -rank
        return total

    right, pairs, start = 0.0, 0, 0
    while start < len(days):
        # Requests with the same wait: the ones still open outlast those closed at that moment.
        end = start
        while end < len(days) and days[end] == days[start] and done[end] == done[start]:
            end += 1
        if done[start]:
            for rank in ranks[start:end]:
                longer = start - up_to(rank)
                equal = up_to(rank) - up_to(rank - 1)
                right += longer + equal / 2
                pairs += start
        for rank in ranks[start:end]:
            while rank <= size:
                tree[rank] += 1
                rank += rank & -rank
        start = end
    return right, pairs


def concordance_within(rows: pd.DataFrame, stated: np.ndarray, keys: list[str]) -> float:
    """Concordance over pairs of the same kind only."""
    days, done = rows["days"].to_numpy(), rows["done"].to_numpy()
    parts = [
        concordance(days[places], done[places], stated[places])
        for places in rows.groupby(keys).indices.values()
    ]
    right, pairs = np.sum(parts, axis=0)
    return float(right / pairs)


def pinball(days: np.ndarray, stated: np.ndarray, share: float) -> np.ndarray:
    """Days off, where being too low on a "nine in ten" figure costs nine times being too high."""
    gap = np.minimum(days, LONGEST) - np.minimum(stated, LONGEST)
    return np.maximum(share * gap, (share - 1) * gap)


def _share(kept: np.ndarray, given: np.ndarray) -> float | None:
    return float(kept[given].mean()) if given.any() else None


def _claims(days: np.ndarray, low: np.ndarray, half: np.ndarray, most: np.ndarray) -> dict:
    """How often the real wait keeps to what was stated.

    Some kinds are left open so often that no figure is given. Nothing was promised for those, so
    they are counted apart and do not pass as kept.
    """
    error = np.abs(np.minimum(days, LONGEST) - np.minimum(half, LONGEST))
    has_half, has_most = np.isfinite(half), np.isfinite(most)
    return {
        "requests": len(days),
        "closed_within_the_half_figure": _share(days <= half, has_half),
        "closed_within_the_nine_in_ten_figure": _share(days <= most, has_most),
        "inside_the_80_percent_range": _share((days >= low) & (days <= most), has_most),
        "no_half_figure": float(1 - has_half.mean()),
        "no_nine_in_ten_figure": float(1 - has_most.mean()),
        "median_error_days": float(np.median(error)),
    }


def score(forecast, rows: pd.DataFrame, moment: pd.Timestamp) -> tuple[dict, np.ndarray]:
    """Everything reported about one model, and its squared misses per request."""
    days, done = rows["days"].to_numpy(), rows["done"].to_numpy()
    low, half, most = (forecast.within(share) for share in (0.1, 0.5, 0.9))
    misses = squared_misses(forecast, rows, moment)
    right, pairs = concordance(days, done, half)
    result = {
        "brier": brier(misses),
        "brier_by_horizon_days": dict(
            zip([f"{h:.3g}" for h in HORIZONS], np.nanmean(misses, axis=0).tolist(), strict=True)
        ),
        **_claims(days, low, half, most),
        "pinball_half_days": float(pinball(days, half, 0.5).mean()),
        "pinball_nine_in_ten_days": float(pinball(days, most, 0.9).mean()),
        "concordance": right / pairs,
        "concordance_same_type": concordance_within(rows, half, TYPE),
        "by_agency": {
            agency: _claims(days[at], low[at], half[at], most[at])
            for agency, at in rows.groupby("agency").indices.items()
        },
        "already_waiting": {},
    }
    for already in (1, 7, 30):
        at = days > already
        claims = _claims(
            days[at],
            forecast.within(0.1, already)[at],
            forecast.within(0.5, already)[at],
            forecast.within(0.9, already)[at],
        )
        result["already_waiting"][f"{already} days"] = claims
    return result, misses


def compare(first: np.ndarray, second: np.ndarray, created: pd.Series, seed: int = 0) -> dict:
    """How much lower the Brier score of `second` is, with a 95% interval from whole weeks.

    Storms, cold spells and bulk closings hit many requests at once, so they are not independent.
    """
    gap = (first - second).mean(axis=1)
    week = ((created - pd.Timestamp("2024-12-30")).dt.days // 7).to_numpy()
    totals = pd.DataFrame({"gap": gap, "n": 1}).groupby(week).sum().to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(totals), size=(2000, len(totals)))
    sums = totals[picks].sum(axis=1)
    low, high = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
    return {"lower_by": float(gap.mean()), "low": float(low), "high": float(high)}


def _figure(days: float) -> float | None:
    """Days for the report. JSON has no infinity, so "never reached" becomes null."""
    return float(days) if np.isfinite(days) else None


class InParts:
    """One forecast for all requests, put together from one for each part of them."""

    def __init__(self, parts: list[tuple[np.ndarray, object]]) -> None:
        self.parts = parts
        self.count = sum(len(at) for at, _ in parts)

    def still_open(self, days: np.ndarray) -> np.ndarray:
        out = np.empty((self.count, len(np.atleast_1d(days))))
        for at, forecast in self.parts:
            out[at] = forecast.still_open(days)
        return out

    def within(self, share: float, already: float | None = None) -> np.ndarray:
        out = np.empty(self.count)
        for at, forecast in self.parts:
            out[at] = forecast.within(share, already)
        return out


def redrawn(table: pd.DataFrame, rows: pd.DataFrame, name: str) -> InParts:
    """Forecasts by curves drawn anew at the start of each month, from the table of that day."""
    months = rows["created"].dt.to_period("M").to_numpy()
    parts = []
    for month in np.unique(months):
        at = np.flatnonzero(months == month)
        model = CANDIDATES[name]().fit(seen_on(table, month.start_time))
        parts.append((at, model.predict(rows.iloc[at])))
    return InParts(parts)


def by_kind(forecast, before: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    """Per type, most common first: what was stated and what happened."""
    days = test["days"].to_numpy()
    low, half, most = (forecast.within(share) for share in (0.1, 0.5, 0.9))
    seen = before.groupby(TYPE).size().to_dict()
    busiest = share_on_busiest_days(before).to_dict()
    out = []
    for key, at in test.groupby(TYPE).indices.items():
        real = np.sort(days[at])
        out.append(
            {
                "agency": key[0],
                "type": key[1],
                "in_training": seen.get(key, 0),
                "closed_in_batches": busiest.get(key, 0) >= BATCH_SHARE,
                # Boroughs and details have their own figures; this is the one in the middle.
                "stated_half": _figure(np.median(half[at])),
                "stated_nine_in_ten": _figure(np.median(most[at])),
                "real_half": _figure(real[int(np.ceil(0.5 * len(at))) - 1]),
                "real_nine_in_ten": _figure(real[int(np.ceil(0.9 * len(at))) - 1]),
                **_claims(days[at], low[at], half[at], most[at]),
            }
        )
    return sorted(out, key=lambda kind: -kind["requests"])


def evaluate(table: pd.DataFrame, fetched: pd.Timestamp, names: list[str] | None = None) -> dict:
    """Fit on what was visible on 1 January 2025 and score the requests of the next six months.

    How they ended is read from the data as fetched, long after the last of them was made.
    """
    before = seen_on(table, TEST_START)
    test = seen_on(table, fetched)
    test = test[(test["created"] >= TEST_START) & (test["created"] < TEST_END)]
    if before.empty or test.empty:
        raise DataError("no requests in the training or the test period")
    if fetched < TEST_END + pd.Timedelta(days=LONGEST):
        raise DataError("the data was fetched too early to know how the test requests ended")
    before, test = (rows.join(busy(table, rows)) for rows in (before, test))
    report: dict = {
        "fetched": f"{fetched:%Y-%m-%d}",
        "requests": {
            "training": len(before),
            "training_still_open": int((~before["done"]).sum()),
            "test": len(test),
            "test_still_open": int((~test["done"]).sum()),
        },
        "models": {},
    }
    misses = {}
    for name in names or REPORTED:
        model = CANDIDATES[name]().fit(before)
        forecast = model.predict(test)
        report["models"][name], misses[name] = score(forecast, test, fetched)
        if name == CHOSEN:
            chosen = forecast
    if CHOSEN in misses:
        # Not a candidate for the choice above: the same curves, kept up to date.
        monthly = redrawn(table, test, CHOSEN)
        report["models"][REDRAWN], misses[REDRAWN] = score(monthly, test, fetched)
    gains = {}
    for first, second in (("curve per type", CHOSEN), (CHOSEN, LEARNED), (CHOSEN, REDRAWN)):
        if first in misses and second in misses:
            gains[f"{second} against {first}"] = compare(
                misses[first], misses[second], test["created"]
            )
    report["brier_gains_95pct"] = gains
    if CHOSEN in misses:
        kinds = by_kind(chosen, before, test)
        report["kinds"] = kinds[:15]
        report["least_reliable"] = sorted(
            (
                kind
                for kind in kinds
                if kind["requests"] >= 100 and kind["no_nine_in_ten_figure"] < 0.5
            ),
            key=lambda kind: kind["closed_within_the_nine_in_ten_figure"],
        )[:10]
        report["closed_in_batches"] = [kind for kind in kinds if kind["closed_in_batches"]]
        report["trouble"] = trouble(chosen, before, test)
    return report


def trouble(forecast, before: pd.DataFrame, test: pd.DataFrame) -> dict:
    """The claims of the chosen curves on rare kinds and on kinds that are closed in batches."""
    days = test["days"].to_numpy()
    figures = [forecast.within(share) for share in (0.1, 0.5, 0.9)]
    keys = pd.MultiIndex.from_frame(test[TYPE])
    seen = before.groupby(TYPE).size().reindex(keys, fill_value=0).to_numpy()
    batch = (share_on_busiest_days(before).reindex(keys) >= BATCH_SHARE).to_numpy()
    groups = {
        "fewer than 50 in training": seen < 50,
        "closed in batches before 2025": batch,
        "all other kinds": (seen >= 50) & ~batch,
    }
    return {
        name: _claims(days[at], *(figure[at] for figure in figures)) if at.any() else None
        for name, at in groups.items()
    }
