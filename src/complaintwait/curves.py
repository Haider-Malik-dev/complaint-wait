"""Kaplan-Meier: the share of requests still open after each length of time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Curve:
    """A falling step function. `days` holds the lengths of wait at which something was closed."""

    days: np.ndarray
    open: np.ndarray  # share still open just after each of `days`
    rows: int
    longest: float  # the longest wait seen, open or closed; the curve says nothing beyond it

    def still_open(self, days: np.ndarray | float) -> np.ndarray:
        steps = np.searchsorted(self.days, days, side="right")
        return np.concatenate([[1.0], self.open])[steps]

    def within(self, share: float, already: float | None = None) -> float:
        """Total days within which `share` of requests are closed; infinite if never reached.

        With `already`, only requests still open after that many days count.
        """
        left = 1.0 if already is None else float(self.still_open(already))
        if left <= 0:
            return np.inf
        # The tolerance keeps rounding in the running product from skipping a step.
        reached = np.flatnonzero(self.open <= left * (1 - share) + 1e-12)
        return float(self.days[reached[0]]) if len(reached) else np.inf


def kaplan_meier(days: np.ndarray, done: np.ndarray) -> Curve:
    """Requests that are still open count as waiting up to today, and then leave the count.

    Leaving them out instead would keep only the quick ones and make every wait look shorter.
    """
    days, done = np.asarray(days, dtype=float), np.asarray(done, dtype=bool)
    if len(days) == 0:
        raise ValueError("a curve needs at least one request")
    times, where = np.unique(days, return_inverse=True)
    closed = np.bincount(where, weights=done, minlength=len(times))
    leaving = np.bincount(where, minlength=len(times))
    waiting = len(days) - np.concatenate([[0], np.cumsum(leaving)[:-1]])
    share = np.cumprod(1 - closed / waiting)
    steps = closed > 0
    return Curve(times[steps], share[steps], len(days), float(times[-1]))


class GroupForecast:
    """The waits to expect for a list of requests, each of which points to one curve."""

    def __init__(self, curves: list[Curve], which: np.ndarray) -> None:
        self.curves, self.which = curves, which

    def still_open(self, days: np.ndarray) -> np.ndarray:
        """Share still open: one line per request, one column per length of wait."""
        return np.array([curve.still_open(np.asarray(days)) for curve in self.curves])[self.which]

    def within(self, share: float, already: float | None = None) -> np.ndarray:
        return np.array([curve.within(share, already) for curve in self.curves])[self.which]


class CurvePerGroup:
    """One curve per kind of complaint. A kind with too few requests uses the next wider group."""

    def __init__(self, levels: list[list[str]], at_least: int = 50) -> None:
        self.levels = levels
        self.at_least = at_least

    def fit(self, rows: pd.DataFrame) -> CurvePerGroup:
        self.overall_ = kaplan_meier(rows["days"], rows["done"])
        self.curves_ = [
            {
                key: kaplan_meier(part["days"], part["done"])
                for key, part in rows.groupby(level)
                if len(part) >= self.at_least
            }
            for level in self.levels
        ]
        return self

    def find(self, row: dict) -> tuple[Curve, list[str]]:
        """The curve for one request, and the columns that chose it (none for the overall one).

        A column that is missing from `row`, such as an unknown borough, is skipped.
        """
        for level, curves in zip(self.levels, self.curves_, strict=True):
            curve = curves.get(tuple(row.get(column) for column in level))
            if curve is not None:
                return curve, level
        return self.overall_, []

    def predict(self, rows: pd.DataFrame) -> GroupForecast:
        columns = sorted({column for level in self.levels for column in level})
        if not columns:
            return GroupForecast([self.overall_], np.zeros(len(rows), dtype=int))
        curves, which = [], np.zeros(len(rows), dtype=int)
        for key, places in rows.groupby(columns).indices.items():
            which[places] = len(curves)
            curves.append(self.find(dict(zip(columns, key, strict=True)))[0])
        return GroupForecast(curves, which)
