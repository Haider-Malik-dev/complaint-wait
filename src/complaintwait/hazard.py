"""A learned model: the chance that a request still open is closed in the next stretch of time."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from complaintwait.snapshot import BUSY_COLUMNS

_MINUTES = [15, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1080]
_DAYS = [1, 1.5, 2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21, 28, 35, 45, 60, 75, 90, 120, 150, 180]
_LONG = [240, 300, 365, 450, 540]
# Ends of the stretches, in days. The first one is "closed in the second it was made".
EDGES = np.array([0.0, *(m / 1440 for m in _MINUTES), *_DAYS, *_LONG])

KIND_COLUMNS = {
    "agency": ["agency"],
    "type": ["agency", "type"],
    "detail": ["agency", "type", "detail"],
    "place": ["place"],
    "borough": ["borough"],
    "channel": ["channel"],
}
MOST_KINDS = 250  # the boosting code takes at most 255 values per column


def stretches(days: np.ndarray, done: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One line per request and stretch it was open for: request, stretch, closed in it or not.

    A request that is still open contributes only the stretches it has waited through in full.
    """
    days, done = np.asarray(days, dtype=float), np.asarray(done, dtype=bool)
    ends = np.where(
        done,
        np.searchsorted(EDGES, days, side="left") + 1,
        np.searchsorted(EDGES, days, side="right"),
    )
    lengths = np.minimum(ends, len(EDGES))
    request = np.repeat(np.arange(len(days)), lengths)
    first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    stretch = np.arange(lengths.sum()) - np.repeat(first, lengths)
    return request, stretch, done[request] & (stretch == ends[request] - 1)


class GridForecast:
    """The share still open at the end of each stretch, with a constant rate in between."""

    def __init__(self, open_at_edges: np.ndarray) -> None:
        self.log_open = np.log(np.clip(open_at_edges, 1e-12, 1.0))

    def still_open(self, days: np.ndarray) -> np.ndarray:
        """Share still open: one line per request, one column per length of wait."""
        days = np.minimum(np.atleast_1d(np.asarray(days, dtype=float)), EDGES[-1])
        right = np.clip(np.searchsorted(EDGES, days, side="left"), 1, len(EDGES) - 1)
        part = (days - EDGES[right - 1]) / (EDGES[right] - EDGES[right - 1])
        low, high = self.log_open[:, right - 1], self.log_open[:, right]
        return np.exp(low + (high - low) * part)

    def within(self, share: float, already: float | None = None) -> np.ndarray:
        left = 0.0 if already is None else np.log(self.still_open(already)[:, 0])
        target = (left + np.log(1 - share)) * np.ones(len(self.log_open))
        reached = self.log_open <= target[:, None]
        at = reached.argmax(axis=1)
        rows = np.arange(len(at))
        before = np.maximum(at - 1, 0)
        low, high = self.log_open[rows, before], self.log_open[rows, at]
        with np.errstate(invalid="ignore", divide="ignore"):
            part = np.where(at > 0, (target - low) / (high - low), 0.0)
        days = EDGES[before] + part * (EDGES[at] - EDGES[before])
        return np.where(reached.any(axis=1), days, np.inf)


class HazardModel:
    """Gradient boosting over stretches of time.

    `rows` may hold only what is known when a request is made. The hour and the weekday of a
    stretch are known then too, and matter because many offices close tickets in working hours.
    """

    def __init__(self, use_busy: bool = True, trees: int = 150, leaves: int = 31) -> None:
        self.use_busy, self.trees, self.leaves = use_busy, trees, leaves

    def _codes(self, rows: pd.DataFrame, name: str) -> pd.Series:
        columns = KIND_COLUMNS[name]
        keys = rows[columns[0]].str.cat([rows[c] for c in columns[1:]], sep="|")
        return keys.map(self.kinds_[name]).astype(float)

    def _per_request(self, rows: pd.DataFrame) -> np.ndarray:
        columns = [self._codes(rows, name) for name in KIND_COLUMNS]
        columns.append(rows["created"].dt.month)
        if self.use_busy:
            columns += [rows[name] for name in BUSY_COLUMNS]
        return np.column_stack(columns).astype(np.float32)

    @staticmethod
    def _per_stretch(rows: pd.DataFrame, request: np.ndarray, stretch: np.ndarray) -> np.ndarray:
        created = rows["created"]
        hour = (created - created.dt.normalize()) / pd.Timedelta(hours=1)
        hour, weekday = hour.to_numpy()[request], created.dt.day_of_week.to_numpy()[request]
        middle = np.concatenate([[0.0], (EDGES[1:] + EDGES[:-1]) / 2])[stretch]
        clock = hour + 24 * middle
        return np.column_stack([stretch, clock % 24, (weekday + clock // 24) % 7]).astype(
            np.float32
        )

    def fit(self, rows: pd.DataFrame) -> HazardModel:
        self.kinds_ = {}
        for name, columns in KIND_COLUMNS.items():
            keys = rows[columns[0]].str.cat([rows[c] for c in columns[1:]], sep="|")
            common = keys.value_counts().index[:MOST_KINDS]
            self.kinds_[name] = {key: code for code, key in enumerate(common)}
        request, stretch, closed = stretches(rows["days"], rows["done"])
        inputs = np.hstack(
            [self._per_request(rows)[request], self._per_stretch(rows, request, stretch)]
        )
        categorical = np.arange(inputs.shape[1]) < len(KIND_COLUMNS)
        self.model_ = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=self.trees,
            max_leaf_nodes=self.leaves,
            min_samples_leaf=200,
            l2_regularization=1.0,
            categorical_features=categorical,
            early_stopping=False,
            random_state=0,
        ).fit(inputs, closed)
        return self

    def predict(self, rows: pd.DataFrame, at_once: int = 4000) -> GridForecast:
        """The requests are handled in parts, because each one becomes a line per stretch."""
        parts = []
        for start in range(0, len(rows), at_once):
            part = rows.iloc[start : start + at_once]
            request = np.repeat(np.arange(len(part)), len(EDGES))
            stretch = np.tile(np.arange(len(EDGES)), len(part))
            inputs = np.hstack(
                [self._per_request(part)[request], self._per_stretch(part, request, stretch)]
            )
            chance = self.model_.predict_proba(inputs)[:, 1].reshape(len(part), -1)
            parts.append(np.cumprod(1 - chance, axis=1))
        return GridForecast(np.vstack(parts))
