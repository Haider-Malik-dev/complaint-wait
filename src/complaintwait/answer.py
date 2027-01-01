"""Say in plain words how long a complaint takes and whether the wait so far is unusual."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from complaintwait.curves import Curve, CurvePerGroup
from complaintwait.data import DataError
from complaintwait.kinds import kinds_table, missing, no_match, search, spoken
from complaintwait.snapshot import BATCH_SHARE, seen_on, share_on_busiest_days

VERDICTS = [
    (0.5, "a normal wait"),
    (0.2, "longer than usual, and still common"),
    (0.1, "slow"),
    (0.0, "unusual"),
]
FEW = 10  # below this many requests still open, what comes next is a rough guess


@dataclass
class Waits:
    """Fitted curves with what `complaintwait check` needs to find and describe one."""

    curves: CurvePerGroup
    kinds: pd.DataFrame
    batches: set[tuple[str, str]]
    first: str
    last: str

    @classmethod
    def from_table(cls, curves: CurvePerGroup, table: pd.DataFrame, moment: pd.Timestamp) -> Waits:
        rows = seen_on(table, moment)
        if rows.empty:
            raise DataError("no requests to learn from")
        share = share_on_busiest_days(rows)
        return cls(
            curves.fit(rows),
            kinds_table(rows),
            set(share[share >= BATCH_SHARE].index),
            f"{rows['created'].min():%B %Y}",
            f"{rows['created'].max():%B %Y}",
        )

    def find(self, words: str, borough: str | None = None) -> Match:
        """The kind of complaint meant by everyday words, and the curve for it."""
        enough = self.curves.at_least
        found, by_type, asked = search(self.kinds, words, enough)
        if found.empty:
            raise DataError(no_match(self.kinds, words))
        # A type that begins with one of the words comes first, then the most common one. One with
        # too few requests for figures of its own comes last.
        starts = found["type"].map(lambda name: any(name.startswith(w) for w in spoken(words)))
        types = (
            found.assign(starts=starts)
            .groupby(["agency", "type"])
            .agg(starts=("starts", "max"), requests=("requests", "sum"))
            .assign(starts=lambda t: t["starts"] & (t["requests"] >= enough))
            .sort_values(["starts", "requests"], ascending=False)
        )
        agency, name = types.index[0]
        kind = {"agency": agency, "type": name}
        if not by_type:
            here = found[(found["agency"] == agency) & (found["type"] == name)]
            kind["detail"] = here["detail"].iloc[0]  # sorted by size, so the most common one
        if borough:
            kind["borough"] = borough
        curve, level = self.curves.find(kind)
        others = [f"{other} ({who})" for who, other in types.index[1:4]]
        unused = missing(f"{name} {kind.get('detail', '')}", asked)
        said = re.findall(r"[a-z0-9]+", words.lower())  # "upstairs", where `asked` has "upstair"
        unused = [next((s for s in said if s.startswith(word)), word) for word in unused]
        return Match(kind, curve, level, others, (agency, name) in self.batches, unused)


@dataclass
class Match:
    kind: dict[str, str]
    curve: Curve
    level: list[str]  # the parts of `kind` the curve is about; the others had too few requests
    others: list[str]
    in_batches: bool
    unused: list[str]  # words asked for that are not in the city's name for it

    def title(self) -> str:
        name = self.kind["type"]
        if "detail" in self.kind:
            # The city adds notes to itself, as in "catch basin clogged (use comments) (sc)".
            name += ", " + re.sub(r"\s*\([^)]*\)", "", self.kind["detail"])
        agency = self.kind["agency"]
        title = f"{name[0].upper()}{name[1:]} ({agency})"
        if "borough" in self.level:
            title += f" in {self.kind['borough'].title()}"
        unused = [column for column in ("type", "detail", "borough") if column in self.kind]
        unused = [column for column in unused if column not in self.level]
        if "type" in unused:
            who = f"every request to {agency}" if self.level else "every request"
            return f"{title}: too few like this, so these are the figures for {who}"
        if unused:
            title += f": too few for this {' and '.join(unused)} alone, so without it"
        return title


# Unit, its size in days, and the count from which the next unit reads better.
UNITS = [
    ("minute", 1 / 1440, 90),
    ("hour", 1 / 24, 48),
    ("day", 1.0, 120),
    ("month", 365.25 / 12, np.inf),
]


def length(days: float) -> str:
    """A wait in words, rounded up, so that "within 3 days" stays true."""
    if days <= 0:
        return "the moment they are made"
    for unit, size, most in UNITS:
        count = int(np.ceil(days / size - 1e-9))
        if count < most:
            return f"{count} {unit}{'' if count == 1 else 's'}"
    raise ValueError(f"not a length of time: {days}")


def _by(days: float, more: bool = False) -> str:
    if days <= 0:
        return length(days)
    return f"within {'another ' if more else ''}{length(days)}"


def in_a_hundred(share: float) -> str:
    """Without ever saying none or all, which would be a claim about every request."""
    if share < 0.01:
        return "fewer than 1 in 100"
    if round(100 * share) == 100:
        return "more than 99 in 100"
    return f"about {round(100 * share)} in 100"


def describe(curve: Curve, already: float | None = None) -> list[str]:
    """The usual wait, and with `already` how unusual that is and what to expect from here."""
    half, most = curve.within(0.5), curve.within(0.9)
    never = f"stay open longer than the {length(curve.longest)} covered"
    if np.isinf(half):
        lines = [f"More than half {never}."]
    elif np.isinf(most):
        lines = [f"Half are closed {_by(half)}. More than one in ten {never}."]
    else:
        lines = [f"Half are closed {_by(half)}, nine in ten {_by(most)}."]
    if already is None:
        return lines
    left = float(curve.still_open(already))
    wait = length(already)
    if left <= 0:
        return [*lines, f"None of the {curve.rows:,} requests was still open after {wait}."]
    if already > curve.longest:
        # The records end here. Those still open then may be open to this day.
        return [
            *lines,
            f"After {length(curve.longest)}, {in_a_hundred(left)} were still open. "
            f"The records go no further, so nothing is known about {wait}.",
        ]
    verdict = next(name for least, name in VERDICTS if round(left, 2) >= least)
    lines.append(f"After {wait}, {in_a_hundred(left)} are still open: {verdict}.")
    half, most = (curve.within(share, already) - already for share in (0.5, 0.9))
    if np.isinf(half):
        lines.append(f"From here, more than half {never}.")
    elif np.isinf(most):
        lines.append(f"From here, half are closed {_by(half, True)}. The rest can take far longer.")
    else:
        lines.append(
            f"From here, half are closed {_by(half, True)}, nine in ten {_by(most, True)}."
        )
    if left * curve.rows < FEW:
        lines.append(f"Fewer than {FEW} requests waited this long, so this is a rough guess.")
    return lines
