"""Find the city's name for a complaint from everyday words."""

from __future__ import annotations

import re
from difflib import get_close_matches

import pandas as pd

# What people call something, and the words the city uses for it. Written by hand.
EVERYDAY = {
    "bin": "trash",
    "blocked": "clogged",
    "bulb": "lamp",
    "car": "vehicle",
    "cockroach": "pests",
    "drain": "catch basin",
    "garbage": "trash",
    "gutter": "catch basin",
    "heating": "heat",
    "homeless": "encampment",
    "leaking": "leak",
    "lift": "elevator",
    "mice": "mouse",
    "mould": "mold",
    "neighbour": "residential",
    "neighbor": "residential",
    "pavement": "sidewalk",
    "rubbish": "trash",
    "smell": "odor",
    "streetlight": "street light",
}
# The same for two words that mean something else together.
PHRASES = {"traffic light": "traffic signal"}
# fmt: off
IGNORED = {
    "a", "an", "and", "at", "broken", "in", "is", "my", "no", "not", "of", "on", "or", "out",
    "people", "person", "problem", "the", "with", "working",
}
# fmt: on


def kinds_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every agency, type and detail with the number of requests, most common first."""
    return (
        rows.groupby(["agency", "type", "detail"])
        .size()
        .rename("requests")
        .reset_index()
        .sort_values("requests", ascending=False, kind="stable", ignore_index=True)
    )


def _has(text: str, word: str) -> bool:
    """Whether some word in the text begins with `word`, or with the city's word for it."""
    names = [word, EVERYDAY[word]] if word in EVERYDAY else [word]
    return any(re.search(rf"\b{re.escape(name)}", text) for name in names)


def spoken(words: str) -> list[str]:
    """The words that carry meaning, in lower case and without the s of a plural.

    A word is looked up by how it begins, so "light" also finds "lights", and not the reverse.
    """
    found = [w for w in re.findall(r"[a-z0-9]+", words.lower()) if w not in IGNORED]
    text = " ".join(re.sub(r"(?<=[a-z]{2}[^s])s$", "", word) for word in found)
    for phrase, name in PHRASES.items():
        text = text.replace(phrase, name)
    return text.split()


def search(kinds: pd.DataFrame, words: str, enough: int = 20) -> tuple[pd.DataFrame, bool]:
    """The kinds whose type and detail contain every word asked for, and whether the type alone
    does. If it does, kinds that match only through their detail are left out.

    That needs a type with `enough` requests. The health department has a type "mold" with a few
    requests about shops, and mold at home is a common detail of another type.
    """
    asked = spoken(words)
    if not asked:
        return kinds.head(0), False
    text = kinds["type"] + " " + kinds["detail"]
    known = sorted(set(re.findall(r"[a-z0-9]+", " ".join(text))))
    asked = [_spelled(word, known) for word in _joined(asked, known)]
    by_type = kinds["type"].map(lambda line: all(_has(line, w) for w in asked))
    if kinds.loc[by_type, "requests"].sum() >= enough:
        return kinds[by_type], True
    found = text.map(lambda line: all(_has(line, w) for w in asked))
    return kinds[found], bool(found.any() and by_type[found].all())


def _joined(asked: list[str], known: list[str]) -> list[str]:
    """Two words in a row become one where the city writes them as one, as in "pot hole"."""
    out: list[str] = []
    for word in asked:
        if out and out[-1] + word in known:
            out[-1] += word
        else:
            out.append(word)
    return out


def _spelled(word: str, known: list[str]) -> str:
    """The word itself if the city uses it, otherwise the closest one it does use."""
    if word in EVERYDAY or any(name.startswith(word) for name in known):
        return word
    return next(iter(get_close_matches(word, known, n=1, cutoff=0.8)), word)
