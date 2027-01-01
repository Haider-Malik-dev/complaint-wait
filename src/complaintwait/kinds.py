"""Find the city's name for a complaint from everyday words."""

from __future__ import annotations

import re
from difflib import get_close_matches
from typing import NamedTuple

import pandas as pd

# What people call something, and the words the city uses for it. Written by hand.
EVERYDAY = {
    "bar": "commercial",
    "bedbug": "pests",
    "bin": "trash",
    "blocked": "clogged",
    "blocking": "blocked",
    "brown": "dirty",
    "bulb": "lamp",
    "car": "vehicle",
    "cockroach": "pests",
    "collected": "collection",
    "drain": "catch basin",
    "dumped": "dumping",
    "flooded": "flooding",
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
    "noisy": "noise",
    "pavement": "sidewalk",
    "pickup": "collection",
    "roach": "pests",
    "rubbish": "trash",
    "sewage": "sewer",
    "sleeping": "encampment",
    "smell": "odor",
    "streetlight": "street light",
}
# The same for two words that mean something else together.
PHRASES = {"traffic light": "traffic signal", "bed bug": "bedbug"}
# fmt: off
IGNORED = {
    "a", "an", "and", "are", "at", "been", "broken", "for", "from", "has", "have", "i", "in", "is",
    "isn", "it", "man", "my", "no", "not", "of", "on", "or", "our", "out", "people", "person",
    "problem", "s", "t", "the", "there", "this", "to", "too", "was", "with", "woman", "working",
}
# fmt: on


class Found(NamedTuple):
    """What a search gives. `words` are the ones it looked for, as the city spells them."""

    kinds: pd.DataFrame
    by_type: bool  # the type alone has the words, so the detail is left open
    words: list[str]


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
    # A "bar" is not a barking dog, so a short word has to be a whole one.
    ends = [r"(?:e?s)?\b" if len(name) <= 3 else "" for name in names]
    return any(
        re.search(rf"\b{re.escape(name)}{end}", text) for name, end in zip(names, ends, strict=True)
    )


def spoken(words: str) -> list[str]:
    """The words that carry meaning, in lower case and without the s or es of a plural.

    A word is looked up by how it begins, so "light" also finds "lights", and not the reverse.
    """
    found = [w for w in re.findall(r"[a-z0-9]+", words.lower()) if w not in IGNORED]
    text = " ".join(re.sub(r"(?<=[cs]h)es$|(?<=[a-z]{2}[^s])s$", "", word) for word in found)
    for phrase, name in PHRASES.items():
        text = text.replace(phrase, name)
    return text.split()


def search(kinds: pd.DataFrame, words: str, enough: int = 20) -> Found:
    """The kinds whose type and detail contain every word asked for.

    If there are none, those with the most words will do: more than half of them, or exactly half
    when the city uses none of the others anywhere, as in "mold in the bathroom".

    If the type alone contains them, kinds that match only through their detail are left out. That
    needs a type with `enough` requests. The health department has a type "mold" with a few
    requests about shops, and mold at home is a common detail of another type.
    """
    asked = spoken(words)
    if not asked:
        return Found(kinds.head(0), False, [])
    text = kinds["type"] + " " + kinds["detail"]
    known = sorted(set(re.findall(r"[a-z0-9]+", " ".join(text))))
    asked = list(dict.fromkeys(_spelled(word, known) for word in _joined(asked, known)))
    count = text.map(lambda line: len(asked) - len(missing(line, asked)))
    most = count.max()
    used = sum(any(_has(line, word) for line in text) for word in asked)
    if most == 0 or 2 * most < len(asked) or (2 * most == len(asked) and most < used):
        return Found(kinds.head(0), False, asked)
    found = count == most
    by_type = found & kinds["type"].map(lambda line: len(asked) - len(missing(line, asked)) == most)
    if kinds.loc[by_type, "requests"].sum() >= enough:
        return Found(kinds[by_type], True, asked)
    return Found(kinds[found], bool(by_type[found].all()), asked)


def no_match(kinds: pd.DataFrame, words: str) -> str:
    """What to try instead, for words that `search` finds nothing for."""
    text = kinds["type"] + " " + kinds["detail"]
    used = [w for w in search(kinds, words).words if any(_has(line, w) for line in text)]
    if len(used) < 2:
        return f"no kind of complaint matches {words!r}; try fewer or other words"
    return f"no kind of complaint has {' and '.join(map(repr, used))} together; try one of them"


def missing(line: str, words: list[str]) -> list[str]:
    """The words that are not in a kind's type and detail."""
    return [word for word in words if not _has(line, word)]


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
    # Hardly anyone gets the first letter wrong, and "night" is not a misspelled "light".
    near = [name for name in known if name[0] == word[0]]
    return next(iter(get_close_matches(word, near, n=1, cutoff=0.82)), word)
