from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from complaintwait.answer import Waits, describe, length
from complaintwait.curves import CurvePerGroup, kaplan_meier
from complaintwait.data import DataError
from complaintwait.evaluate import BY_DETAIL_AND_BOROUGH
from complaintwait.kinds import search

KINDS = pd.DataFrame(
    [
        ("NYPD", "noise - street/sidewalk", "loud music/party", 900),
        ("NYPD", "blocked driveway", "no access", 500),
        ("HPD", "heat/hot water", "entire building", 400),
        ("DEP", "sewer", "catch basin clogged/flooding (use comments) (sc)", 90),
        ("DOT", "sidewalk condition", "broken sidewalk", 80),
        ("DEP", "sewer maintenance", "catch basin clogged", 9),
        ("NYPD", "abandoned vehicle", "with license plate", 400),
        ("DOT", "traffic signal condition", "controller", 130),
        ("DOT", "street light condition", "street light out", 1600),
        ("DOT", "street light condition", "multiple street lights out", 40),
        ("DOT", "street condition", "pothole", 2200),
        ("HPD", "unsanitary condition", "mold", 2175),
        ("DOHMH", "mold", "public complaint - comm location", 16),
    ],
    columns=["agency", "type", "detail", "requests"],
)


@pytest.mark.parametrize(
    ("words", "types", "by_type"),
    [
        ("no heating", ["heat/hot water"], True),
        ("Blocked drain!", ["sewer", "sewer maintenance"], False),
        ("blocked driveway", ["blocked driveway"], True),
        ("drivway", ["blocked driveway"], True),
        ("street lights", ["street light condition"] * 2, True),
        ("traffic lights", ["traffic signal condition"], True),
        ("abandoned cars", ["abandoned vehicle"], True),
        ("pot holes", ["street condition"], False),
        ("mould", ["unsanitary condition", "mold"], False),
        ("moon dust", [], False),
        ("the", [], False),
        ("there is no heat", ["heat/hot water"], True),
        # Words in no name at all are left out, and so is one word too many.
        ("mold in the bathroom", ["unsanitary condition", "mold"], False),
        ("my street has a huge pothole", ["street condition"], False),
        ("car blocking my driveway", ["blocked driveway"], True),
        ("pothole on the sidewalk", [], False),  # which of the two would be a guess
        ("huge moon pothole", [], False),
    ],
)
def test_everyday_words_find_the_city_name(words, types, by_type):
    found = search(KINDS, words)
    assert (found.kinds["type"].tolist(), found.by_type) == (types, by_type)


@pytest.mark.parametrize(
    ("words", "line"),
    [
        ("bar", "noise, barking dog"),  # a short word has to be a whole one
        ("night", "street light out"),  # a corrected spelling keeps its first letter
        ("black", "blank out matrix sign"),
    ],
)
def test_a_word_inside_another_word_is_no_match(words, line):
    kinds = pd.DataFrame([("DEP", "any", line, 90)], columns=KINDS.columns)
    assert search(kinds, words).kinds.empty


@pytest.mark.parametrize(
    ("words", "name"),
    [
        ("roaches", "pests"),
        ("bed bugs", "pests"),
        ("missed garbage pickup", "missed collection, trash"),
        ("sewage backup", "sewer backup"),
        ("flooded street", "street flooding"),
        ("brown water", "dirty water"),
    ],
)
def test_more_everyday_words(words, name):
    kinds = pd.DataFrame([("DEP", "any", name, 90)], columns=KINDS.columns)
    assert len(search(kinds, words).kinds) == 1


@pytest.mark.parametrize(
    ("days", "text"),
    [
        (0, "the moment they are made"),
        (10 / 1440, "10 minutes"),
        (1 / 24, "60 minutes"),
        (0.99, "24 hours"),
        (2.0, "2 days"),
        (2.01, "3 days"),
        (1 / 1440, "1 minute"),
        (200, "7 months"),
    ],
)
def test_lengths_are_rounded_up(days, text):
    assert length(days) == text


def test_the_wait_so_far_is_put_in_words():
    curve = kaplan_meier(np.arange(1, 101), np.ones(100, bool))
    assert describe(curve) == ["Half are closed within 50 days, nine in ten within 90 days."]
    assert "about 90 in 100 are still open: a normal wait" in describe(curve, 10)[1]
    text = describe(curve, 80)
    assert "about 20 in 100 are still open: longer than usual" in text[1]
    assert text[2] == "From here, half are closed within another 10 days, " + (
        "nine in ten within another 18 days."
    )
    assert "about 5 in 100 are still open: unusual" in describe(curve, 95)[1]
    assert "rough guess" in describe(curve, 95)[-1]
    assert describe(curve, 200)[-1] == "None of the 100 requests was still open after 7 months."


def test_requests_that_are_never_closed_are_not_given_a_figure():
    curve = kaplan_meier([1, 2, 3, 9, 9, 9], [True, True, True, False, False, False])
    assert describe(curve)[0].startswith("Half are closed within 3 days. More than one in ten")
    curve = kaplan_meier([1, 9, 9, 9], [True, False, False, False])
    assert describe(curve)[0] == "More than half stay open longer than the 9 days covered."


def test_a_wait_beyond_the_records_is_not_said_to_be_over():
    curve = kaplan_meier([1, 2, 3, 9, 9, 9], [True, True, True, False, False, False])
    assert describe(curve, 9)[1].startswith("After 9 days, about 50 in 100 are still open")
    assert describe(curve, 400)[1:] == [
        "After 9 days, about 50 in 100 were still open. "
        "The records go no further, so nothing is known about 14 months."
    ]


def test_hardly_any_closed_is_not_all_still_open():
    curve = kaplan_meier([1, *[500] * 999], np.ones(1000, bool))
    assert "more than 99 in 100 are still open" in describe(curve, 3)[1]


@pytest.fixture(scope="module")
def waits(table):
    moment = pd.Timestamp("2025-06-01")
    return Waits.from_table(CurvePerGroup(BY_DETAIL_AND_BOROUGH, 20), table, moment)


def test_the_borough_is_used_when_it_has_enough_requests(waits):
    lamps = waits.find("streetlight", "queens")
    assert lamps.title() == "Street light condition (DOT) in Queens"
    assert lamps.curve.rows < waits.find("streetlight").curve.rows
    empty = waits.find("streetlight", "staten island")
    assert "too few for this borough alone" in empty.title()


def test_a_rare_type_does_not_hide_a_common_detail(waits):
    match = replace(waits, kinds=KINDS).find("mold")
    assert match.kind == {"agency": "HPD", "type": "unsanitary condition", "detail": "mold"}
    assert match.others == ["mold (DOHMH)"]


def test_words_left_out_are_named_as_they_were_written(waits):
    waits = replace(waits, kinds=KINDS)
    assert waits.find("car blocking my driveway").unused == ["car"]
    assert waits.find("noisy street upstairs").unused == ["upstairs"]
    assert waits.find("pothole").unused == []
    with pytest.raises(DataError, match="has 'pothole' and 'sidewalk' together; try one of them"):
        waits.find("pothole on the sidewalk")


def test_a_word_from_the_detail_picks_the_most_common_match(waits):
    match = waits.find("lamp")
    assert match.kind["detail"] == "lamp out"
    assert len(match.others) == 3
    with pytest.raises(DataError, match="no kind of complaint matches"):
        waits.find("moon")
