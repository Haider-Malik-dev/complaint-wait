import json

import numpy as np
import pandas as pd
import pytest

from complaintwait import evaluate as ev
from complaintwait.curves import CurvePerGroup
from complaintwait.data import DataError
from complaintwait.hazard import HazardModel
from complaintwait.snapshot import busy, seen_on
from tests.conftest import make_table, with_another_future

FETCHED = pd.Timestamp("2026-12-30")


@pytest.fixture(scope="module")
def two_years() -> pd.DataFrame:
    return make_table(3000, start="2023-07-01", days=730, never=0.02)


def test_concordance_agrees_with_counting_every_pair():
    rng = np.random.default_rng(0)
    days = rng.integers(0, 12, 200).astype(float)
    done = rng.random(200) < 0.7
    stated = rng.integers(0, 5, 200).astype(float)
    right = pairs = 0.0
    for i in range(200):
        for j in range(200):
            if done[i] and (days[i] < days[j] or (days[i] == days[j] and not done[j])):
                pairs += 1
                right += 1.0 if stated[i] < stated[j] else 0.5 if stated[i] == stated[j] else 0.0
    assert ev.concordance(days, done, stated) == (right, pairs)


def test_concordance_within_a_kind_ignores_pairs_across_kinds():
    rows = pd.DataFrame(
        {"days": [1.0, 2.0, 10.0, 20.0], "done": True, "agency": list("aabb"), "type": "x"}
    )
    # The kinds are in the right order, and inside each kind the order is wrong.
    stated = np.array([2.0, 1.0, 20.0, 10.0])
    assert ev.concordance_within(rows, stated, ev.TYPE) == 0.0
    right, pairs = ev.concordance(rows["days"].to_numpy(), rows["done"].to_numpy(), stated)
    assert right / pairs == pytest.approx(4 / 6)


def test_a_request_is_only_scored_at_horizons_it_has_lived_through():
    moment = pd.Timestamp("2024-06-30")
    rows = pd.DataFrame(
        {
            "created": [moment - pd.Timedelta(days=100), moment - pd.Timedelta(days=10)],
            "days": [20.0, 0.5],
            "done": True,
        }
    )
    forecast = CurvePerGroup([]).fit(rows).predict(rows)
    misses = ev.squared_misses(forecast, rows, moment)
    assert np.isnan(misses[0]).sum() == 0
    # Closed after half a day, and still not used at 14 days: a slow one made then could not be.
    assert np.isnan(misses[1]).tolist() == (ev.HORIZONS > 10).tolist()


def test_a_nine_in_ten_figure_that_is_too_low_costs_more_than_one_too_high():
    loss = ev.pinball(np.array([20.0, 20.0]), np.array([10.0, 30.0]), 0.9)
    assert loss == pytest.approx([9.0, 1.0])
    assert ev.pinball(np.array([900.0]), np.array([np.inf]), 0.9) == 0.0


def test_a_request_without_a_figure_does_not_count_as_a_kept_promise():
    days, never = np.array([1.0, 5.0, 900.0]), np.array([2.0, 2.0, np.inf])
    claims = ev._claims(days, np.zeros(3), never, never)
    assert claims["closed_within_the_nine_in_ten_figure"] == 0.5
    assert claims["no_nine_in_ten_figure"] == pytest.approx(1 / 3)
    claims = ev._claims(days[2:], np.zeros(1), never[2:], never[2:])
    assert claims["closed_within_the_nine_in_ten_figure"] is None


@pytest.mark.parametrize(
    "make", [lambda: CurvePerGroup(ev.BY_DETAIL_AND_BOROUGH, 20), lambda: HazardModel(trees=3)]
)
def test_what_happens_after_the_cut_off_does_not_change_a_forecast(two_years, make):
    other = with_another_future(two_years, ev.TEST_START)
    asked = two_years[two_years["created"] >= ev.TEST_START].head(50)
    asked = asked.join(busy(two_years, asked))
    answers = []
    for table in (two_years, other):
        before = seen_on(table, ev.TEST_START)
        before = before.join(busy(table, before))
        answers.append(make().fit(before).predict(asked).still_open(ev.HORIZONS))
    np.testing.assert_array_equal(*answers)


def test_tuning_never_reads_the_test_period(two_years):
    names = ["one curve for everything", "curve per type"]
    silent = lambda text: None  # noqa: E731
    scores = ev.tune(two_years, names, silent)
    assert scores["curve per type"] < scores["one curve for everything"]
    assert scores == ev.tune(with_another_future(two_years, ev.TEST_START), names, silent)


def test_the_report_covers_every_model_and_kind(two_years, monkeypatch):
    monkeypatch.setitem(ev.CANDIDATES, ev.LEARNED, lambda: HazardModel(trees=3))
    report = ev.evaluate(two_years, FETCHED)
    assert list(report["models"]) == [*ev.REPORTED, ev.REDRAWN]
    chosen = report["models"][ev.CHOSEN]
    assert chosen["requests"] == report["requests"]["test"]
    # The invented waits do not change over time, so the claims should hold.
    assert chosen["closed_within_the_half_figure"] == pytest.approx(0.5, abs=0.06)
    assert chosen["closed_within_the_nine_in_ten_figure"] == pytest.approx(0.9, abs=0.04)
    assert chosen["concordance"] > 0.7
    assert report["models"]["one curve for everything"]["concordance"] == 0.5
    assert len(report["kinds"]) == 4
    assert report["trouble"]["closed in batches before 2025"] is None
    reliability = [
        kind["closed_within_the_nine_in_ten_figure"] for kind in report["least_reliable"]
    ]
    assert reliability == sorted(reliability)
    assert json.dumps(report, allow_nan=False)


def test_the_report_refuses_data_fetched_too_early(two_years):
    with pytest.raises(DataError, match="too early"):
        ev.evaluate(two_years, pd.Timestamp("2025-08-01"))


def test_curves_redrawn_every_month_see_only_what_was_known_then(two_years):
    rows = seen_on(two_years, FETCHED)
    rows = rows[(rows["created"] >= ev.TEST_START) & (rows["created"] < ev.TEST_END)]
    made = ev.redrawn(two_years, rows, ev.CHOSEN)
    once = ev.CANDIDATES[ev.CHOSEN]().fit(seen_on(two_years, ev.TEST_START)).predict(rows)
    january = (rows["created"].dt.month == 1).to_numpy()
    half = made.within(0.5)
    np.testing.assert_array_equal(half[january], once.within(0.5)[january])
    assert (half[~january] != once.within(0.5)[~january]).any()

    # Another story from April on changes nothing for the requests made before May.
    april = pd.Timestamp("2025-04-01")
    other = ev.redrawn(with_another_future(two_years, april), rows, ev.CHOSEN)
    early = (rows["created"] < april + pd.offsets.MonthBegin(1)).to_numpy()
    np.testing.assert_array_equal(half[early], other.within(0.5)[early])
    np.testing.assert_array_equal(
        made.still_open(ev.HORIZONS)[early], other.still_open(ev.HORIZONS)[early]
    )
    assert (half[~early] != other.within(0.5)[~early]).any()
