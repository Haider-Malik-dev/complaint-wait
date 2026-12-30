import numpy as np
import pandas as pd
import pytest

from complaintwait.hazard import EDGES, GridForecast, HazardModel, stretches
from complaintwait.snapshot import busy, seen_on
from tests.conftest import make_table

CUT = pd.Timestamp("2024-09-01")


def test_a_closed_request_ends_in_its_stretch_and_an_open_one_does_not():
    hour = 1 / 24
    request, stretch, closed = stretches([0.0, 0.9 * hour, 0.9 * hour], [True, True, False])
    assert stretch[request == 0].tolist() == [0]
    # 54 minutes: at once, up to 15, 30, 45 and 60 minutes. The open one has not finished the last.
    assert stretch[request == 1].tolist() == [0, 1, 2, 3, 4]
    assert stretch[request == 2].tolist() == [0, 1, 2, 3]
    assert closed[request == 1].tolist() == [False] * 4 + [True]
    assert not closed[request == 2].any()


def test_a_wait_past_the_last_edge_never_closes_inside_the_grid():
    request, _, closed = stretches([EDGES[-1] + 1], [True])
    assert len(request) == len(EDGES)
    assert not closed.any()


def test_the_grid_gives_back_a_constant_rate():
    forecast = GridForecast(np.exp(-EDGES / 10)[None, :])
    half = 10 * np.log(2)
    assert forecast.still_open(np.array([0.0, half]))[0] == pytest.approx([1.0, 0.5])
    assert forecast.within(0.5)[0] == pytest.approx(half)
    assert forecast.within(0.5, already=20)[0] == pytest.approx(20 + half)
    flat = GridForecast(np.full((1, len(EDGES)), 0.8))
    assert flat.within(0.1)[0] == 0.0
    assert flat.within(0.5)[0] == np.inf


@pytest.fixture(scope="module")
def fitted():
    table = make_table(4000)
    rows = seen_on(table, CUT)
    rows = rows.join(busy(table, rows))
    return HazardModel(trees=60, leaves=8).fit(rows), rows


def test_it_learns_that_one_borough_waits_longer(fitted):
    model, rows = fitted
    lamps = rows[rows["type"] == "street light condition"]
    middle = pd.Series(model.predict(lamps).within(0.5), index=lamps.index)
    usual = middle.groupby(lamps["borough"]).median()
    assert usual["bronx"] == pytest.approx(12 * np.log(2), rel=0.35)
    assert usual["queens"] > 1.4 * usual["bronx"]


def test_a_kind_it_has_never_seen_still_gets_an_answer(fitted):
    model, rows = fitted
    forecast = model.predict(rows.head(3).assign(type="moon dust", detail="new"), at_once=2)
    share = forecast.still_open(np.array([1.0, 30.0]))
    assert share.shape == (3, 2)
    assert (share[:, 0] >= share[:, 1]).all()
