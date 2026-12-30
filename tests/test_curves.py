import numpy as np
import pandas as pd
import pytest

from complaintwait.curves import CurvePerGroup, kaplan_meier


def test_a_worked_example():
    # Closed after 1, 2 and 4 days. Two more were still open after 2 and 3 days.
    curve = kaplan_meier([1, 2, 2, 3, 4], [True, True, False, False, True])
    assert curve.days.tolist() == [1, 2, 4]
    np.testing.assert_allclose(curve.open, [0.8, 0.6, 0.0], atol=1e-12)
    assert curve.still_open(0.5) == 1.0
    assert curve.still_open(2) == pytest.approx(0.6)
    assert curve.within(0.2) == 1
    assert curve.within(0.5) == 4


def test_without_open_requests_it_is_the_plain_share():
    days = np.random.default_rng(0).exponential(5, 400)
    curve = kaplan_meier(days, np.ones(400, bool))
    assert curve.still_open(3.0) == pytest.approx((days > 3).mean())
    assert curve.within(0.5) == pytest.approx(np.median(days), rel=0.02)


def test_open_requests_correct_the_bias_of_closed_ones_only():
    rng = np.random.default_rng(1)
    real, so_far = rng.exponential(10, 20000), rng.uniform(0, 20, 20000)
    done = real <= so_far
    curve = kaplan_meier(np.minimum(real, so_far), done)
    truth = 10 * np.log(2)
    assert curve.within(0.5) == pytest.approx(truth, rel=0.05)
    assert np.median(real[done]) < 0.6 * truth


def test_after_waiting_only_the_ones_still_open_count():
    curve = kaplan_meier(np.arange(1, 11), np.ones(10, bool))
    assert curve.within(0.5) == 5
    assert curve.within(0.5, already=6) == 8
    assert curve.within(0.9, already=10) == np.inf


def test_a_share_that_is_never_reached_is_infinite():
    curve = kaplan_meier([1, 5, 5, 5], [True, False, False, False])
    assert curve.within(0.25) == 1
    assert curve.within(0.5) == np.inf


def test_a_rare_kind_uses_the_next_wider_group():
    rows = pd.DataFrame(
        {
            "agency": ["DOT"] * 60 + ["HPD"],
            "type": ["pothole"] * 50 + ["bridge"] * 10 + ["heat"],
            "days": [1.0] * 50 + [9.0] * 10 + [2.0],
            "done": True,
        }
    )
    curves = CurvePerGroup([["agency", "type"], ["agency"]], at_least=20).fit(rows)
    assert curves.find({"agency": "DOT", "type": "pothole"})[1] == ["agency", "type"]
    assert curves.find({"agency": "DOT", "type": "bridge"})[1] == ["agency"]
    curve, level = curves.find({"agency": "HPD", "type": "heat"})
    assert (curve.rows, level) == (61, [])
    forecast = curves.predict(rows)
    assert forecast.within(0.5).tolist() == [1.0] * 50 + [1.0] * 10 + [1.0]
    assert forecast.within(0.9).tolist() == [1.0] * 50 + [9.0] * 11
    assert forecast.still_open(np.array([0.5, 1.0])).shape == (61, 2)


def test_no_groups_means_one_curve_for_everything(table):
    rows = table.assign(days=1.0, done=True)
    assert set(CurvePerGroup([]).fit(rows).predict(rows).within(0.5)) == {1.0}
