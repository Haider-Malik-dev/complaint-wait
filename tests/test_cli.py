import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from typer.testing import CliRunner

from complaintwait import evaluate as ev
from complaintwait.cli import app
from complaintwait.data import COLUMNS
from complaintwait.hazard import HazardModel
from tests.conftest import make_table

run = CliRunner().invoke


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Invented requests in the city's own column names, one file per month."""
    table = make_table(1500, start="2023-07-01", days=730, never=0.02)
    raw = pd.DataFrame(
        {
            "unique_key": range(len(table)),
            "created_date": table["created"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "closed_date": table["closed"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "agency": table["agency"],
            "complaint_type": table["type"].str.title(),
            "descriptor": table["detail"],
            "location_type": table["place"],
            "incident_zip": "",
            "borough": table["borough"].str.upper(),
            "status": "Closed",
            "open_data_channel_type": table["channel"],
        }
    )[COLUMNS]
    path = tmp_path_factory.mktemp("data")
    for month, part in raw.groupby(raw["created_date"].str[:7]):
        part.to_csv(path / f"{month}.csv", index=False)
    (path / "snapshot.json").write_text(json.dumps({"fetched": "2026-12-30"}))
    return path


@pytest.fixture(scope="module")
def model(folder):
    out = folder / "waits.joblib"
    result = run(app, ["train", "--data", str(folder), "--out", str(out)])
    assert "July 2023 to June 2025" in result.output
    return out


def test_check_answers_in_plain_words(model):
    args = ["check", "street light", "--open-days", "9", "--borough", "Queens"]
    result = run(app, [*args, "--model", str(model)])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("Street light condition (DOT) in Queens.")
    assert "After 9 days, about" in result.output
    assert "does not mean the problem was fixed" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["moon"], "no kind of complaint matches"),
        (["heat", "--borough", "boston"], "unknown borough"),
    ],
)
def test_check_refuses_what_it_does_not_know(model, args, message):
    result = run(app, ["check", *args, "--model", str(model)])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("command", ["check", "kinds"])
@pytest.mark.parametrize("content", ["cut short", b"", b"not a model", "something else"])
def test_a_model_file_that_cannot_be_used_is_named(model, tmp_path, command, content):
    path = tmp_path / "waits.joblib"
    if content == "cut short":
        path.write_bytes(model.read_bytes()[:3000])
    elif content == "something else":
        joblib.dump({"agency": "DOT"}, path)
    else:
        path.write_bytes(content)
    result = run(app, [command, "heating", "--model", str(path)])
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{path} ")
    assert "complaintwait train" in result.stderr


def test_training_that_is_stopped_keeps_the_old_model(folder, tmp_path, monkeypatch):
    path = tmp_path / "waits.joblib"
    path.write_bytes(b"the old model")

    def stopped(waits, target, **options):
        Path(target).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr("complaintwait.cli.joblib.dump", stopped)
    run(app, ["train", "--data", str(folder), "--out", str(path)])
    assert path.read_bytes() == b"the old model"


def test_kinds_lists_the_names_the_city_uses(model):
    result = run(app, ["kinds", "heating", "--model", str(model)])
    assert "HPD    heat/hot water: lamp out" in result.output


def test_missing_files_say_which_command_to_run(tmp_path):
    assert "complaintwait download" in run(app, ["train", "--data", str(tmp_path)]).output
    assert "complaintwait train" in run(app, ["check", "x", "--model", str(tmp_path / "m")]).output


def test_tuning_can_be_done_in_parts(folder, tmp_path):
    out = tmp_path / "tuning.json"
    for name in ("curve per type", "one curve for everything"):
        args = ["tune", "--data", str(folder), "--only", name, "--out", str(out)]
        assert run(app, args).exit_code == 0
    assert list(json.loads(out.read_text())) == ["curve per type", "one curve for everything"]
    assert "unknown candidate" in run(app, ["tune", "--data", str(folder), "--only", "x"]).output


@pytest.mark.parametrize("command", ["tune", "evaluate"])
def test_a_report_that_cannot_be_written_is_noticed_first(command, folder, tmp_path, monkeypatch):
    def too_late(*args):
        raise AssertionError("minutes of fitting would be lost")

    monkeypatch.setattr(ev, command, too_late)
    taken = tmp_path / "scores.json"
    taken.mkdir()
    result = run(app, [command, "--data", str(folder), "--out", str(taken)])
    assert result.exit_code == 2, result.output
    assert f"cannot write {taken}: " in result.stderr


def test_evaluate_writes_the_report(folder, tmp_path, monkeypatch):
    monkeypatch.setitem(ev.CANDIDATES, ev.LEARNED, lambda: HazardModel(trees=5))
    out = tmp_path / "scores.json"
    result = run(app, ["evaluate", "--data", str(folder), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "Brier score lower by" in result.output
    assert json.loads(out.read_text())["cleaning"]["rows"] == 1500

    pytest.importorskip("matplotlib")
    picture = tmp_path / "waits.png"
    result = run(app, ["figure", "--scores", str(out), "--out", str(picture)])
    assert result.exit_code == 0, result.output
    assert picture.read_bytes().startswith(b"\x89PNG")


def test_help_shows_every_word():
    # Typer reads square brackets in a help text as markup and drops them.
    for command in app.registered_commands:
        assert "[" not in command.callback.__doc__
