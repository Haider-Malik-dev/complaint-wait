"""How long New York's 311 complaints take to be closed, and how unusual a wait is."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import typer

from complaintwait import data
from complaintwait.answer import Waits, describe
from complaintwait.kinds import no_match, search

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DataPath = Annotated[
    Path, typer.Option("--data", help="Folder written by `complaintwait download`")
]
ModelPath = Annotated[Path, typer.Option("--model", help="File written by `complaintwait train`")]
DEFAULT_DATA = Path("data")
DEFAULT_MODEL = Path("models/waits.joblib")
BOROUGHS = ("bronx", "brooklyn", "manhattan", "queens", "staten island")


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _load(folder: Path) -> tuple[pd.DataFrame, pd.Timestamp, dict[str, int]]:
    try:
        return data.load(folder)
    except data.DataError as error:
        raise _fail(f"{error}. Run `complaintwait download` first.") from error


def _waits(model: Path) -> Waits:
    if not model.exists():
        raise _fail(f"{model} not found. Run `complaintwait train` first.")
    try:
        # joblib files run code when loaded. Only open models you trained yourself.
        waits = joblib.load(model)
    except Exception as error:  # a file that is cut short or not a model can raise anything
        raise _fail(f"{model} is not a readable model. Run `complaintwait train` again.") from error
    if not isinstance(waits, Waits):
        raise _fail(f"{model} holds something else than waits. Run `complaintwait train` again.")
    return waits


def _writable(path: Path) -> None:
    """Try the file a command will write before the minutes it takes to fill it."""
    new = not path.exists()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.open("ab").close()
    except OSError as error:
        raise _fail(f"cannot write {path}: {error.strerror}") from error
    if new:
        path.unlink()


def _write(report: dict, out: Path) -> None:
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"saved {out}")


@app.command()
def download(
    folder: DataPath = DEFAULT_DATA,
    first: Annotated[str, typer.Option(help="First month")] = data.FIRST_MONTH,
    last: Annotated[str, typer.Option(help="Last month")] = data.LAST_MONTH,
    again: Annotated[
        bool, typer.Option("--again", help="Replace the months fetched on an earlier day")
    ] = False,
) -> None:
    """Fetch about 3% of all requests, month by month. Months already there are kept."""
    try:
        data.download(folder, first, last, say=typer.echo, again=again)
    except data.StaleError as error:
        raise _fail(str(error)) from error
    except data.DataError as error:
        raise _fail(f"{error}. Run the command again to go on from there.") from error


@app.command()
def clean(folder: DataPath = DEFAULT_DATA) -> None:
    """Show how many rows each cleaning rule touched."""
    for rule, rows in _load(folder)[2].items():
        typer.echo(f"{rows:>8,}  {rule}")


@app.command()
def tune(
    folder: DataPath = DEFAULT_DATA,
    only: Annotated[list[str] | None, typer.Option(help="Score only this candidate")] = None,
    out: Path = Path("reports/tuning.json"),
) -> None:
    """Score the candidates on requests made in the second half of 2024."""
    from complaintwait import evaluate as ev  # here and below: slow to load, not needed to check

    if unknown := set(only or []) - set(ev.CANDIDATES):
        raise _fail(f"unknown candidate {', '.join(unknown)}; known: {', '.join(ev.CANDIDATES)}")
    _writable(out)
    table, _, _ = _load(folder)
    known = json.loads(out.read_text(encoding="utf-8")) if only and out.exists() else {}
    _write(known | ev.tune(table, only or list(ev.CANDIDATES), typer.echo), out)


@app.command()
def evaluate(folder: DataPath = DEFAULT_DATA, out: Path = Path("reports/scores.json")) -> None:
    """Score the models on requests made from January to June 2025."""
    from complaintwait import evaluate as ev

    _writable(out)
    table, fetched, rules = _load(folder)
    try:
        report = {"cleaning": rules} | ev.evaluate(table, fetched)
    except data.DataError as error:
        raise _fail(str(error)) from error
    shown = {
        "brier": "brier",
        "closed_within_the_half_figure": "in half",
        "closed_within_the_nine_in_ten_figure": "in 90%",
        "median_error_days": "median error",
        "pinball_nine_in_ten_days": "pinball 90%",
        "concordance": "concordance",
        "concordance_same_type": "same type",
    }
    scores = pd.DataFrame(report["models"]).T[list(shown)].astype(float).rename(columns=shown)
    typer.echo(scores.round(4).to_string())
    for name, gain in report["brier_gains_95pct"].items():
        typer.echo(
            f"Brier score lower by {gain['lower_by']:.4f} "
            f"({gain['low']:.4f} to {gain['high']:.4f}): {name}"
        )
    _write(report, out)


@app.command()
def figure(
    scores: Path = Path("reports/scores.json"), out: Path = Path("reports/stated_and_real.png")
) -> None:
    """Draw stated against real waits. Needs matplotlib, see the README."""
    from complaintwait.figure import draw

    if not scores.exists():
        raise _fail(f"{scores} not found. Run `complaintwait evaluate` first.")
    kinds = json.loads(scores.read_text(encoding="utf-8"))["kinds"]
    typer.echo(f"saved {draw(kinds, out)}")


@app.command()
def train(folder: DataPath = DEFAULT_DATA, out: Path = DEFAULT_MODEL) -> None:
    """Draw the curves from every request there is, followed until the day of the download."""
    from complaintwait import evaluate as ev

    table, fetched, _ = _load(folder)
    waits = Waits.from_table(ev.CANDIDATES[ev.CHOSEN](), table, fetched)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Renamed only once it is complete, so stopping here leaves the model of last time.
    partial = out.with_name(out.name + ".part")
    joblib.dump(waits, partial, compress=3)
    partial.replace(out)
    typer.echo(f"saved {out}, from requests made {waits.first} to {waits.last}")


@app.command()
def kinds(
    words: Annotated[str, typer.Argument(help="Everyday words, such as: blocked drain")],
    model: ModelPath = DEFAULT_MODEL,
    top: Annotated[int, typer.Option(min=1)] = 15,
) -> None:
    """List the city's own names for a complaint, most common first."""
    known = _waits(model).kinds
    found = search(known, words).kinds
    if found.empty:
        raise _fail(no_match(known, words))
    for row in found.head(top).itertuples():
        typer.echo(f"{row.requests:>7,}  {row.agency:<6} {row.type}: {row.detail or 'no detail'}")


@app.command()
def check(
    words: Annotated[str, typer.Argument(help="What was reported, such as: street light")],
    open_days: Annotated[
        float | None, typer.Option(min=0, help="Days it has been open so far")
    ] = None,
    borough: Annotated[str | None, typer.Option(help=", ".join(BOROUGHS))] = None,
    model: ModelPath = DEFAULT_MODEL,
) -> None:
    """Say how long a complaint like this usually takes, and whether the wait is unusual."""
    if borough and borough.lower() not in BOROUGHS:
        raise _fail(f"unknown borough {borough}; choose from {', '.join(BOROUGHS)}")
    waits = _waits(model)
    try:
        match = waits.find(words, borough.lower() if borough else None)
    except data.DataError as error:
        raise _fail(str(error)) from error
    if match.unused:
        typer.echo(f"No kind of complaint has all your words. Left out: {', '.join(match.unused)}.")
    typer.echo(f"{match.title()}. {match.curve.rows:,} requests, {waits.first} to {waits.last}.")
    for line in describe(match.curve, open_days):
        typer.echo(line)
    if match.in_batches:
        typer.echo("These are closed in batches, so the wait depends on when the next one comes.")
    typer.echo("Closed means the city closed the ticket. It does not mean the problem was fixed.")
    if match.others:
        typer.echo(f"Not what you meant? Also matching: {', '.join(match.others)}.")


if __name__ == "__main__":
    app()
