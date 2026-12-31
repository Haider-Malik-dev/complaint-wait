import json
import re
import urllib.parse

import pandas as pd
import pytest

from complaintwait import data
from complaintwait.data import COLUMNS, DataError, clean, download, fetch_month, load, month_query
from complaintwait.snapshot import seen_on

FETCHED = pd.Timestamp("2024-12-31")


def raw(*rows) -> pd.DataFrame:
    """Rows as (created, closed) or (created, closed, agency), in the city's own column names."""
    lines = []
    for number, (created, closed, *agency) in enumerate(rows):
        line = dict.fromkeys(COLUMNS, "")
        line |= {"unique_key": str(number), "created_date": created, "closed_date": closed}
        line |= {"agency": agency[0] if agency else "DOT", "complaint_type": "Street Light "}
        lines.append(line)
    return pd.DataFrame(lines, columns=COLUMNS)


def waits(table: pd.DataFrame) -> list[float]:
    return ((table["closed"] - table["created"]) / pd.Timedelta(hours=1)).tolist()


def test_a_plain_row_keeps_its_times_and_loses_odd_spelling():
    table, _ = clean(raw(("2024-03-01T10:00:00", "2024-03-02T12:00:00")), FETCHED)
    assert waits(table) == [26.0]
    assert table["type"].tolist() == ["street light"]


def test_repeated_numbers_and_impossible_waits_are_dropped_and_counted():
    rows = raw(
        ("2024-03-01T10:00:00", "2024-03-01T11:00:00"),
        ("2024-03-01T10:00:00", "2023-06-01T10:00:00"),
    )
    table, rules = clean(pd.concat([rows, rows.iloc[[0]]]), FETCHED)
    assert len(table) == 1
    assert rules["repeated request numbers, dropped"] == 1
    assert rules["closed before it was made, dropped"] == 1


def test_a_wait_across_the_autumn_clock_change_becomes_zero():
    table, _ = clean(raw(("2024-11-03T01:41:29", "2024-11-03T01:28:16")), FETCHED)
    assert waits(table) == [0.0]


def test_a_date_without_a_time_counts_as_the_end_of_that_day():
    table, rules = clean(raw(("2024-03-01T10:00:00", "2024-03-04T00:00:00")), FETCHED)
    assert table["closed"].tolist() == [pd.Timestamp("2024-03-05")]
    assert rules["closing date without a time, set to the end of that day"] == 1


def test_closed_in_the_same_second_is_kept_except_where_only_days_are_recorded():
    same = ("2024-03-01T10:00:00", "2024-03-01T10:00:00")
    table, rules = clean(raw(same, (*same, "DOB")), FETCHED)
    assert waits(table) == [0.0, 14.0]
    assert rules["closed in the second it was made, kept"] == 1


def test_missing_and_future_closing_dates_mean_still_open():
    rows = raw(("2024-03-01T10:00:00", ""), ("2024-03-01T10:00:00", "2100-01-01T00:00:00"))
    table, rules = clean(rows, FETCHED)
    assert table["closed"].isna().all()
    assert rules["still open when fetched"] == 2


def test_the_agency_that_leaves_out_closing_dates_is_dropped():
    table, _ = clean(raw(("2024-03-01T10:00:00", "", "DHS")), FETCHED)
    assert table.empty


def test_a_file_without_the_right_columns_is_refused():
    with pytest.raises(DataError, match="closed_date"):
        clean(raw(("2024-03-01T10:00:00", "")).drop(columns="closed_date"), FETCHED)


class Server:
    """Answers like the open data portal. The first `cut` full answers stop after one row."""

    def __init__(self, rows: int = 3, cut: int = 0) -> None:
        self.rows, self.cut, self.asked = rows, cut, []

    def __call__(self, url: str) -> bytes:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        self.asked.append(query)
        if query["$select"] == "count(*)":
            return f'"count"\n"{self.rows}"\n'.encode()
        month = re.search(r"\d{4}-\d{2}", query["$where"]).group()
        rows = raw(*[(f"{month}-05T10:00:00", f"{month}-06T10:00:00")] * self.rows)
        if self.cut:
            self.cut -= 1
            rows = rows.head(1)
        return rows.to_csv(index=False).encode()


def test_the_question_covers_one_month_and_the_chosen_endings():
    where = month_query("2024-12")
    assert "created_date >= '2024-12-01' and created_date < '2025-01-01'" in where
    assert where.count("unique_key like '%") == 3


def test_an_answer_cut_short_is_fetched_again(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    assert fetch_month("2024-01", Server(cut=2)).count(b"\n") == 4
    with pytest.raises(DataError, match="got 1 rows, the server has 3"):
        fetch_month("2024-01", Server(cut=9))


def test_a_last_row_cut_in_the_middle_is_noticed(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    server = Server()
    with pytest.raises(DataError, match="last row is cut off"):
        fetch_month("2024-01", lambda url: server(url)[:-4] if "count" not in url else server(url))


def test_download_keeps_finished_months_and_load_reads_them(tmp_path):
    server = Server()
    download(tmp_path, "2024-01", "2024-02", get=server)
    asked = len(server.asked)
    download(tmp_path, "2024-01", "2024-03", get=server)
    assert len(server.asked) == asked + 2
    assert not list(tmp_path.glob("*.part"))

    (tmp_path / "snapshot.json").write_text(json.dumps({"fetched": "2024-12-31"}))
    _, fetched, rules = load(tmp_path)
    assert fetched == FETCHED
    assert rules["rows"] == 9


def test_newer_months_are_not_added_to_an_old_snapshot(tmp_path, monkeypatch):
    server = Server()
    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2024-02-20"))
    download(tmp_path, "2024-01", "2024-02", get=server)
    download(tmp_path, "2024-01", "2024-02", get=server)  # goes on the same day, as before

    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2024-04-10"))
    with pytest.raises(DataError, match=r"on 2024-02-20, .* --again"):
        download(tmp_path, "2024-01", "2024-03", get=server)
    assert [path.stem for path in sorted(tmp_path.glob("*.csv"))] == ["2024-01", "2024-02"]

    asked = len(server.asked)
    for _ in range(2):  # the second time there is nothing left to do
        download(tmp_path, "2024-02", "2024-03", get=server, again=True)
    assert len(server.asked) == asked + 6
    table, fetched, _ = load(tmp_path)
    assert fetched == pd.Timestamp("2024-04-10")
    assert (seen_on(table, fetched)["created"].dt.month == 3).sum() == 3


def test_an_empty_folder_is_refused(tmp_path):
    with pytest.raises(DataError, match="no downloaded months"):
        load(tmp_path)
