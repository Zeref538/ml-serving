import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "offline")]
import app as A  # noqa: E402
import check_live  # noqa: E402
import drift as D  # noqa: E402
import features as F  # noqa: E402
import fetch_models  # noqa: E402
import margins  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402

client = TestClient(A.app)
RAW = score.load()


def window(city="manila", hours=72):
    w = RAW[RAW["city"] == city].tail(hours)
    return w[["time", *D.RAW]].astype({"time": str}).to_dict("records")


def week(end=None):
    end = end or RAW["time"].max()
    return RAW[(RAW["time"] <= end) & (RAW["time"] > end - pd.Timedelta(days=9))]


def live(city="manila", hours=120, ahead=48):
    """What fetch_recent hands back: hourly rows ending `ahead` hours from now."""
    now = pd.Timestamp(dt.datetime.now(A.PH).replace(tzinfo=None)).floor("h")
    d = RAW[RAW["city"] == city].tail(hours).copy()
    d["time"] = pd.date_range(end=now + pd.Timedelta(hours=ahead), periods=hours, freq="h")
    return d


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """No test may touch the network, and none may reuse another's cache."""
    def offline(*a, **k):
        raise requests.ConnectionError("no network in tests")
    monkeypatch.setattr(requests, "get", offline)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    A.cached_forecast.cache_clear()
    A.cached_drift.cache_clear()


def test_predict_matches_the_offline_table():
    r = client.post("/predict", json={"city": "manila", "readings": window()})
    assert r.status_code == 200
    row = F.make_features(RAW[RAW["city"] == "manila"]).tail(1)
    for f in r.json()["forecast"]:
        want = [float(v[0]) for v in M.predict(row, f["hours_ahead"])]
        assert [f["pm2_5"], f["low"], f["high"]] == pytest.approx(want, abs=0.051)
        assert f["low"] <= f["pm2_5"] <= f["high"]


def test_model_beats_naive_on_the_holdout():
    for r in score.holdout(RAW):
        assert r["model_mae"] < r["naive_mae"], r
        assert 78 <= r["band_hit_pct"] <= 83, r


def test_margins_belong_to_the_loaded_models():
    # 0.01, because sin() differs in the 16th decimal between Windows and Linux and moves the 24 hour one by 0.009
    assert M.MARGINS == pytest.approx(margins.fit(RAW), abs=0.01)


def test_readings_in_any_order_and_timezone_give_the_same_answer():
    rows = window()
    utc = [{**r, "time": (dt.datetime.fromisoformat(r["time"]) - dt.timedelta(hours=8)).isoformat() + "Z"} for r in rows]
    answers = [client.post("/predict", json={"city": "manila", "readings": x}).json() for x in (rows, rows[::-1], utc)]
    assert answers[0] == answers[1] == answers[2]


@pytest.mark.parametrize("change, status", [
    ({"city": "atlantis"}, 422),
    ({"readings": window(hours=48)}, 422),
    ({"readings": window() * 4}, 422),
    ({"readings": [{**r, "pm2_5": -1} for r in window()]}, 422),
    ({"readings": [{**r, "surprise": 1} for r in window()]}, 422),
    ({"readings": [{**window()[0], "time": "2020-01-01T00:00"}, *window()]}, 422),
    ({"readings": [{"time": r["time"], "pm2_5": r["pm2_5"]} for r in window()]}, 200),
])
def test_input_limits(change, status):
    assert client.post("/predict", json={"city": "manila", "readings": window(), **change}).status_code == status


def test_body_size_limits():
    assert client.post("/predict", content=b"x" * (A.MAX_BODY + 1)).status_code == 413
    assert client.post("/predict", content=iter([b"{}"])).status_code == 411  # chunked, so no length


def test_forecast_ignores_rows_from_the_future(monkeypatch):
    now = pd.Timestamp(dt.datetime.now(A.PH).replace(tzinfo=None)).floor("h")
    d = live()
    monkeypatch.setattr(F, "fetch_recent", lambda city, past_days: d)
    r = client.get("/forecast/manila").json()
    assert r["now"]["time"] == f"{now:%Y-%m-%dT%H:%M}"
    assert [f["hours_ahead"] for f in r["forecast"]] == F.HORIZONS


@pytest.mark.parametrize("path", ["/forecast/manila", "/drift"])
def test_source_down_is_a_503_and_is_not_cached(path, monkeypatch):
    assert client.get(path).status_code == 503
    monkeypatch.setattr(F, "fetch_recent", lambda city, past_days: week().assign(pm2_5=np.nan))
    assert client.get(path).status_code == 503
    monkeypatch.setattr(F, "fetch_recent", lambda city, past_days: live(city["id"], 216, 0))
    assert client.get(path).status_code == 200


def saved(hours_old, **change):
    """Hangin's published file, as the backup reads it."""
    made = pd.Timestamp(dt.datetime.now(A.PH).replace(tzinfo=None)).floor("h") - pd.Timedelta(hours=hours_old)
    level = {"pm2_5": 9.0, "aqi": 50, "category": "Good", "advice": "Fine."}
    city = {"id": "manila", "now": {"time": f"{made:%Y-%m-%dT%H:%M}", **level},
            "forecast": [{"horizon_h": h, "low": 8.0, "high": 10.0, **level} for h in F.HORIZONS], **change}

    class Reply:
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"cities": [{"id": "cebu"}, city]})
    return lambda url, **k: Reply() if url == A.SAVED else (_ for _ in ()).throw(requests.HTTPError("429"))


@pytest.mark.parametrize("hours_old, left", [(0, [1, 6, 12, 24]), (1, [6, 12, 24]), (7, [12, 24])])
def test_source_down_falls_back_to_the_saved_forecast(hours_old, left, monkeypatch, capsys):
    monkeypatch.setattr(requests, "get", saved(hours_old))
    r = client.get("/forecast/manila")
    assert r.status_code == 200 and r.json()["live"] is False and r.json()["model"] is None
    assert [f["hours_ahead"] for f in r.json()["forecast"]] == left
    made = pd.Timestamp(r.json()["now"]["time"])
    assert [pd.Timestamp(f["time"]) - made for f in r.json()["forecast"]] == [pd.Timedelta(hours=h) for h in left]
    assert "429" in capsys.readouterr().out  # the log says why


@pytest.mark.parametrize("bad", [saved(13), saved(-3), saved(0, forecast=None), saved(0, now={}), saved(0, id="davao")])
def test_an_old_or_broken_saved_forecast_is_a_503(bad, monkeypatch):
    monkeypatch.setattr(requests, "get", bad)
    assert client.get("/forecast/manila").status_code == 503


def test_saved_and_live_answers_have_the_same_fields(monkeypatch):
    monkeypatch.setattr(requests, "get", saved(0))
    backup = client.get("/forecast/manila").json()
    A.cached_forecast.cache_clear()
    monkeypatch.setattr(F, "fetch_recent", lambda city, past_days: live(ahead=0))
    fresh = client.get("/forecast/manila").json()
    assert fresh["live"] is True and fresh.keys() == backup.keys()
    assert fresh["now"].keys() == backup["now"].keys() and fresh["forecast"][0].keys() == backup["forecast"][0].keys()


def test_plain_pages():
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/cities").json()) == 29
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"


def test_drift_quiet_on_a_clean_week_and_json_safe():
    r = D.drift(week())
    assert r["status"] == "ok", r["reasons"]
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("name", score.FAULTS)
def test_drift_catches(name):
    r = D.drift(score.FAULTS[name](week()))
    assert r["status"] == "drift"
    json.dumps(r, allow_nan=False)


def test_psi_known_value():
    ref = {"edges": [0.5], "share": [0.5, 0.5]}
    assert D.psi(np.array([0, 1] * 50), ref) == 0
    assert D.psi(np.array([0] * 90 + [1] * 10), ref) == pytest.approx(0.4 * np.log(1.8) - 0.4 * np.log(0.2))


def test_fetch_refuses_a_changed_file(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.pkl").write_bytes(b"not the model")
    lock = tmp_path / "models.lock"
    lock.write_text((tmp_path / "src").as_uri() + "\n" + "0" * 64 + "  a.pkl\n")
    with pytest.raises(SystemExit):
        fetch_models.main(tmp_path / "models", lock)
    assert not (tmp_path / "models" / "a.pkl").exists()


@pytest.mark.parametrize("health, drift, exit_code", [
    ((0, None), None, 1),
    ((200, {"model": "x"}), (503, None), 0),
    ((200, {"model": "x"}), (500, None), 1),
    ((200, {"model": "x"}), (200, {"status": "ok", "errors": [], "reasons": []}), 0),
    ((200, {"model": "x"}), (200, {"status": "drift", "errors": [], "reasons": ["r"]}), 1),
])
def test_daily_check_only_fails_on_real_problems(health, drift, exit_code, monkeypatch):
    monkeypatch.setattr(check_live, "get", lambda url, **k: health if url.endswith("/health") else drift)
    assert check_live.main("http://x") == exit_code


@pytest.mark.parametrize("field, value", [
    ("pm2_5", "NaN"), ("pm10", "Infinity"), ("pm2_5", "1e999"),
    ("time", '"9999-12-31T23:00:00-12:00"'), ("time", '"0001-01-01T00:00:00+14:00"'),
    ("time", '"2099-01-01T00:00"'), ("time", '"1900-01-01T00:00"'),
])
def test_impossible_values_are_a_422(field, value):
    rows = window()
    rows[0] = {**rows[0], field: "HERE"}
    body = json.dumps({"city": "manila", "readings": rows}).replace('"HERE"', value)
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("bad", [
    lambda d: d.drop(columns="pm2_5"),
    lambda d: d.assign(pm2_5="abc"),
    lambda d: d.assign(pm2_5=-999.0),
    lambda d: d.assign(pm2_5=1e9),
    lambda d: d.assign(time=d["time"] - pd.Timedelta(hours=4)),  # stale
    lambda d: d.tail(1),
])
def test_useless_readings_from_the_source_are_a_503(bad, monkeypatch):
    monkeypatch.setattr(F, "fetch_recent", lambda city, past_days: bad(live(ahead=0)))
    assert client.get("/forecast/manila").status_code == 503


def test_an_answer_without_readings_is_a_503(monkeypatch):
    class Reply:
        status_code = 200
        raise_for_status = staticmethod(lambda: None)

        def json(self):
            return {"error": True}
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply())
    assert client.get("/forecast/manila").status_code == 503


@pytest.mark.parametrize("rows, status", [
    ([window()[-1]] * 49, 422),  # one hour, 49 times
    (window(hours=196)[::4], 422),  # every fourth hour
    (window(hours=120)[:60] + window(hours=120)[72:90:3] + window(hours=120)[90:], 422),  # 36 of the last 49
    (window(hours=120)[:60] + window(hours=120)[71:89:3] + window(hours=120)[89:], 200),  # 37
    (window(hours=49)[:12] + window(hours=49)[13:] + window(hours=60)[:1], 200),  # one hour missed
])
def test_predict_needs_the_hours_the_lags_look_at(rows, status):
    assert client.post("/predict", json={"city": "manila", "readings": rows}).status_code == status


def test_forecast_times_and_each_city_reads_its_own_data(monkeypatch):
    monkeypatch.setattr(F, "fetch_recent", lambda city, past_days: live(city["id"], ahead=0))
    for city in ("manila", "cebu"):
        r = client.get(f"/forecast/{city}").json()
        assert r["now"]["pm2_5"] == round(float(live(city)["pm2_5"].iloc[-1]), 1)
        now = pd.Timestamp(r["now"]["time"])
        assert [pd.Timestamp(f["time"]) - now for f in r["forecast"]] == [pd.Timedelta(hours=h) for h in F.HORIZONS]


@pytest.mark.parametrize("path, seconds", [("/forecast/manila", 600), ("/drift", 3600)])
def test_cached_answers_expire(path, seconds, monkeypatch):
    asked = []

    def source(city, past_days):
        asked.append(city["id"])
        return live(city["id"], 216, 0)
    monkeypatch.setattr(F, "fetch_recent", source)
    clock = [1000 * seconds]
    monkeypatch.setattr(A.time, "time", lambda: clock[0])
    client.get(path)
    first = len(asked)
    clock[0] += seconds - 1
    client.get(path)
    assert len(asked) == first
    clock[0] += 1
    assert client.get(path).status_code == 200
    assert len(asked) == 2 * first
