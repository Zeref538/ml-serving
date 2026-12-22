"""Score the served model on hours it has never seen, and prove serving changes nothing.

Training stopped 2026-10-27 and the ship/keep decision used data to 2026-11-26,
so everything after that is untouched. holdout.csv holds the readings
(Open-Meteo, CC BY 4.0), with earlier rows only to fill the lags.

    python offline/score.py
"""
import concurrent.futures as cf
import json
import pathlib
import random
import statistics
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import drift as D  # noqa: E402
import features as F  # noqa: E402
import model as M  # noqa: E402


def load():
    return pd.read_csv(HERE / "offline" / "holdout.csv", parse_dates=["time"])


def holdout(raw):
    out = []
    for h in F.HORIZONS:
        f = F.make_features(raw, horizon=h).dropna(subset=["target", "pm2_5"])
        f = f[f["time"] >= pd.Timestamp(M.META["data_end"]) + pd.Timedelta(days=1)]
        mid, low, high = M.predict(f, h)
        y, now = f["target"].to_numpy(), f["pm2_5"].to_numpy()
        out.append({"hours_ahead": h, "n": len(f), "model_mae": round(float(np.abs(mid - y).mean()), 3),
                    "naive_mae": round(float(np.abs(now - y).mean()), 3),
                    "band_hit_pct": round(100 * float(((y >= low) & (y <= high)).mean()), 1),
                    "band_width": round(float((high - low).mean()), 2)})
    return out


def served_vs_offline(raw, post, n=200):
    """Send n random 72-hour windows through /predict and compare with the batch table."""
    batch = F.make_features(raw)
    batch = batch[batch["time"] >= pd.Timestamp(M.META["data_end"]) + pd.Timedelta(days=1)]
    picked = batch.iloc[random.Random(0).sample(range(len(batch)), n)]
    want = {h: M.predict(picked, h) for h in F.HORIZONS}
    worst, ms = 0.0, []
    for i, (city, t) in enumerate(zip(picked["city"], picked["time"])):
        w = raw[(raw["city"] == city) & (raw["time"] <= t) & (raw["time"] > t - pd.Timedelta(hours=72))]
        rows = w[["time", *D.RAW]].astype({"time": str}).to_dict("records")
        start = time.perf_counter()
        r = post({"city": city, "readings": rows})
        ms.append(1000 * (time.perf_counter() - start))
        assert r.status_code == 200, r.text
        for f in r.json()["forecast"]:
            for k, v in zip(("pm2_5", "low", "high"), want[f["hours_ahead"]]):
                worst = max(worst, abs(f[k] - float(v[i])))
    return {"n": n, "values_compared": n * 12, "largest_gap": round(worst, 3),
            "p50_ms": round(statistics.median(ms), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}


def swapped(d):
    return d.assign(temperature_2m=d["relative_humidity_2m"], relative_humidity_2m=d["temperature_2m"])


# The last four were written after the rules were fixed, so they test the rules fairly.
FAULTS = {
    "PM2.5 sensor stuck on one value": lambda d: d.assign(pm2_5=12.0),
    "PM2.5 sent ten times too high": lambda d: d.assign(pm2_5=d["pm2_5"] * 10),
    "PM2.5 replaced by noise": lambda d: d.assign(
        pm2_5=np.random.default_rng(0).permutation(d["pm2_5"].to_numpy())),
    "Weather in the wrong units (F, 0-1, m/s, Pa)": lambda d: d.assign(
        temperature_2m=d["temperature_2m"] * 1.8 + 32, relative_humidity_2m=d["relative_humidity_2m"] / 100,
        wind_speed_10m=d["wind_speed_10m"] / 3.6, surface_pressure=d["surface_pressure"] * 100),
    "Temperature alone in Fahrenheit": lambda d: d.assign(temperature_2m=d["temperature_2m"] * 1.8 + 32),
    "New: temperature and humidity swapped": swapped,
    "New: ozone missing": lambda d: d.assign(ozone=np.nan),
    "New: PM2.5 reads half of the real value": lambda d: d.assign(pm2_5=d["pm2_5"] / 2),
    "New: PM2.5 arrives 12 hours late": lambda d: d.assign(pm2_5=d.groupby("city")["pm2_5"].shift(12)),
}


def trial(name):
    """Alarms over every clean week after training, with one fault applied (or none)."""
    raw = load()
    ends = pd.date_range(raw["time"].max(), pd.Timestamp(M.META["trained_through"]) + pd.Timedelta(days=9), freq="-7D")
    weeks = [raw[(raw["time"] <= e) & (raw["time"] > e - pd.Timedelta(days=9))] for e in ends]
    return len(weeks), sum(D.drift(FAULTS.get(name, lambda d: d)(w))["status"] == "drift" for w in weeks)


def drift_trial():
    with cf.ProcessPoolExecutor(4) as pool:
        (weeks, false), *caught = pool.map(trial, [None, *FAULTS])
    return {"weeks": weeks, "false_alarms": false, "caught": {f: n for f, (_, n) in zip(FAULTS, caught)}}


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    from app import app
    raw = load()
    client = TestClient(app)
    result = {"holdout": holdout(raw), "served_vs_offline": served_vs_offline(raw, lambda b: client.post("/predict", json=b)),
              "drift_check": drift_trial()}
    (HERE / "offline" / "score.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
