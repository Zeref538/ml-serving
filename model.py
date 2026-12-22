"""Load the 12 pickles and turn hourly readings into a forecast."""
import json
import pathlib
import pickle

import numpy as np
import pandas as pd

import features as F

HERE = pathlib.Path(__file__).parent
META = json.loads((HERE / "models" / "meta.json").read_text())
# How far to widen the raw range, in µg/m³, per hours ahead. From offline/margins.py: the ones in
# meta.json were too wide on real data. A test fails if these stop matching the loaded models.
MARGINS = {1: 0.078, 6: 0.328, 12: 0.285, 24: 0.205}
CITY = {c["id"]: c for c in F.ALL_CITIES}


def _load(name):
    # pickle can run code, so fetch_models.py checks every file against models.lock first
    with open(HERE / "models" / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


MODELS = {h: {"mid": _load(f"model_h{h}"), "low": _load(f"q10_h{h}"), "high": _load(f"q90_h{h}"),
              "margin": MARGINS[h]} for h in F.HORIZONS}


def predict(X, h):
    """Forecast, low and high for every row of a feature table."""
    m = MODELS[h]
    X = X[F.FEATURES].astype(float)
    mid = np.maximum(0, m["mid"].predict(X))
    low = np.minimum(mid, np.maximum(0, m["low"].predict(X) - m["margin"]))
    high = np.maximum(mid, m["high"].predict(X) + m["margin"])
    return mid, low, high


def forecast(readings):
    """Forecast from the last hour of one city's readings."""
    feats = F.make_features(readings)
    now = feats[feats["pm2_5"].notna()].tail(1)
    out = []
    for h in F.HORIZONS:
        mid, low, high = (float(v[0]) for v in predict(now, h))
        out.append({"hours_ahead": h, "time": f"{now['time'].iloc[0] + pd.Timedelta(hours=h):%Y-%m-%dT%H:%M}",
                    "pm2_5": round(mid, 1), "low": round(low, 1), "high": round(high, 1), **F.pm25_to_aqi(mid)})
    current = float(now["pm2_5"].iloc[0])
    return {"now": {"time": f"{now['time'].iloc[0]:%Y-%m-%dT%H:%M}", "pm2_5": round(current, 1),
                    **F.pm25_to_aqi(current)}, "forecast": out}
