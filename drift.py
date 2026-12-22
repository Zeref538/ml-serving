"""Two drift checks: is the model still right, and do its inputs still look familiar."""
import functools
import json
import pathlib

import numpy as np
import pandas as pd

import features as F

OUTSIDE = 0.05  # share of a week's values allowed outside anything seen in training
RAW = F.AQ_VARS.split(",") + F.WX_VARS.split(",")


@functools.cache
def reference():
    return json.loads((pathlib.Path(__file__).parent / "reference.json").read_text())


def shares(values, edges):
    return np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1) / len(values)


def psi(values, ref):
    """Population stability index: 0 means the values fill the bins like the reference did."""
    got = np.maximum(shares(values, ref["edges"]), 1e-3)
    want = np.maximum(ref["share"], 1e-3)
    return float(np.sum((got - want) * np.log(got / want)))


def outside(values, span):
    """Share of values below the lowest or above the highest value in training."""
    values = np.asarray(values)
    return float(((values < span[0]) | (values > span[1])).mean())


def jump(raw):
    """Average change in PM2.5 from one hour to the next. Real air moves slowly, broken sensors don't."""
    return float(raw.sort_values("time").groupby("city")["pm2_5"].diff().abs().mean())


def input_drift(raw):
    """Compare each raw input with the same month in the training years."""
    month = str(raw["time"].max().month)
    out = {}
    for col in RAW:
        ref = reference()["features"][col]
        values = raw[col].dropna().to_numpy(float)
        score = psi(values, ref["months"][month]) if len(values) else float("inf")
        out[col] = {"psi": round(score, 2) if len(values) else None, "limit": ref["limit"],
                    "drifted": score > ref["limit"],
                    "outside_range_pct": round(100 * outside(values, ref["range"]), 1) if len(values) else None}
    return out


def replay(raw, days=7):
    """Score the loaded model on hours whose real value is already known."""
    import model  # here so make_reference.py can use this file before the models are fetched
    start = raw["time"].max() - pd.Timedelta(days=days)
    out = []
    for h in F.HORIZONS:
        f = F.make_features(raw, horizon=h).dropna(subset=["target", "pm2_5"])
        f = f[f["time"] > start]
        if f.empty:
            continue
        mid, low, high = model.predict(f, h)
        y = f["target"].to_numpy()
        ours, naive = np.abs(mid - y).mean(), np.abs(f["pm2_5"].to_numpy() - y).mean()
        out.append({"hours_ahead": h, "n": len(f), "model_mae": round(float(ours), 2),
                    "naive_mae": round(float(naive), 2),
                    "band_hit_pct": round(100 * float(((y >= low) & (y <= high)).mean()), 1),
                    "drifted": bool(ours >= naive)})
    return out


def drift(raw, days=7):
    """One verdict from every check. raw needs two extra days so the 48 h lag exists."""
    raw = raw.dropna(subset=["pm2_5"])
    errors = replay(raw, days)
    week = raw[raw["time"] > raw["time"].max() - pd.Timedelta(days=days)]
    inputs = input_drift(week)
    reasons = [f"{e['hours_ahead']} h forecast is no better than repeating the current reading"
               for e in errors if e["drifted"]]
    off = [c for c, r in inputs.items() if r["drifted"]]
    if len(off) >= reference()["inputs_needed"]:
        reasons.append("inputs unlike the same month in training: " + ", ".join(off))
    for c, r in inputs.items():
        if r["outside_range_pct"] is None:
            reasons.append(f"{c} has no values at all")
        elif r["outside_range_pct"] > 100 * OUTSIDE:
            reasons.append(f"{r['outside_range_pct']}% of {c} is outside anything seen in training")
    if jump(week) > reference()["jump_limit"]:
        reasons.append(f"PM2.5 jumps {jump(week):.1f} per hour, more than in any training week")
    return {"status": "drift" if reasons else "ok", "reasons": reasons, "errors": errors, "inputs": inputs}
