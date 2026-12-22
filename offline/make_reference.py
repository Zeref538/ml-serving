"""Build reference.json: what each input looks like per month, and how far a normal week strays.

The common "PSI above 0.25 means drift" rule assumes independent rows. A week of
weather is one or two weather systems, so nearly every normal week breaks it.
The limit here is measured: score every training week against the same month in
the other years, and take the 99th percentile.

PSI alone missed two planted faults (noise in place of PM2.5, and temperature in
Fahrenheit), so two plain checks were added: how many values fall outside the
training range, and how much PM2.5 jumps from one hour to the next.

    python offline/make_reference.py history.csv
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from drift import OUTSIDE, jump, outside, psi, shares  # noqa: E402

RAW = ("pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,ozone,sulphur_dioxide,temperature_2m,relative_humidity_2m,"
       "wind_speed_10m,wind_direction_10m,precipitation,surface_pressure,boundary_layer_height").split(",")
TRAINED_THROUGH = json.loads((HERE / "models" / "meta.json").read_text())["trained_through"]


def reference(v):
    """Ten bins, and the share of v in each. Not always 10%: most hours have zero rain."""
    e = np.round(np.quantile(v, np.arange(0.1, 1, 0.1)), 3)
    return {"edges": e.tolist(), "share": np.round(shares(v, e), 4).tolist()}


def main(path):
    d = pd.read_csv(path, parse_dates=["time"])
    d = d[d["time"] < TRAINED_THROUGH]
    d["month"], d["year"] = d["time"].dt.month, d["time"].dt.year
    d["week"] = (d["time"] - d["time"].min()).dt.days // 7
    out, flags, plain, strange = {}, {}, [], set()
    for col in RAW:
        x = d.dropna(subset=[col])
        scores = {}
        for week, g in x.groupby("week"):
            if len(g) < 5 * 24 * 7:
                continue
            m, y = g["month"].iloc[-1], g["year"].iloc[-1]
            scores[week] = psi(g[col], reference(x[(x["month"] == m) & (x["year"] != y)][col]))
            others = x[x["year"] != y][col]
            if outside(g[col], [others.min(), others.max()]) > OUTSIDE:
                strange.add(week)
        limit = round(float(np.quantile(list(scores.values()), 0.99)), 2)
        plain.append(np.mean([s > 0.25 for s in scores.values()]))
        for w, s in scores.items():
            flags[w] = flags.get(w, 0) + (s > limit)
        out[col] = {"limit": limit, "range": [float(x[col].min()), float(x[col].max())],
                    "months": {str(m): reference(g[col]) for m, g in x.groupby("month")}}
        print(f"{col:22} limit {limit:6.2f}   weeks over 0.25: {plain[-1]:.0%}")
    n = np.array(list(flags.values()))
    need = next(k for k in range(1, 14) if (n >= k).mean() <= 0.02)
    print(f"{len(n)} weeks; false alarms when k inputs must drift:",
          {k: f"{(n >= k).mean():.1%}" for k in (1, 2, 3)}, "-> using", need)
    print(f"weeks with an input over {OUTSIDE:.0%} outside the other years' range: {len(strange) / len(n):.1%}")
    alarms = len(strange | {w for w, k in flags.items() if k >= need}) / len(n)
    print(f"false alarms, both rules together: {alarms:.1%}")
    jumps = pd.Series([jump(g) for _, g in d.groupby("week") if len(g) >= 5 * 24 * 7])
    print(f"hourly PM2.5 jump: median week {jumps.median():.2f}, worst {jumps.max():.2f}")
    (HERE / "reference.json").write_text(json.dumps(
        {"trained_through": TRAINED_THROUGH, "weeks": len(n), "false_alarm_share": round(alarms, 4),
         "inputs_needed": need, "jump_limit": round(jumps.max(), 2), "features": out}))


if __name__ == "__main__":
    main(sys.argv[1])
