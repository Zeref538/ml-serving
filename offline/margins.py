"""Work out how far to widen the raw 10th to 90th percentile range so it holds 80% of real values.

The margins that ship with the model were set on training-time data and turned out too wide.
These use 28 October to 26 November 2026: after training stopped, before the weeks score.py grades.

    python offline/margins.py      print the numbers to paste into MARGINS in model.py

Run it on Linux, like the server: Windows gives slightly different numbers (see Limitations in the README).
"""
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "offline")]
import features as F  # noqa: E402
import model as M  # noqa: E402
import score  # noqa: E402

TARGET = 0.8


def fit(raw):
    out = {}
    start = pd.Timestamp(M.META["trained_through"]) + pd.Timedelta(days=1)
    stop = pd.Timestamp(M.META["data_end"]) + pd.Timedelta(days=1)
    for h in F.HORIZONS:
        f = F.make_features(raw, horizon=h).dropna(subset=["target", "pm2_5"])
        f = f[(f["time"] >= start) & (f["time"] + pd.Timedelta(hours=h) < stop)]
        X, y = f[F.FEATURES].astype(float), f["target"].to_numpy()
        # how far each real value fell outside the raw range (negative = inside)
        miss = np.maximum(M.MODELS[h]["low"].predict(X) - y, y - M.MODELS[h]["high"].predict(X))
        out[h] = round(float(np.quantile(miss, TARGET)), 3)
    return out


if __name__ == "__main__":
    print(fit(score.load()))
