"""Hangin' air quality forecasts for 29 Philippine cities, as a public API."""
import collections
import concurrent.futures as cf
import datetime as dt
import enum
import functools
import time

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

import drift as D
import features as F
import model as M

STARTED = time.time()
MAX_BODY = 200_000  # 240 hours of readings is about 90 kB
# The model looks back 48 hours. Sensors miss some, so 37 of the last 49 will do.
HISTORY, NEEDED = 49, 37
STALE = pd.Timedelta(hours=3)  # the longest gap features.py fills
PH = dt.timezone(dt.timedelta(hours=8))
# The Hangin' site publishes this model's forecasts a few times a day
SAVED = "https://raw.githubusercontent.com/Zeref538/hangin/master/web/public/forecasts.json"
took = collections.deque(maxlen=1000)  # ponytail: one process, resets on restart; use Prometheus if there are ever two

app = FastAPI(title="Hangin' forecast API", version=M.META["data_end"],
              description="PM2.5 forecasts 1, 6, 12 and 24 hours ahead for 29 Philippine cities. "
                          "Start with `/forecast/manila`. Source: https://github.com/Zeref538/ml-serving")
City = enum.Enum("City", {c: c for c in M.CITY}, type=str)


@app.middleware("http")
async def guard_and_time(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "Content-Length is required"}, 411)
        if int(size) > MAX_BODY:
            return JSONResponse({"detail": f"body is over {MAX_BODY} bytes"}, 413)
    start = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith(("/forecast", "/predict")):
        took.append(1000 * (time.perf_counter() - start))
    return response


@app.exception_handler(RequestValidationError)
def bad_input(request, exc):
    # without the echoed input: NaN and Infinity cannot be written as JSON, so echoing them was a 500
    return JSONResponse({"detail": [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]}, 422)


@app.exception_handler(requests.RequestException)
def upstream_down(request, exc):
    print(f"{request.url.path}: {exc}", flush=True)  # the reason, for the server log
    return JSONResponse({"detail": "Open-Meteo, the weather source, is not giving usable readings. Try again in a minute."}, 503)


def enough_history(times):
    """Are most of the hours the lags need really there? Without them the model still answers, and sounds sure."""
    return times[times > times.max() - pd.Timedelta(hours=HISTORY)].dt.floor("h").nunique() >= NEEDED


def observed(city, past_days):
    """Readings up to the current hour. Open-Meteo also returns its own forecast rows."""
    try:
        df = F.fetch_recent(city, past_days=past_days).astype(dict.fromkeys(D.RAW, float))
    except (KeyError, TypeError, ValueError) as e:
        raise requests.RequestException("unreadable answer") from e
    now = dt.datetime.now(PH).replace(tzinfo=None)
    df = df[(df["time"] <= now) & df["pm2_5"].between(0, 1000)]  # the same limits /predict has
    if df.empty or df["time"].max() < now - STALE or not enough_history(df["time"]):
        raise requests.RequestException("too few recent PM2.5 readings came back")
    return df


def saved_forecast(city_id):
    """The last forecast Hangin' published, without the hours that have passed. At most 12 hours old."""
    r = requests.get(SAVED, timeout=10)
    r.raise_for_status()
    now = pd.Timestamp(dt.datetime.now(PH).replace(tzinfo=None))
    try:
        city = next(c for c in r.json()["cities"] if c["id"] == city_id)
        made = pd.Timestamp(city["now"]["time"])
        rows = [{"hours_ahead": f["horizon_h"], "time": f"{made + pd.Timedelta(hours=f['horizon_h']):%Y-%m-%dT%H:%M}",
                 **{k: f[k] for k in ("pm2_5", "low", "high", "aqi", "category", "advice")}} for f in city["forecast"]]
    except (KeyError, TypeError, ValueError, StopIteration) as e:
        raise requests.RequestException("unreadable saved forecast") from e
    rows = [f for f in rows if pd.Timestamp(f["time"]) > now]
    if not rows or not pd.Timedelta(0) <= now - made <= pd.Timedelta(hours=12):
        raise requests.RequestException(f"the saved forecast is from {made}")
    return {"live": False, "model": None, "now": city["now"], "forecast": rows}


@functools.lru_cache(maxsize=64)
def cached_forecast(city_id, slot):
    try:
        return {"live": True, **M.forecast(observed(M.CITY[city_id], 3))}
    except requests.RequestException as e:
        print(f"{city_id}: {e}, using the saved forecast", flush=True)
        return saved_forecast(city_id)


@functools.lru_cache(maxsize=1)
def cached_drift(slot):
    with cf.ThreadPoolExecutor(5) as pool:
        raw = pd.concat(pool.map(lambda c: observed(c, 9), F.CITIES), ignore_index=True)
    return {"checked_at": dt.datetime.now(PH).isoformat(timespec="minutes"),
            "window": "last 7 days, 5 training cities", **D.drift(raw)}


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/cities")
def cities():
    """Every city the API knows. `scored` is true for the five the model was tested on."""
    return [{"id": c["id"], "name": c["name"], "scored": c in F.CITIES} for c in F.ALL_CITIES]


@app.get("/forecast/{city}")
def get_forecast(city: City):
    """Live forecast from the latest readings. Refreshes every 10 minutes.
    `live` is false when the weather source refused, and this is the last forecast the Hangin' site saved.
    `model` is then empty, as the site may run a newer one."""
    c = M.CITY[city.value]
    return {"city": c["name"], "scored_city": c in F.CITIES, "model": M.META["data_end"],
            **cached_forecast(c["id"], int(time.time() // 600))}


class Reading(BaseModel):
    """One hour. Units: µg/m³ for pollutants, °C, %, km/h, degrees, mm, hPa, m."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    time: dt.datetime
    pm2_5: float = Field(ge=0, le=1000)
    pm10: float | None = Field(None, ge=0, le=2000)
    carbon_monoxide: float | None = Field(None, ge=0, le=50000)
    nitrogen_dioxide: float | None = Field(None, ge=0, le=1000)
    ozone: float | None = Field(None, ge=0, le=1000)
    sulphur_dioxide: float | None = Field(None, ge=0, le=2000)
    temperature_2m: float | None = Field(None, ge=-20, le=60)
    relative_humidity_2m: float | None = Field(None, ge=0, le=100)
    wind_speed_10m: float | None = Field(None, ge=0, le=400)
    wind_direction_10m: float | None = Field(None, ge=0, le=360)
    precipitation: float | None = Field(None, ge=0, le=500)
    surface_pressure: float | None = Field(None, ge=700, le=1100)
    boundary_layer_height: float | None = Field(None, ge=0, le=10000)

    @field_validator("time")
    @classmethod
    def philippine_time(cls, t):
        """No zone means Philippine time. Bounds are checked first: converting year 1 or 9999 overflows."""
        t = t if t.tzinfo else t.replace(tzinfo=PH)
        if not dt.datetime(2000, 1, 1, tzinfo=PH) <= t <= dt.datetime.now(PH) + dt.timedelta(days=1):
            raise ValueError("time must be between the year 2000 and now")
        return t.astimezone(PH).replace(tzinfo=None)


class Readings(BaseModel):
    city: City
    readings: list[Reading] = Field(min_length=49, max_length=240,
                                    description="Hourly, in Philippine time. 49 hours fill every lag the model uses; "
                                                "at least 37 of the last 49 must be there.")


@app.post("/predict")
def predict(body: Readings):
    """Forecast from your own readings, for example a sensor on your roof."""
    df = pd.DataFrame([r.model_dump() for r in body.readings])
    df["time"] = pd.to_datetime(df["time"]).dt.floor("h")
    if df["time"].max() - df["time"].min() > pd.Timedelta(days=10):
        raise HTTPException(422, "readings must fit inside 10 days")
    if not enough_history(df["time"]):
        raise HTTPException(422, f"the last {HISTORY} hours need readings for at least {NEEDED} of them")
    c = M.CITY[body.city.value]
    df = df.assign(city=c["id"], lat=c["lat"], lon=c["lon"]).astype({v: float for v in D.RAW})
    return {"city": c["name"], "model": M.META["data_end"], **M.forecast(df)}


@app.get("/health")
def health():
    """Is it up, which model is loaded, and how fast it has been answering."""
    ms = np.percentile(took, [50, 95]).round(1).tolist() if took else [None, None]
    return {"status": "ok", "model": M.META["data_end"], "trained_through": M.META["trained_through"],
            "up_seconds": int(time.time() - STARTED), "timed_requests": len(took), "p50_ms": ms[0], "p95_ms": ms[1]}


@app.get("/drift")
def get_drift():
    """Rescore the model on the last 7 days and compare its inputs with training. Refreshes hourly."""
    return cached_drift(int(time.time() // 3600))
