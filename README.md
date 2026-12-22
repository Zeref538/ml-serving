# ml-serving

[Hangin'](https://hangin-zeref.vercel.app) forecasts air quality for 29 Philippine cities, but its model only ran inside its own website. This puts the same model behind a public API that anyone can call, and checks every day that it is still right.

**Try it:** https://hangin-api.onrender.com/forecast/manila (the free server sleeps, so the first call can take a minute) · [all endpoints](https://hangin-api.onrender.com/docs)

![Calling the forecast, drift and health endpoints](docs/demo.gif)

## Result

PM2.5 forecast error (mean absolute error, µg/m³) on data after the model was frozen, 27 November 2026 on, in the five training cities:

| Ahead | Model | Baseline: "no change" | Forecasts | True value inside the 80% range |
|---|---|---|---|---|
| 1 hour | **0.45** | 0.72 | 2,875 | 82% |
| 6 hours | **1.61** | 2.80 | 2,850 | 82% |
| 12 hours | **1.92** | 3.52 | 2,820 | 82% |
| 24 hours | **1.99** | 2.26 | 2,760 | 80% |

- The 24 hour win is thin: 12% better than assuming nothing changes.
- The range now does what it says: it should hold 80% of real values and holds 80% to 82%.

## Run it

```
docker build -t hangin-api .
docker run -p 8000:8000 hangin-api
curl localhost:8000/forecast/manila
```

Without Docker (CI uses Python 3.13): `pip install -r requirements-dev.txt && python fetch_models.py`, then `python -m pytest` for the tests or `python -m uvicorn app:app` for the server.

## Architecture

```mermaid
flowchart LR
  G[GitHub release<br>12 model files] -->|checked against models.lock| B[Docker image]
  P[push to main] --> T[CI: tests and container]
  P --> R[Render, free plan]
  B --> R
  O[Open-Meteo<br>live readings] --> R
  R --> U["/forecast and /predict"]
  C[daily GitHub Action] -->|/health /forecast /drift| R
  C -->|fails and emails me| M[me]
```

| Endpoint | What it does |
|---|---|
| `GET /forecast/{city}` | live forecast 1, 6, 12 and 24 hours ahead, with a range |
| `POST /predict` | the same from your own readings, 49 to 240 of them, hourly |
| `GET /drift` | rescores the model on the last 7 days and compares its inputs with training |
| `GET /health` | model version and answer times |

No forecast comes from thin data: at least 37 of the last 49 hours need a PM2.5 reading. `/predict` answers 422 otherwise. `/forecast` and `/drift` treat it as a failed source, like a refusal, an unreadable answer or a newest reading over 3 hours old.

When the source fails, `/forecast` returns the last forecast saved by the [Hangin' site](https://github.com/Zeref538/hangin), which runs the same kind of model, with `"live": false`. It drops the hours that have passed and answers 503 if the file is over 12 hours old. `/drift` has no backup and answers 503.

Model files are pickles, which can run code when opened, so each one must match a hash in `models.lock` before it is loaded.

## Evaluation

**Does the API give the same answer as the original code?** On 200 past windows (2,400 values) the largest gap was 0.2 µg/m³.

**How fast?** Half of `/predict` calls finish in 149 ms on my laptop, 95% in 187 ms. From my laptop to the free server, which has a tenth of a CPU, the middle of 10 calls was 1.2 seconds.

**Is the 80% range honest?** It was too wide at first and held 86% to 87%. I refitted its width on 28 October to 26 November, before the scored weeks begin, with `offline/margins.py`:

| Ahead | Average width before | After | Real values inside, before | After |
|---|---|---|---|---|
| 1 hour | 1.66 µg/m³ | 1.48 | 87.1% | 81.5% |
| 6 hours | 5.97 | 5.47 | 86.4% | 81.9% |
| 12 hours | 7.41 | 6.81 | 86.5% | 81.7% |
| 24 hours | 7.62 | 6.77 | 87.1% | 80.0% |

- I also tried refitting the width every hour from the last 7, 14 or 28 days. It landed within 2 points of the fixed one, so I kept the fixed one.
- The scored weeks were not used to set the width, but I had seen their old scores first. That makes this a fair check, not a blind one.

**Does the drift check work?** `/drift` raises an alarm if any of these is true:

1. The model is no better than "no change" at some horizon.
2. Three or more inputs look unlike training. Each has its own limit, set from normal weeks.
3. More than 5% of an input falls outside anything seen in training.
4. PM2.5 jumps between hours more than in the worst training week.

| Test | Result |
|---|---|
| 251 normal training weeks | 1.2% false alarms |
| 7 clean weeks the check had not seen | 0 false alarms |
| 5 faults I built the rules around, 7 weeks each | 35 of 35 caught |
| 4 new faults written after the rules were fixed, 7 weeks each | 28 of 28 caught |

The first row is saved in `reference.json`, written by `offline/make_reference.py` from the training history, which is not in this repo. The other rows are in `offline/score.json`.

What the tests changed:

- **The usual rule was unusable here.** "Alarm when PSI is over 0.25" would fire on 38% of normal weeks for PM2.5 and 76% for carbon monoxide, because seasons shift. (PSI measures how far a set of values has moved from another.)
- **Input drift alone missed two faults**: pure noise, and temperature sent in Fahrenheit. Rules 3 and 4 were added after I saw that, which is why the four new faults matter more than the first five.

64 tests run in CI, which also boots the container with the server's 512 MB memory limit.

## Limitations

- Only five of the 29 cities were in training and scoring. The API marks the others with `"scored_city": false`.
- The 80% is an average. For the 24 hour forecast it runs from 76% in Quezon City to 91% in Baguio, and from 76% to 87% over the three full weeks from 27 November.
- The same readings can give a slightly different forecast on Windows and on Linux: up to 0.5 µg/m³, on about 9% of the 1 hour forecasts. `sin()` differs there in the 16th decimal, and the model learned to split on that digit. Rounding it away made the 1 hour error 6% worse (0.548 to 0.582 on 3,595 forecasts), so the numbers here come from Linux, where it is served.
- The true values come from Open-Meteo, which is itself a model, not street sensors.
- The model is a fixed copy from 26 November 2026. Hangin' retrains monthly and this does not follow.
- The free server shares its internet address with other people's apps, and Open-Meteo can refuse that address. Then forecasts come from the saved file, up to 12 hours old, and the daily drift check skips the day with a warning.
- The free server sleeps when idle, and timings reset when it restarts.
- No login or rate limit. It holds no private data, and runs on a free plan with nothing to bill.

## What I would do next

- Retrain on rounded inputs, so every machine gives the same forecast.
- Load the newest Hangin' release automatically, but only if it beats the running model on recent weeks.
- Give each city its own range width, once there are enough weeks to set it without guessing.

## Card summary

A trained model is no use inside a notebook, so I served an air quality forecaster as a public API with Docker, CI and a daily drift check that caught 4 kinds of fault it had not been designed around, in all 28 test weeks.
It beats "no change" by 12% to 45% on 2,760 to 2,875 forecasts per horizon made after the model was frozen.

## License

MIT. Weather and air quality data: [Open-Meteo](https://open-meteo.com), CC BY 4.0.
