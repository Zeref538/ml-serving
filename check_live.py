"""Ask the public API if it is up and if the model has drifted. Exit 1 only for a problem worth an email.

    python check_live.py [url]
"""
import json
import sys
import time
import urllib.error
import urllib.request

URL = "https://hangin-api.onrender.com"


def get(url, tries=6, wait=20):
    """A free server sleeps when idle and needs about a minute to wake, so be patient."""
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            code = e.code
        except OSError:
            code = 0
        if left:
            time.sleep(wait)
    return code, None


def main(url):
    code, health = get(url + "/health")
    if code != 200:
        print(f"::error::the API is down ({code or 'no answer'})")
        return 1
    print("up, model", health["model"])
    code, drift = get(url + "/drift", tries=3)
    if code == 503:
        print("::warning::Open-Meteo is not answering, so drift was not checked today")
        return 0
    if code != 200:
        print(f"::error::/drift failed ({code or 'no answer'})")
        return 1
    for e in drift["errors"]:
        print(f"{e['hours_ahead']:>2} h: off by {e['model_mae']}, repeating the current reading is off by {e['naive_mae']} (n={e['n']})")
    for reason in drift["reasons"]:
        print(f"::error::{reason}")
    return int(drift["status"] == "drift")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else URL))
