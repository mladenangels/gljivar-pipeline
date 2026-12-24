"""Is today's forecast (the date in Croatia) already on designer2.org, both v1 and v2?

Prints "yes" or "no". Any doubt (server down, odd answer) is "no": one run too many is
harmless, a missing one is not. Standard library only, it runs before pip install.
"""
import json
import sys
import time
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

BASE = "https://designer2.org/designer2/gljivar/data"


def date_on_server(path):
    try:
        # the web host answers 403 to urllib's own User-Agent
        req = urllib.request.Request(f"{BASE}/{path}latest.json?t={int(time.time())}",
                                     headers={"User-Agent": "forecast-check/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["date"]
    except Exception as e:
        print(f"{path}latest.json: {e}", file=sys.stderr)
        return None


if __name__ == "__main__":
    today = datetime.now(ZoneInfo("Europe/Zagreb")).strftime("%Y-%m-%d")
    print("yes" if all(date_on_server(p) == today for p in ("", "v2/")) else "no")
