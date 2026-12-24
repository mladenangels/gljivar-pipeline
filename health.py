"""Tells Mladen when a source has been on its fallback for days.

A fallback keeps the forecast going, so nothing fails and nobody notices: ICON-EU was gone for
three weeks in December 2026 (DWD moved its files). The first bad day is kept in
archive/health.json, which the job commits. A message goes out on day 3 and then once a week.
"""
import json

import pandas as pd

import config as C

FILE = C.ARCHIVE / "health.json"
FIRST_DAYS, REPEAT_DAYS = 3, 7


def update(state, source, ok, today):
    """New state and the message to send, if any. Several runs on one day count once."""
    state = dict(state)
    if ok:
        old = state.pop(source, None)
        if old and old.get("told"):
            return state, f"Gljivar: izvor {source} opet radi."
        return state, None
    s = dict(state.get(source) or {"since": f"{today:%Y-%m-%d}", "told": None})
    state[source] = s
    days = (today - pd.Timestamp(s["since"])).days + 1
    due = days >= FIRST_DAYS if s["told"] is None else (today - pd.Timestamp(s["told"])).days >= REPEAT_DAYS
    if not due:
        return state, None
    s["told"] = f"{today:%Y-%m-%d}"
    return state, (f"Gljivar: izvor {source} ne radi {days} dana (od {s['since']}). "
                   "Prognoza izlazi iz zamjenskog izvora, provjeri je li se promijenila adresa.")


def report(source, ok, today, log):
    """Never lets a problem here stop the forecast."""
    try:
        state = json.loads(FILE.read_text()) if FILE.exists() else {}
        state, text = update(state, source, ok, today)
        if text:
            import notify
            notify.send(text)
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(state, indent=1) + "\n")
    except Exception as e:
        log(f"health report failed: {type(e).__name__}")
