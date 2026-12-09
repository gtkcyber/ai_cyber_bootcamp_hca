"""
Provided helpers for Worksheet 4.1: load and enrich the authentication logs, rank user-days
into an alert queue the way Worksheet 2.1 did, and render each alert as a compact text "card"
that an analyst (or an LLM) can read.
"""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ENRICHED_COLS = ["n_events", "fail_rate", "n_countries", "n_asns", "max_kmh", "max_km", "night_frac",
                 "hosting_frac", "novel_country_frac", "novel_asn_frac", "known_device_frac", "mfa_frac"]

LABEL_MAP = {"compromise": "compromise", "attack_failed": "attack_failed", "benign_odd": "benign"}


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_events(data_home, prefix="triage_"):
    """Read {prefix}auth_logs.csv and {prefix}ip_geo.csv, join geo, and add derived columns."""
    events = pd.read_csv(f"{data_home}/{prefix}auth_logs.csv", parse_dates=["timestamp"])
    geo = pd.read_csv(f"{data_home}/{prefix}ip_geo.csv")
    return enrich(events, geo)


def enrich(events, geo):
    """Join geo onto raw events and add derived columns (works on in-memory frames)."""
    events = events.copy()
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    events["ip_prefix"] = events.src_ip.str.rsplit(".", n=1).str[0] + ".0/24"
    events = events.merge(geo, on="ip_prefix", how="left")
    events = events.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
    events["date"] = events.timestamp.dt.strftime("%Y-%m-%d")

    g = events.groupby("user")
    km = _haversine(g.lat.shift(), g.lon.shift(), events.lat, events.lon)
    hours = ((events.timestamp - g.timestamp.shift()).dt.total_seconds() / 3600).clip(lower=1 / 60)
    events["km"] = km.fillna(0)
    events["kmh"] = (km / hours).fillna(0)

    # Novelty: has this user been seen with this country / ASN / device on an EARLIER date?
    # The first day of the data has no history for anyone, so nothing counts as novel on it.
    start = events.date.min()
    for col, name, invert in [("country", "novel_country", False), ("asn", "novel_asn", False),
                              ("device_id", "known_device", True)]:
        first = events.groupby(["user", col]).date.transform("min")
        novel = (events.date == first) & (events.date > start)
        events[name] = ~novel if invert else novel
    events["from_hosting"] = events.asn_type == "hosting"
    events["success"] = events.result == "success"
    return events.sort_values("timestamp", kind="stable").reset_index(drop=True)


def build_features(events):
    """One row per (user, date) with the Worksheet 2.1 enriched feature set."""
    return events.groupby(["user", "date"]).agg(
        n_events=("user", "size"),
        fail_rate=("result", lambda s: (s == "failure").mean()),
        n_countries=("country", "nunique"),
        n_asns=("asn", "nunique"),
        max_kmh=("kmh", "max"),
        max_km=("km", "max"),
        night_frac=("timestamp", lambda s: ((s.dt.hour >= 3) & (s.dt.hour < 11)).mean()),
        hosting_frac=("from_hosting", "mean"),
        novel_country_frac=("novel_country", "mean"),
        novel_asn_frac=("novel_asn", "mean"),
        known_device_frac=("known_device", "mean"),
        mfa_frac=("mfa_used", "mean"),
    ).reset_index().fillna(0)


def build_queue(features, budget=20, random_state=33):
    """Rank user-days with an isolation forest and return the top `budget` as the alert queue."""
    X = StandardScaler().fit_transform(features[ENRICHED_COLS])
    score = -IsolationForest(n_estimators=300, random_state=random_state).fit(X).score_samples(X)
    q = features.assign(score=score).nlargest(budget, "score").reset_index(drop=True)
    q.insert(0, "rank", range(1, len(q) + 1))
    return q[["rank", "user", "date", "score"]]


def load_truth(data_home, prefix="triage_"):
    """(user, date) -> lab label. Days not in the key are benign: use truth.get(k, 'benign')."""
    key = pd.read_csv(f"{data_home}/{prefix}ground_truth.csv")
    return {(u, d): LABEL_MAP[l] for u, d, l in zip(key.user, key.date, key.label)}


def ua_short(ua):
    if not isinstance(ua, str):
        return "?"
    if not ua.startswith("Mozilla/"):
        return ua[:40]
    m = re.search(r"\(([^)]*)\)", ua)
    platform = "; ".join(m.group(1).split("; ")[:2]) if m else "?"
    browser = re.findall(r"(Chrome/[\d.]+|Mobile/\w+|Safari/[\d.]+|AssetScan/[\d.]+)", ua)
    return f"{platform} {browser[0] if browser else ''}".strip()


def _where(r):
    return f"{r.ip_prefix}  {r.asn_org} ({r.asn_type}, {r.city}, {r.country})"


def alert_card(events, user, date, max_runs=18):
    """Render one alert as plain text: today's activity as a compressed timeline, plus the user's baseline."""
    today = events[(events.user == user) & (events.date == date)].sort_values("timestamp", kind="stable")
    before = events[(events.user == user) & (events.date < date)]

    lines = [f"ALERT  user={user}  date={date}",
             f"events={len(today)}  successes={int(today.success.sum())}  "
             f"failures={int((~today.success).sum())}  mfa_prompts={int(today.mfa_used.sum())}  "
             f"max_implied_speed_kmh={today.kmh.max():,.0f}",
             "", "TODAY'S ACTIVITY (UTC, consecutive identical events collapsed)"]

    # run-length encode consecutive events with the same source, device, result and MFA flag
    sig = (today.ip_prefix + "|" + today.device_id + "|" + today.result + "|" + today.mfa_used.astype(str))
    run_id = (sig != sig.shift()).cumsum()
    runs = []
    for _, grp in today.groupby(run_id, sort=False):
        r = grp.iloc[0]
        mfa = "MFA prompted" if r.mfa_used else "no MFA"
        t0, t1 = grp.timestamp.min().strftime("%H:%M"), grp.timestamp.max().strftime("%H:%M")
        span = t0 if t0 == t1 else f"{t0}-{t1}"
        runs.append(f"  {span:<11} {len(grp):>3}x {r.result} ({mfa})  {_where(r)}  "
                    f"{r.device_id}  {ua_short(r.user_agent)}")
    if len(runs) > max_runs:
        head, tail = max_runs * 2 // 3, max_runs // 3
        runs = runs[:head] + [f"  ... {len(runs) - head - tail} more runs ..."] + runs[-tail:]
    lines += runs

    lines += ["", "USER BASELINE (all activity before this date)"]
    if before.empty:
        lines.append("  no history: this account has no earlier activity")
    else:
        def top(col, n=4):
            vc = before[col].value_counts().head(n)
            return ", ".join(f"{k} ({v})" for k, v in vc.items())
        devs = before.groupby("device_id").agg(n=("user", "size"), ua=("user_agent", "first")) \
                     .sort_values("n", ascending=False).head(4)
        per_day = before.groupby("date").size()
        succ = before[before.success]
        h = before.timestamp.dt.hour
        lines += [
            f"  active days={per_day.size}  median events/day={per_day.median():.0f}",
            f"  countries: {top('country')}",
            f"  networks: {top('asn_org')}",
            f"  network types: {top('asn_type')}",
            "  devices: " + ", ".join(f"{d} {ua_short(r.ua)} ({r.n})" for d, r in devs.iterrows()),
            f"  usual hours (UTC, 10th-90th pct): {int(h.quantile(.1)):02d}:00-{int(h.quantile(.9)):02d}:00",
            f"  failure rate={1 - before.success.mean():.1%}  "
            f"MFA prompted on {succ.mfa_used.mean():.0%} of successful logins",
        ]
    return "\n".join(lines)
