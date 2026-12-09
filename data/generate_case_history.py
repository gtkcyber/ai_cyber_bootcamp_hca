#!/usr/bin/env python3
"""
Generate the data for Worksheet 5.1 (RAG: "have we seen this before?").

Same fictional hospital network as Worksheets 2.1 and 4.1. Writes, next to this script:

    case_history.csv         ~120 closed cases from six past months (Apr-Sep 2026): the alert card,
                             a behaviour summary, the verdict and the analyst's closing note
    rag_auth_logs.csv        a new month of raw events (Nov 2026), the test set
    rag_ip_geo.csv           IP prefix -> ASN / geo lookup
    rag_ground_truth.csv     instructor key for the new month

The new month contains a kind of compromise that the history has seen before, and one it has never
seen: a stolen VPN credential, used through the corporate VPN egress that the history has closed as
benign many times. Everything is fictional; the Day 2 and Day 4 files are not touched.

Reseed with:  python generate_case_history.py --seed 7
"""
import argparse
import os
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from generate_auth_logs import BLOCKS, FIRST, LAST, OFFICES, UA, ip_in, work_time
from generate_triage_logs import NEW_BLOCKS

import rag
import triage_data as td

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS = 30
VENDOR_BLOCK = ("198.19.40", 64640, "Kestrel Imaging GmbH", "hosting", "DE", "Munich", 48.1351, 11.5820)
ALL_BLOCKS = BLOCKS + NEW_BLOCKS + [VENDOR_BLOCK]

HISTORY_STARTS = [datetime(2026, m, 1, tzinfo=timezone.utc) for m in (4, 5, 6, 7, 8, 9)]
TEST_START = datetime(2026, 11, 1, tzinfo=timezone.utc)

VPN_USER, VENDOR_USER = "e.pappas", "v.kestrel"
INFRA = ["svc.billing", "svc.vulnscan", VENDOR_USER]

LINUX_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
VENDOR_UA = "KestrelConnect/3.2 (Windows NT 10.0)"

# verdict, cause (ground-truth key), closing notes (one is picked per case)
SCENARIOS = {
    "cookie_replay": ("compromise", "Stolen session cookie replayed from a foreign hosting provider.", [
        "Session token replayed from a hosting provider on the user's own device fingerprint; no MFA. "
        "Sessions revoked, password reset, mailbox reviewed. Confirmed compromise.",
        "User was asleep at the time. Token theft via malicious browser extension. Sessions killed, "
        "extension removed, credentials reset. Compromise."]),
    "mfa_fatigue": ("compromise", "MFA fatigue: push bombing until the user approved.", [
        "User admitted approving a push at night to make the prompts stop. Attacker device on a VPS. "
        "Sessions revoked, number matching enabled. Compromise.",
        "Burst of rejected MFA pushes then one approval from an unknown Linux machine on a hosting network. "
        "Password reset, MFA re-registered. Confirmed compromise."]),
    "stuffing": ("attack_failed", "Credential stuffing burst; every attempt failed.", [
        "Part of a credential-stuffing burst across many accounts from one hosting network. All failed. "
        "Source blocked; no compromise.",
        "Scripted login failures from a datacenter, python user agent. Account not breached. Closed as "
        "failed attack."]),
    "spray": ("attack_failed", "Password spray; every attempt failed.", [
        "One or two failed guesses from a foreign VPS while the user worked normally. Same source hit other "
        "accounts. Failed spray, source blocked.",
        "Low-and-slow password spray; this account saw a single failed attempt. No successful login from the "
        "source. Closed as failed attack."]),
    "vpn_egress": ("benign_odd", "Corporate VPN egress through a hosting provider in Ashburn.", [
        "Corporate VPN egress via Cloudspan Hosting in Ashburn. User's own laptop. Known pattern, benign.",
        "Impossible travel is the VPN concentrator in Ashburn, not the user. Usual device. Benign, suppress."]),
    "vendor": ("benign_odd", "Approved vendor remote support (Kestrel Imaging) from Germany.", [
        "Kestrel Imaging remote support for the radiology PACS. Contract on file, access approved by IT. "
        "Benign.",
        "Vendor account v-support for Kestrel Imaging, connecting from their Munich datacenter with the "
        "KestrelConnect tool. Approved third party, benign."]),
    "relay": ("benign_odd", "Tablet mail client polling through a privacy relay.", [
        "iPad mail client behind a privacy relay; round-the-clock polling. Benign."]),
    "cgnat": ("benign_odd", "Phone on carrier NAT flapping between cities.", [
        "Phone on a carrier network whose addresses geolocate to different cities. Benign."]),
    "trip": ("benign_odd", "Business travel.", [
        "Confirmed business travel with the user's manager. Own laptop, MFA completed. Benign."]),
    "shared_svc": ("benign_odd", "Shared service account used from two offices.", [
        "Billing service account driven from two offices at once. Routine. Benign."]),
    "scanner": ("benign_odd", "Weekly authenticated vulnerability scan.", [
        "Scheduled authenticated vulnerability scan from the corporate network. Benign; suppress."]),
    "geoip": ("benign_odd", "ISP block without city-level geo data.", [
        "Geo-IP returned the centre of the US for a residential ISP. User never left home. Benign."]),
    "new_hire": ("benign_odd", "New hire with no history.", [
        "New employee's first days; everything is new because there is no baseline. Benign."]),
    "stolen_vpn": ("compromise", "Stolen VPN credential used through the corporate VPN egress.", []),
}
DEFAULT_NOTE = "Reviewed; normal activity for this account. Detector noise. Benign."


def _names():
    names = [f"{FIRST[i][0]}.{LAST[i]}" for i in range(50)]
    names[LAST.index("pappas")] = VPN_USER
    return names


def build_month(seed, start, plan):
    """Generate one month of raw events. plan: list of (scenario, user, params). Returns (events, key)."""
    rng = random.Random(seed)
    np.random.seed(seed)
    names = _names()
    people = names + INFRA
    users = {}
    for n in people:
        office = rng.choice(list(OFFICES))
        users[n] = {"office": office, "tz": OFFICES[office][0], "remote": rng.random() < 0.35,
                    "devices": [(f"dev-{rng.randrange(16**8):08x}", UA[rng.choice(['win', 'mac'])])],
                    "rate": max(6, rng.gauss(21, 7))}
        if rng.random() < 0.6:
            users[n]["devices"].append((f"dev-{rng.randrange(16**8):08x}", UA["iphone"]))
    users[VPN_USER].update(office="Houston", tz=-5, remote=False)
    rows = []

    def add(ts, user, ip, device, ua, result="success", mfa=False, scen=None):
        rows.append({"timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "user": user, "src_ip": ip,
                     "user_agent": ua, "device_id": device, "result": result, "mfa_used": mfa,
                     "_scen": scen})

    planned = {u: s for s, u, _ in plan if u}
    hire = [(u, p) for s, u, p in plan if s == "new_hire"]
    hire_start = {u: p.get("day", 18) for u, p in hire}

    # ------------------------------------------------------------ baseline traffic for people
    for n in names:
        u = users[n]
        corp, res, cell = OFFICES[u["office"]][1], OFFICES[u["office"]][2], OFFICES[u["office"]][3]
        home = rng.choice(res)
        for d in range(hire_start.get(n, 0), DAYS):
            day = start + timedelta(days=d)
            lam = u["rate"] * (0.14 if day.weekday() >= 5 else 1.0)
            first = True
            for _ in range(int(np.random.poisson(max(0.4, lam)))):
                ts = work_time(day, u["tz"], rng, night=rng.random() < 0.04)
                dev, ua = u["devices"][0] if rng.random() < 0.78 else rng.choice(u["devices"])
                if "iPhone" in ua:
                    ip = ip_in(cell, rng)
                elif u["remote"] and rng.random() < 0.7:
                    ip = ip_in(home, rng)
                else:
                    ip = ip_in(rng.choice(corp), rng)
                ok = rng.random() < 0.965
                scen = "new_hire" if n in hire_start and d < hire_start[n] + 4 else None
                add(ts, n, ip, dev, ua, "success" if ok else "failure", first and ok, scen)
                first = False

    def own(user):
        return users[user]["devices"][0]

    for scen, user, p in plan:
        day0 = p.get("day", 10)
        if scen == "cookie_replay":
            dev, ua = own(user)
            blk = rng.choice(["185.220.44", "45.134.22"])
            for d in (day0, day0 + 1):
                for h in rng.sample([23, 0, 1, 2, 3, 4], 5):
                    add(start + timedelta(days=d, hours=h, minutes=rng.randint(0, 59)), user,
                        ip_in(blk, rng), dev, ua, "success", False, scen)
        elif scen == "mfa_fatigue":
            t = start + timedelta(days=day0, hours=3, minutes=rng.randint(0, 30))
            adev = f"dev-{rng.randrange(16**8):08x}"
            for _ in range(rng.randint(7, 11)):
                add(t, user, ip_in("192.0.2", rng), adev, LINUX_UA, "failure", True, scen)
                t += timedelta(minutes=rng.randint(1, 3))
            add(t, user, ip_in("192.0.2", rng), adev, LINUX_UA, "success", True, scen)
            for _ in range(rng.randint(4, 7)):
                t += timedelta(minutes=rng.randint(8, 30))
                add(t, user, ip_in("192.0.2", rng), adev, LINUX_UA, "success", False, scen)
        elif scen == "stolen_vpn":
            # Through the corporate VPN egress (Ashburn hosting), new Linux device, user-local night,
            # one MFA prompt approved, then a session that keeps going.
            t = start + timedelta(days=day0, hours=4, minutes=rng.randint(0, 30))
            adev = f"dev-{rng.randrange(16**8):08x}"
            add(t, user, ip_in("203.0.113", rng), adev, LINUX_UA, "success", True, scen)
            for _ in range(rng.randint(6, 9)):
                t += timedelta(minutes=rng.randint(6, 20))
                add(t, user, ip_in("203.0.113", rng), adev, LINUX_UA, "success", False, scen)
        elif scen in ("stuffing", "spray"):
            pool = [n for n in names if n not in planted_users(plan) and n != VPN_USER]
            targets = rng.sample(pool, p.get("accounts", 6))
            blk, ua = ("45.134.22", UA["py"]) if scen == "stuffing" else ("198.18.77", rng.choice(
                [UA["win"], LINUX_UA]))
            for n in targets:
                for _ in range(rng.randint(*p.get("attempts", (1, 2)))):
                    hrs = (3, 3) if scen == "stuffing" else (6, 11)
                    ts = start + timedelta(days=day0, hours=rng.randint(*hrs), minutes=rng.randint(0, 59))
                    add(ts, n, ip_in(blk, rng), "dev-unknown", ua, "failure", False, scen)
        elif scen == "vpn_egress":
            dev, ua = own(user)
            for d in range(DAYS):
                day = start + timedelta(days=d)
                if day.weekday() < 5:
                    for _ in range(np.random.poisson(8)):
                        add(work_time(day, -5, rng), user, ip_in("203.0.113", rng), dev, ua,
                            "success", rng.random() < 0.2, scen)
        elif scen == "vendor":
            for d in sorted(rng.sample(range(DAYS), p.get("visits", 4))):
                day = start + timedelta(days=d)
                for _ in range(rng.randint(4, 9)):
                    add(work_time(day, 1, rng), user, ip_in("198.19.40", rng), "dev-kestrel-01", VENDOR_UA,
                        "success", rng.random() < 0.3, scen)
        elif scen == "relay":
            rdev = f"dev-{rng.randrange(16**8):08x}"
            for d in range(DAYS):
                for _ in range(np.random.poisson(22)):
                    add(start + timedelta(days=d, minutes=rng.randint(0, 1439)), user,
                        ip_in("172.225.10", rng), rdev, UA["ipad"], "success", False, scen)
        elif scen == "cgnat":
            cdev = f"dev-{rng.randrange(16**8):08x}"
            for d in range(DAYS):
                for _ in range(np.random.poisson(10)):
                    blk = "174.230.70" if rng.random() < 0.55 else "174.230.84"
                    add(work_time(start + timedelta(days=d), -5, rng), user, ip_in(blk, rng), cdev,
                        UA["iphone"], "success", False, scen)
        elif scen == "trip":
            dev, ua = own(user)
            blk = rng.choice(["97.118.33", "76.20.117", "73.14.206"])
            for d in (day0, day0 + 1):
                first = True
                for _ in range(np.random.poisson(12)):
                    add(work_time(start + timedelta(days=d), -6, rng), user, ip_in(blk, rng), dev, ua,
                        "success", first, scen)
                    first = False
        elif scen == "shared_svc":
            for d in range(DAYS):
                for _ in range(np.random.poisson(14)):
                    blk = "198.51.101" if rng.random() < 0.5 else "198.51.102"
                    add(work_time(start + timedelta(days=d), -5, rng), user, ip_in(blk, rng),
                        "dev-shared-bill", UA["py"], "success", False, scen)
        elif scen == "scanner":
            for d in range(DAYS):
                day = start + timedelta(days=d)
                if day.weekday() == 2:
                    for _ in range(np.random.poisson(700)):
                        ts = day + timedelta(hours=1, minutes=rng.randint(0, 99))
                        add(ts, user, ip_in("198.51.100", rng), "dev-scanner-02", UA["scan"],
                            "success" if rng.random() < 0.3 else "failure", False, scen)
        elif scen == "geoip":
            dev, ua = own(user)
            for d in rng.sample(range(DAYS), 3):
                for _ in range(2):
                    add(work_time(start + timedelta(days=d), users[user]["tz"], rng), user,
                        ip_in("65.49.200", rng), dev, ua, "success", False, scen)
        elif scen == "new_hire":
            pass  # handled in baseline traffic
        else:
            raise ValueError(scen)

    events = pd.DataFrame(rows)
    cutoff = (start + timedelta(days=DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    events = events[(events.timestamp < cutoff)].copy()
    events["date"] = events.timestamp.str.slice(0, 10)
    sev = {"compromise": 3, "attack_failed": 2, "benign_odd": 1}
    tagged = events[events._scen.notna()].copy()
    tagged["label"] = tagged._scen.map(lambda s: SCENARIOS[s][0])
    tagged["cause"] = tagged._scen.map(lambda s: SCENARIOS[s][1])
    tagged["sev"] = tagged.label.map(sev)
    key = (tagged.sort_values("sev", ascending=False, kind="stable")
                 .drop_duplicates(["user", "date"])
                 [["user", "date", "label", "cause", "_scen"]].rename(columns={"_scen": "scenario"})
                 .sort_values(["date", "user"]).reset_index(drop=True))
    events = (events.drop(columns=["_scen", "date"]).sort_values("timestamp", kind="stable")
                    .reset_index(drop=True))
    return events, key


def planted_users(plan):
    return {u for _, u, _ in plan if u}


def geo_table():
    return pd.DataFrame([{"ip_prefix": f"{p}.0/24", "asn": a, "asn_org": o, "asn_type": t, "country": c,
                          "city": ci, "lat": la, "lon": lo} for p, a, o, t, c, ci, la, lo in ALL_BLOCKS])


def month_plan(rng, i, free):
    """Scenario mix for history month i. Infrastructure recurs; people are drawn from `free` (consumed)."""
    take = lambda: free.pop(rng.randrange(len(free)))  # noqa: E731
    plan = [("vpn_egress", VPN_USER, {}), ("shared_svc", "svc.billing", {}), ("scanner", "svc.vulnscan", {})]
    if i != 2:
        plan.append(("vendor", VENDOR_USER, {"visits": rng.randint(3, 5)}))
    comp = ["cookie_replay", "mfa_fatigue", "cookie_replay", "mfa_fatigue", None, "cookie_replay"][i]
    if comp:
        plan.append((comp, take(), {"day": rng.randint(5, 24)}))
    plan.append(("stuffing" if i % 2 else "spray", None, {"day": rng.randint(3, 26), "accounts": rng.randint(3, 5),
                                                          "attempts": (3, 8) if i % 2 else (1, 2)}))
    for scen in rng.sample(["relay", "cgnat", "trip", "geoip", "new_hire"], 3):
        plan.append((scen, take(), {"day": rng.randint(4, 24)}))
    return plan


def test_plan(rng, free):
    take = lambda: free.pop(rng.randrange(len(free)))  # noqa: E731
    known, novel = take(), take()
    return [("vpn_egress", VPN_USER, {}), ("shared_svc", "svc.billing", {}), ("scanner", "svc.vulnscan", {}),
            ("vendor", VENDOR_USER, {"visits": 4}),
            ("mfa_fatigue", known, {"day": 9}),
            ("stolen_vpn", novel, {"day": 17}),
            ("spray", None, {"day": 12, "accounts": 4, "attempts": (1, 2)}),
            ("trip", take(), {"day": 6}), ("new_hire", take(), {"day": 20}), ("cgnat", take(), {})], known, novel


def cases_from_month(events_raw, key, month, rng, budget=20):
    ev = td.enrich(events_raw, geo_table())
    q = td.build_queue(td.build_features(ev), budget=budget)
    feats = td.build_features(ev).set_index(["user", "date"])
    kmap = {(u, d): (l, s) for u, d, l, s in zip(key.user, key.date, key.label, key.scenario)}
    rows = []
    for u, d in zip(q.user, q.date):
        label, scen = kmap.get((u, d), ("benign_odd", None))
        note = rng.choice(SCENARIOS[scen][2]) if scen and SCENARIOS[scen][2] else DEFAULT_NOTE
        rows.append({"month": month, "user": u, "date": d, "scenario": scen or "noise",
                     "verdict": td.LABEL_MAP[label], "resolution": note,
                     "card": td.alert_card(ev, u, d), "summary": rag.summarise(ev, u, d),
                     **feats.loc[(u, d), td.ENRICHED_COLS].to_dict()})
    return rows


def build_all(seed):
    rng = random.Random(seed)
    free = [n for n in _names() if n != VPN_USER]
    rows = []
    for i, start in enumerate(HISTORY_STARTS):
        plan = month_plan(rng, i, free)
        ev, key = build_month(seed * 100 + i, start, plan)
        rows += cases_from_month(ev, key, start.strftime("%Y-%m"), rng)
    cases = pd.DataFrame(rows)
    cases.insert(0, "case_id", [f"C-{i + 1:03d}" for i in range(len(cases))])
    plan, known, novel = test_plan(rng, free)
    test_events, test_key = build_month(seed * 100 + 99, TEST_START, plan)
    return cases, test_events, test_key, known, novel


def check(cases, test_events, test_key, known, novel):
    ev = td.enrich(test_events, geo_table())
    q = td.build_queue(td.build_features(ev))
    queued = set(q.user)
    for who, what in [(known, "known compromise"), (novel, "novel compromise"), (VENDOR_USER, "vendor")]:
        assert who in queued, f"{what} ({who}) is not in the test queue"


def corpus_texts(data_home=HERE):
    """The texts Worksheet 5.1 embeds, in notebook order: history and test-queue cards and summaries."""
    cases = pd.read_csv(os.path.join(data_home, "case_history.csv"))
    ev = td.load_events(data_home, prefix="rag_")
    q = td.build_queue(td.build_features(ev))
    return {
        "history_card": [rag.strip_header(c) for c in cases.card],
        "history_summary": list(cases.summary),
        "queue_card": [rag.strip_header(td.alert_card(ev, u, d)) for u, d in zip(q.user, q.date)],
        "queue_summary": [rag.summarise(ev, u, d) for u, d in zip(q.user, q.date)],
    }


def write_prepared_embeddings(data_home=HERE):
    model = rag.load_embedder()
    for name, texts in corpus_texts(data_home).items():
        vecs = rag.embed(texts, name, model, data_home).astype(np.float16)
        np.save(os.path.join(data_home, f"rag_{name}_embeddings_prepared.npy"), vecs)
        print(f"rag_{name}_embeddings_prepared.npy  {vecs.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--embeddings", action="store_true", help="only (re)write the prepared embeddings")
    args = ap.parse_args()
    if args.embeddings:
        write_prepared_embeddings()
        raise SystemExit
    cases, test_events, test_key, known, novel = build_all(args.seed)
    check(cases, test_events, test_key, known, novel)
    cases.to_csv(os.path.join(HERE, "case_history.csv"), index=False)
    test_events.to_csv(os.path.join(HERE, "rag_auth_logs.csv"), index=False)
    geo_table().to_csv(os.path.join(HERE, "rag_ip_geo.csv"), index=False)
    test_key.drop(columns="scenario").to_csv(os.path.join(HERE, "rag_ground_truth.csv"), index=False)
    print(f"case_history.csv      {len(cases):>6} cases  {cases.verdict.value_counts().to_dict()}")
    print(f"rag_auth_logs.csv     {len(test_events):>6} events")
    print(f"known compromise: {known}   novel compromise: {novel}")
    write_prepared_embeddings()
