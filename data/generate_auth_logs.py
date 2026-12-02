#!/usr/bin/env python3
"""
Generate the synthetic authentication data set used by Worksheet 2.1.

Writes three files into the directory this script lives in:

    auth_logs.csv          the raw events a student sees
    ip_geo.csv             a static IP prefix -> ASN / geo lookup table
    auth_ground_truth.csv  instructor key, revealed in Part 3

Everything is fictional. The IP ranges, ASNs and user names do not refer to
real networks, organisations or people.

Reseed per cohort with:  python generate_auth_logs.py --seed 7
"""
import argparse
import os
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

START = datetime(2026, 10, 1, tzinfo=timezone.utc)
DAYS = 30

# ---------------------------------------------------------------- geo table
# prefix, asn, asn_org, asn_type, country, city, lat, lon
BLOCKS = [
    ("198.51.100", 64501, "Memorial Health Corporate", "corporate", "US", "Nashville",   36.1627,  -86.7816),
    ("198.51.101", 64501, "Memorial Health Corporate", "corporate", "US", "Houston",     29.7604,  -95.3698),
    ("198.51.102", 64501, "Memorial Health Corporate", "corporate", "US", "Denver",      39.7392, -104.9903),

    ("68.44.12",   7922,  "Cumberland Broadband",      "residential", "US", "Nashville", 36.1447,  -86.8027),
    ("68.44.19",   7922,  "Cumberland Broadband",      "residential", "US", "Nashville", 36.2087,  -86.7211),
    ("71.92.140",  7922,  "Cumberland Broadband",      "residential", "US", "Franklin",  35.9251,  -86.8689),
    ("24.61.88",   20001, "Gulf Coast Cable",          "residential", "US", "Houston",   29.7199,  -95.4012),
    ("24.61.93",   20001, "Gulf Coast Cable",          "residential", "US", "Katy",      29.7858,  -95.8245),
    ("73.14.206",  33657, "Front Range Fiber",         "residential", "US", "Denver",    39.7098, -104.9560),
    ("97.118.33",  22773, "Lakeshore Telecom",         "residential", "US", "Chicago",   41.8781,  -87.6298),
    ("76.20.117",  11427, "Sonoran Networks",          "residential", "US", "Phoenix",   33.4484, -112.0740),

    ("174.230.70", 6167,  "Vantage Mobility LTE",      "cellular", "US", "Nashville",    36.1627,  -86.7816),
    ("174.230.84", 6167,  "Vantage Mobility LTE",      "cellular", "US", "Atlanta",      33.7490,  -84.3880),
    ("107.77.215", 20057, "Summit Wireless LTE",       "cellular", "US", "Memphis",      35.1495,  -90.0490),

    ("203.0.113",  14618, "Cloudspan Hosting",         "hosting", "US", "Ashburn",       39.0437,  -77.4875),
    ("172.225.10", 714,   "Orchard Private Relay",     "relay",   "US", "Chicago",       41.8781,  -87.6298),
    ("185.220.44", 24940, "Nordkern Server GmbH",      "hosting", "DE", "Frankfurt",     50.1109,    8.6821),
    ("45.134.22",  60781, "Polder Datacenters BV",     "hosting", "NL", "Amsterdam",     52.3676,    4.9041),
    ("65.49.200",  7018,  "Heartland Legacy Telco",    "residential", "US", "Unknown (US default)", 39.8283, -98.5795),
]

GEO = {b[0]: b for b in BLOCKS}

OFFICES = {
    "Nashville": (-5, ["198.51.100"], ["68.44.12", "68.44.19", "71.92.140"], "174.230.70"),
    "Houston":   (-5, ["198.51.101"], ["24.61.88", "24.61.93"],              "107.77.215"),
    "Denver":    (-6, ["198.51.102"], ["73.14.206"],                         "174.230.70"),
}

UA = {
    "win":    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "mac":    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/18.1",
    "iphone": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148",
    "ipad":   "Mozilla/5.0 (iPad; CPU OS 18_1 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148",
    "py":     "python-requests/2.32.3",
    "scan":   "Mozilla/5.0 (compatible; AssetScan/4.2; +http://internal/scanner)",
}

FIRST = ["alice", "ben", "carla", "david", "elena", "frank", "grace", "hassan", "irene", "jamal",
         "kate", "luis", "maya", "noah", "olivia", "paul", "quinn", "rosa", "sam", "tara",
         "umar", "vera", "wes", "ximena", "yusuf", "zoe", "adam", "bianca", "chen", "dana",
         "eli", "farah", "gus", "hana", "ian", "jade", "kyle", "lena", "marco", "nadia",
         "omar", "petra", "raj", "sofia", "tom", "ursula", "viktor", "wendy", "yara", "zane"]
LAST = ["abbott", "barnes", "chen", "dawson", "ellis", "fischer", "garcia", "hughes", "ibrahim",
        "jensen", "kowalski", "laurent", "mensah", "novak", "oyelaran", "pereira", "quigley",
        "rossi", "sandoval", "tanaka", "ueda", "vargas", "walsh", "xu", "yilmaz", "zhang",
        "ahmed", "bauer", "cortez", "duval", "eriksen", "flores", "gupta", "haddad", "ingram",
        "joshi", "keller", "lindqvist", "moreau", "nakamura", "okafor", "pappas", "reyes",
        "silva", "thorne", "ulrich", "vance", "whitfield", "yoon", "zielinski"]


def ip_in(prefix, rng):
    return f"{prefix}.{rng.randint(2, 250)}"


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def work_time(day, tz_offset, rng, night=False):
    """A UTC timestamp inside day, shaped like a local working day."""
    if night:
        local_h = rng.choice([0, 1, 2, 3, 22, 23])
    else:
        local_h = int(min(23, max(5, rng.gauss(12.5, 2.6))))
    local_m = rng.randint(0, 59)
    return day + timedelta(hours=local_h - tz_offset, minutes=local_m, seconds=rng.randint(0, 59))


def build(seed):
    rng = random.Random(seed)
    np.random.seed(seed)

    # ------------------------------------------------------------ population
    # One account per surname. The planted cases replace the account that already
    # owns that surname, so no two accounts share one (two "okafor" logins in a
    # triage exercise is a trap, not a lesson).
    names = [f"{FIRST[i][0]}.{LAST[i]}" for i in range(50)]
    for surname, handle in [("okafor", "r.okafor"), ("whitfield", "d.whitfield"),
                            ("nakamura", "a.nakamura"), ("lindqvist", "p.lindqvist"),
                            ("ibrahim", "k.alvarez"), ("ulrich", "t.brennan"),
                            ("mensah", "m.delacruz")]:
        names[LAST.index(surname)] = handle
    assert len(set(names)) == 50, "duplicate account name"
    names = names + ["svc.reporting", "svc.scanner"]

    users = {}
    for n in names:
        office = rng.choice(list(OFFICES))
        users[n] = {
            "office": office,
            "tz": OFFICES[office][0],
            "remote": rng.random() < 0.35,
            "devices": [(f"dev-{rng.randrange(16**8):08x}", UA[rng.choice(['win', 'mac'])])],
            "rate": max(6, rng.gauss(21, 7)),
        }
        if rng.random() < 0.6:
            users[n]["devices"].append((f"dev-{rng.randrange(16**8):08x}", UA["iphone"]))

    rows = []
    C_NEWHIRE = ("benign_odd",
                 "New hire whose account first appears on day 22. Every ASN, city and device is novel for "
                 "this user because there is no history to compare against, so novelty features fire on "
                 "all of it.")

    def add(ts, user, ip, device, ua, result="success", mfa=False, cause=None):
        rows.append({
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "user": user,
            "src_ip": ip,
            "user_agent": ua,
            "device_id": device,
            "result": result,
            "mfa_used": mfa,
            "_label": cause[0] if cause else None,
            "_cause": cause[1] if cause else None,
        })

    # ------------------------------------------------------- baseline traffic
    for n, u in users.items():
        if n.startswith("svc."):
            continue
        corp, res, cell = OFFICES[u["office"]][1], OFFICES[u["office"]][2], OFFICES[u["office"]][3]
        home_res = rng.choice(res)
        start_day = 0
        if n == "a.nakamura":
            start_day = 21                      # new hire, first week only
        for d in range(start_day, DAYS):
            day = START + timedelta(days=d)
            weekend = day.weekday() >= 5
            lam = u["rate"] * (0.14 if weekend else 1.0)
            k = np.random.poisson(max(0.4, lam))
            first = True
            for _ in range(int(k)):
                ts = work_time(day, u["tz"], rng, night=rng.random() < 0.04)
                dev, ua = u["devices"][0] if rng.random() < 0.78 else rng.choice(u["devices"])
                if "iPhone" in ua:
                    ip = ip_in(cell, rng)
                elif u["remote"] and rng.random() < 0.7:
                    ip = ip_in(home_res, rng)
                else:
                    ip = ip_in(rng.choice(corp), rng)
                res_ = "success" if rng.random() < 0.965 else "failure"
                cause = C_NEWHIRE if (n == "a.nakamura" and d < 25) else None
                add(ts, n, ip, dev, ua, res_, (first and res_ == "success"), cause)
                first = False

    # -------------------------------------------------- 1. the real compromise
    # Stolen session cookie replayed from a hosting provider in Frankfurt.
    # Same device_id and user agent as the victim, succeeds, never prompts MFA,
    # and only twelve events, so volume-based detectors barely notice.
    C_COMP = ("compromise",
              "Session cookie theft. A stolen token is replayed from a hosting ASN in Frankfurt using the "
              "victim's own device_id and user agent. Every attempt succeeds and none of them prompts for "
              "MFA, because replaying a live session never re-triggers authentication.")
    victim = "r.okafor"
    vdev, vua = users[victim]["devices"][0]
    for d in (17, 18):
        day = START + timedelta(days=d)
        for h in (23, 0, 1, 2, 3, 4):
            ts = day + timedelta(hours=h, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
            add(ts, victim, ip_in("185.220.44", rng), vdev, vua, "success", False, C_COMP)

    # ------------------------------------------------------- 2. VPN concentrator
    C_VPN = ("benign_odd",
             "Corporate VPN egress. Traffic leaves a hosting ASN in Ashburn while the user sits in Nashville, "
             "so the implied velocity is permanently impossible.")
    vpn_user = "k.alvarez"
    vdev2, vua2 = users[vpn_user]["devices"][0]
    for d in range(DAYS):
        day = START + timedelta(days=d)
        if day.weekday() >= 5:
            continue
        for _ in range(np.random.poisson(9)):
            add(work_time(day, -5, rng), vpn_user, ip_in("203.0.113", rng), vdev2, vua2,
                "success", rng.random() < 0.2, C_VPN)

    # --------------------------------------------- 3. iPad behind a private relay
    C_RELAY = ("benign_odd",
               "Tablet mail client polling through a privacy relay. Very high event count, round the clock, "
               "and it geolocates to Chicago rather than the user's office.")
    relay_user = "t.brennan"
    rdev = f"dev-{rng.randrange(16**8):08x}"
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(28)):
            ts = day + timedelta(minutes=rng.randint(0, 1439))
            add(ts, relay_user, ip_in("172.225.10", rng), rdev, UA["ipad"], "success", False, C_RELAY)

    # ------------------------------------------------- 4. carrier NAT flapping
    C_CGNAT = ("benign_odd",
               "Phone on a carrier NAT whose address pool geolocates to Nashville or Atlanta at random, "
               "flipping several times an hour.")
    cg_user = "d.whitfield"
    cdev, cua = f"dev-{rng.randrange(16**8):08x}", UA["iphone"]
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(11)):
            blk = "174.230.70" if rng.random() < 0.55 else "174.230.84"
            add(work_time(day, -5, rng), cg_user, ip_in(blk, rng), cdev, cua, "success", False, C_CGNAT)

    # ----------------------------------------------------- 5. real business trip
    C_TRIP = ("benign_odd",
              "Genuine business travel to Denver. Novel city and ASN for this user, but the implied velocity "
              "is about 700 km/h, which is an airliner rather than an impossibility.")
    trip_user = "m.delacruz"
    tdev, tua = users[trip_user]["devices"][0]
    for d, blk, tz in [(9, "198.51.102", -6), (10, "198.51.102", -6), (11, "73.14.206", -6)]:
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(14)):
            add(work_time(day, tz, rng), trip_user, ip_in(blk, rng), tdev, tua,
                "success", rng.random() < 0.3, C_TRIP)

    # ------------------------------------------------- 6. shared service account
    C_SHARED = ("benign_odd",
                "One service account driven by two admins, in Nashville and Houston, at the same time. "
                "Permanent impossible travel, entirely routine.")
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(16)):
            blk = "198.51.100" if rng.random() < 0.5 else "198.51.101"
            add(work_time(day, -5, rng), "svc.reporting", ip_in(blk, rng),
                "dev-shared-rpt", UA["py"], "success", False, C_SHARED)

    # ---------------------------------------------------------- 7. asset scanner
    C_SCAN = ("benign_odd",
              "Authenticated vulnerability scan. Thousands of events and a majority of failures, every "
              "Tuesday at 02:00. The largest count outlier in the data by a wide margin.")
    for d in range(DAYS):
        day = START + timedelta(days=d)
        if day.weekday() != 1:
            continue
        for _ in range(np.random.poisson(900)):
            ts = day + timedelta(hours=2, minutes=rng.randint(0, 119), seconds=rng.randint(0, 59))
            add(ts, "svc.scanner", ip_in("198.51.100", rng), "dev-scanner-01", UA["scan"],
                "success" if rng.random() < 0.35 else "failure", False, C_SCAN)

    # ------------------------------------------------------ 8. bad geo-IP block
    C_GEOIP = ("benign_odd",
               "An ISP block with no city-level geo data, so the provider returns the geographic centre of "
               "the United States. The user never left Nashville.")
    geo_user = "p.lindqvist"
    gdev, gua = users[geo_user]["devices"][0]
    for d in (4, 14, 25):
        day = START + timedelta(days=d)
        for _ in range(2):
            add(work_time(day, -5, rng), geo_user, ip_in("65.49.200", rng), gdev, gua,
                "success", False, C_GEOIP)

    # --------------------------------- 9. credential stuffing that never lands
    C_STUFF = ("attack_failed",
               "Credential stuffing from a hosting ASN in Amsterdam. Fourteen accounts are sprayed within "
               "one hour and every single attempt fails. This is a real attack that did not succeed: one "
               "campaign, worth a report, not an incident.")
    planted = {"r.okafor", "k.alvarez", "t.brennan", "d.whitfield", "m.delacruz",
               "p.lindqvist", "a.nakamura"}
    stuff_targets = rng.sample(
        [n for n in names if not n.startswith("svc.") and n not in planted], 14)
    day = START + timedelta(days=23)
    for n in stuff_targets:
        for _ in range(rng.randint(3, 9)):
            ts = day + timedelta(hours=3, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
            add(ts, n, ip_in("45.134.22", rng), "dev-unknown", UA["py"], "failure", False, C_STUFF)

    # ------------------------------------------------- assemble the three files
    events = pd.DataFrame(rows)
    # Overnight activity can be scheduled past the end of the window. Drop the
    # few hours of spill so the data is exactly DAYS whole calendar days and the
    # last day is not a partial outlier.
    cutoff = (START + timedelta(days=DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    events = events[events.timestamp < cutoff].copy()
    events["date"] = events.timestamp.str.slice(0, 10)

    # The answer key is derived from the dates events actually landed on, not the
    # dates the scenarios above intended. Overnight activity crosses midnight.
    SEVERITY = {"compromise": 3, "attack_failed": 2, "benign_odd": 1}
    tagged = events[events._label.notna()].copy()
    tagged["sev"] = tagged._label.map(SEVERITY)
    key = (tagged.sort_values("sev", ascending=False)
                 .drop_duplicates(subset=["user", "date"])
                 .rename(columns={"_label": "label", "_cause": "cause"})
           [["user", "date", "label", "cause"]]
           .sort_values(["date", "user"]).reset_index(drop=True))

    events = (events.drop(columns=["_label", "_cause", "date"])
                    .sort_values("timestamp").reset_index(drop=True))
    geo = pd.DataFrame(
        [{"ip_prefix": f"{p}.0/24", "asn": a, "asn_org": o, "asn_type": t,
          "country": c, "city": ci, "lat": la, "lon": lo} for p, a, o, t, c, ci, la, lo in BLOCKS])
    return events, geo, key


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=33)
    args = ap.parse_args()
    events, geo, key = build(args.seed)
    events.to_csv(os.path.join(HERE, "auth_logs.csv"), index=False)
    geo.to_csv(os.path.join(HERE, "ip_geo.csv"), index=False)
    key.to_csv(os.path.join(HERE, "auth_ground_truth.csv"), index=False)
    print(f"auth_logs.csv          {len(events):>7,} events, {events.user.nunique()} users")
    print(f"ip_geo.csv             {len(geo):>7,} prefixes")
    print(f"auth_ground_truth.csv  {len(key):>7,} labelled user-days "
          f"({(key.label == 'compromise').sum()} compromise)")
