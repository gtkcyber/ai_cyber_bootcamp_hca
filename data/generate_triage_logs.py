#!/usr/bin/env python3
"""
Generate the synthetic authentication data set used by Worksheet 4.1.

Same organisation, same columns and same kind of noise as Worksheet 2.1, but a new
month with new people and a new incident, so the Day 2 answer does not carry over.
Writes three files into the directory this script lives in:

    triage_auth_logs.csv          the raw events a student sees
    triage_ip_geo.csv             IP prefix -> ASN / geo lookup (Day 2's table plus two new prefixes)
    triage_ground_truth.csv       instructor key, revealed when prompts are scored

Event conventions (same columns as Day 2):
    result="failure", mfa_used=True    an MFA push the user rejected or ignored
    result="success", mfa_used=True    a login completed with an MFA prompt
    result="success", mfa_used=False   a login that did not prompt (existing session)

Everything is fictional. The IP ranges, ASNs and user names do not refer to real
networks, organisations or people. The Day 2 files are not touched.

Reseed per cohort with:  python generate_triage_logs.py --seed 7
"""
import argparse
import os
import random
from datetime import timedelta

import numpy as np
import pandas as pd

from generate_auth_logs import BLOCKS, FIRST, LAST, OFFICES, START, DAYS, UA, ip_in, work_time

HERE = os.path.dirname(os.path.abspath(__file__))

DAY2_PLANTED = {"r.okafor", "k.alvarez", "t.brennan", "d.whitfield", "m.delacruz",
                "p.lindqvist", "a.nakamura"}

# New attacker infrastructure (fictional, documentation-style ranges).
NEW_BLOCKS = [
    ("192.0.2",   64999, "Meridian VPS Ltd",  "hosting", "GB", "London",    51.5074,  -0.1278),
    ("198.18.77", 64777, "Vantor Cloud SRL",  "hosting", "RO", "Bucharest", 44.4268,  26.1025),
]
ALL_BLOCKS = BLOCKS + NEW_BLOCKS

VICTIM = "j.moreau"
MFA_DAY = 19
SPRAY_DAY = 13
ATTACKER_DEVICE = "dev-7f3c91aa"
ATTACKER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
SPRAY_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"

# surname slot -> planted handle (one account per surname, as in Day 2)
PLANTED = [("moreau", VICTIM), ("pappas", "e.pappas"), ("reyes", "h.reyes"), ("silva", "w.silva"),
           ("gupta", "b.gupta"), ("keller", "f.keller"), ("joshi", "r.joshi")]

# Scenario intensities, tuned so the default seed gives the alert-queue mix in the spec.
SPRAY_ACCOUNTS = 6
SPRAY_ATTEMPTS = (1, 2)
PUSHES = 9


def build(seed):
    rng = random.Random(seed)
    np.random.seed(seed)

    names = [f"{FIRST[i][0]}.{LAST[i]}" for i in range(50)]
    for surname, handle in PLANTED:
        names[LAST.index(surname)] = handle
    assert len(set(names)) == 50, "duplicate account name"
    names = names + ["svc.billing", "svc.vulnscan"]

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
    # The victim and the traveller need a known home office for the story to read right.
    users[VICTIM].update(office="Nashville", tz=-5)
    users["b.gupta"].update(office="Houston", tz=-5)

    rows = []

    def add(ts, user, ip, device, ua, result="success", mfa=False, cause=None):
        rows.append({
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "user": user, "src_ip": ip, "user_agent": ua, "device_id": device,
            "result": result, "mfa_used": mfa,
            "_label": cause[0] if cause else None,
            "_cause": cause[1] if cause else None,
        })

    C_NEWHIRE = ("benign_odd",
                 "New hire whose account first appears on day 20. Every ASN, city and device is novel because "
                 "there is no history to compare against.")
    HIRE = "r.joshi"

    # ------------------------------------------------------- baseline traffic
    for n, u in users.items():
        if n.startswith("svc."):
            continue
        corp, res, cell = OFFICES[u["office"]][1], OFFICES[u["office"]][2], OFFICES[u["office"]][3]
        home_res = rng.choice(res)
        start_day = 19 if n == HIRE else 0
        for d in range(start_day, DAYS):
            day = START + timedelta(days=d)
            lam = u["rate"] * (0.14 if day.weekday() >= 5 else 1.0)
            first = True
            for _ in range(int(np.random.poisson(max(0.4, lam)))):
                ts = work_time(day, u["tz"], rng, night=rng.random() < 0.04)
                dev, ua = u["devices"][0] if rng.random() < 0.78 else rng.choice(u["devices"])
                if "iPhone" in ua:
                    ip = ip_in(cell, rng)
                elif u["remote"] and rng.random() < 0.7:
                    ip = ip_in(home_res, rng)
                else:
                    ip = ip_in(rng.choice(corp), rng)
                res_ = "success" if rng.random() < 0.965 else "failure"
                cause = C_NEWHIRE if (n == HIRE and d < 23) else None
                add(ts, n, ip, dev, ua, res_, (first and res_ == "success"), cause)
                first = False

    # ------------------------------------------- 1. the real compromise: MFA fatigue
    C_COMP = ("compromise",
              "MFA fatigue. The attacker has the password and sends a burst of MFA pushes from a VPS in London "
              "on a device the user has never used. The user rejects them, then approves one in the middle of "
              "the night, and the attacker keeps using the session without further prompts.")
    for d, start_h, pushes, follow in [(MFA_DAY, 3, PUSHES, 7), (MFA_DAY + 1, 2, 0, 4)]:
        t = START + timedelta(days=d, hours=start_h, minutes=rng.randint(0, 20))
        for _ in range(pushes):
            add(t, VICTIM, ip_in("192.0.2", rng), ATTACKER_DEVICE, ATTACKER_UA, "failure", True, C_COMP)
            t += timedelta(minutes=rng.randint(1, 3), seconds=rng.randint(0, 59))
        if pushes:
            add(t, VICTIM, ip_in("192.0.2", rng), ATTACKER_DEVICE, ATTACKER_UA, "success", True, C_COMP)
        for _ in range(follow):
            t += timedelta(minutes=rng.randint(8, 30), seconds=rng.randint(0, 59))
            add(t, VICTIM, ip_in("192.0.2", rng), ATTACKER_DEVICE, ATTACKER_UA, "success", False, C_COMP)

    # ---------------------------------------------------- 2. VPN egress (new user)
    C_VPN = ("benign_odd",
             "Corporate VPN egress. Traffic leaves a hosting ASN in Ashburn while the user works in Houston, "
             "so the implied velocity is permanently impossible.")
    vpn = "e.pappas"
    vdev, vua = users[vpn]["devices"][0]
    for d in range(DAYS):
        day = START + timedelta(days=d)
        if day.weekday() >= 5:
            continue
        for _ in range(np.random.poisson(8)):
            add(work_time(day, -5, rng), vpn, ip_in("203.0.113", rng), vdev, vua,
                "success", rng.random() < 0.2, C_VPN)

    # ------------------------------------------------- 3. tablet behind a privacy relay
    C_RELAY = ("benign_odd",
               "Tablet mail client polling through a privacy relay. Round-the-clock events that geolocate to "
               "Chicago rather than the user's office.")
    relay = "h.reyes"
    rdev = f"dev-{rng.randrange(16**8):08x}"
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(24)):
            add(day + timedelta(minutes=rng.randint(0, 1439)), relay, ip_in("172.225.10", rng), rdev,
                UA["ipad"], "success", False, C_RELAY)

    # ------------------------------------------------------- 4. carrier NAT flapping
    C_CGNAT = ("benign_odd",
               "Phone on a carrier NAT whose address pool geolocates to Nashville or Atlanta at random.")
    cg = "w.silva"
    cdev = f"dev-{rng.randrange(16**8):08x}"
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(10)):
            blk = "174.230.70" if rng.random() < 0.55 else "174.230.84"
            add(work_time(day, -5, rng), cg, ip_in(blk, rng), cdev, UA["iphone"], "success", False, C_CGNAT)

    # ------------------------------------------------------- 5. business trip to Chicago
    C_TRIP = ("benign_odd",
              "Genuine business travel from Houston to Chicago, working from a hotel connection. Novel city and "
              "ASN, but on the user's own laptop with a normal MFA prompt.")
    trip = "b.gupta"
    tdev, tua = users[trip]["devices"][0]
    for d in (7, 8):
        day = START + timedelta(days=d)
        first = True
        for _ in range(np.random.poisson(12)):
            add(work_time(day, -6, rng), trip, ip_in("97.118.33", rng), tdev, tua, "success", first, C_TRIP)
            first = False

    # --------------------------------------------------- 6. shared service account
    C_SHARED = ("benign_odd",
                "Billing service account driven from both the Houston and Denver offices at the same time. "
                "Permanent impossible travel, entirely routine.")
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(np.random.poisson(14)):
            blk = "198.51.101" if rng.random() < 0.5 else "198.51.102"
            add(work_time(day, -5, rng), "svc.billing", ip_in(blk, rng), "dev-shared-bill", UA["py"],
                "success", False, C_SHARED)

    # ------------------------------------------------------------ 7. vulnerability scan
    C_SCAN = ("benign_odd",
              "Authenticated vulnerability scan every Wednesday at 01:00 from the Nashville office. Hundreds of "
              "events, most of them failures.")
    for d in range(DAYS):
        day = START + timedelta(days=d)
        if day.weekday() != 2:
            continue
        for _ in range(np.random.poisson(700)):
            ts = day + timedelta(hours=1, minutes=rng.randint(0, 99), seconds=rng.randint(0, 59))
            add(ts, "svc.vulnscan", ip_in("198.51.100", rng), "dev-scanner-02", UA["scan"],
                "success" if rng.random() < 0.3 else "failure", False, C_SCAN)

    # -------------------------------------------------------------- 8. bad geo-IP block
    C_GEOIP = ("benign_odd",
               "An ISP block with no city-level geo data, so the provider returns the geographic centre of the "
               "United States. The user never left home.")
    geo_user = "f.keller"
    gdev, gua = users[geo_user]["devices"][0]
    for d in (5, 16, 26):
        day = START + timedelta(days=d)
        for _ in range(2):
            add(work_time(day, users[geo_user]["tz"], rng), geo_user, ip_in("65.49.200", rng), gdev, gua,
                "success", False, C_GEOIP)

    # ---------------------------------------------------- 9. password spray that fails
    C_SPRAY = ("attack_failed",
               "Password spray from a hosting ASN in Bucharest. One or two guesses per account against several accounts, "
               "spread over the morning to stay under lockout thresholds. Every attempt fails.")
    special = {h for _, h in PLANTED}
    targets = rng.sample([n for n in names if not n.startswith("svc.") and n not in special], SPRAY_ACCOUNTS)
    day = START + timedelta(days=SPRAY_DAY)
    for n in targets:
        for _ in range(rng.randint(*SPRAY_ATTEMPTS)):
            ts = day + timedelta(hours=rng.randint(6, 11), minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
            add(ts, n, ip_in("198.18.77", rng), "dev-unknown", SPRAY_UA, "failure", False, C_SPRAY)

    # ------------------------------------------------------------ assemble the files
    events = pd.DataFrame(rows)
    cutoff = (START + timedelta(days=DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    events = events[events.timestamp < cutoff].copy()
    events["date"] = events.timestamp.str.slice(0, 10)

    SEVERITY = {"compromise": 3, "attack_failed": 2, "benign_odd": 1}
    tagged = events[events._label.notna()].copy()
    tagged["sev"] = tagged._label.map(SEVERITY)
    key = (tagged.sort_values("sev", ascending=False, kind="stable")
                 .drop_duplicates(subset=["user", "date"])
                 .rename(columns={"_label": "label", "_cause": "cause"})
           [["user", "date", "label", "cause"]]
           .sort_values(["date", "user"]).reset_index(drop=True))

    events = (events.drop(columns=["_label", "_cause", "date"])
                    .sort_values("timestamp", kind="stable").reset_index(drop=True))
    geo = pd.DataFrame(
        [{"ip_prefix": f"{p}.0/24", "asn": a, "asn_org": o, "asn_type": t,
          "country": c, "city": ci, "lat": la, "lon": lo} for p, a, o, t, c, ci, la, lo in ALL_BLOCKS])
    return events, geo, key


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=33)
    args = ap.parse_args()
    events, geo, key = build(args.seed)
    events.to_csv(os.path.join(HERE, "triage_auth_logs.csv"), index=False)
    geo.to_csv(os.path.join(HERE, "triage_ip_geo.csv"), index=False)
    key.to_csv(os.path.join(HERE, "triage_ground_truth.csv"), index=False)
    print(f"triage_auth_logs.csv     {len(events):>7,} events, {events.user.nunique()} users")
    print(f"triage_ip_geo.csv        {len(geo):>7,} prefixes")
    print(f"triage_ground_truth.csv  {len(key):>7,} labelled user-days "
          f"({(key.label == 'compromise').sum()} compromise)")
