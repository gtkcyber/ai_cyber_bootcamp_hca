"""
Provided helpers for Worksheet 4.1: turn LLM replies into labels and score them against the
answer key, the same way you scored detectors in Worksheet 2.1.
"""
import json
import re

import pandas as pd

LABELS = ("compromise", "attack_failed", "benign")
_ALIASES = {"benign_odd": "benign"}


def normalise_label(x):
    """Map a model's label onto LABELS. Anything else is 'unparsed' ('error' passes through)."""
    if not isinstance(x, str):
        return "unparsed"
    x = x.strip().lower().replace("-", "_").replace(" ", "_")
    if x == "error":
        return "error"
    x = _ALIASES.get(x, x)
    return x if x in LABELS else "unparsed"


def parse_json_reply(text):
    """Return the first JSON object in a reply (code fences and chatter around it are ignored), or None."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def label_from_text(text):
    """A deliberately naive way to score a free-text answer: exactly one label word, or 'unparsed'."""
    if not isinstance(text, str):
        return "unparsed"
    found = {l for l in LABELS if re.search(rf"\b{l}\b", text.lower())}
    return found.pop() if len(found) == 1 else "unparsed"


def _pred_label(p):
    if isinstance(p, dict):
        return normalise_label(p.get("label"))
    return normalise_label(p)


def score(preds, queue, truth, version="", show=True):
    """Score {(user, date): label or reply dict} over the queue. Leads with: was the compromise caught?"""
    keys = list(zip(queue.user, queue.date))
    y_true = [truth.get(k, "benign") for k in keys]
    y_pred = [_pred_label(preds.get(k)) for k in keys]
    n_comp = y_true.count("compromise")
    caught = sum(t == p == "compromise" for t, p in zip(y_true, y_pred))
    majority = max(set(y_true), key=y_true.count)
    cols = list(LABELS) + [c for c in ("unparsed", "error") if c in y_pred]
    confusion = (pd.crosstab(pd.Series(y_true, name="truth"), pd.Series(y_pred, name="predicted"))
                 .reindex(index=list(LABELS), columns=cols, fill_value=0))
    s = {
        "version": version,
        "compromise_caught": f"{caught}/{n_comp}",
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(keys),
        "majority_baseline": y_true.count(majority) / len(keys),
        "unparsed": sum(p in ("unparsed", "error") for p in y_pred),
        "confusion": confusion,
    }
    if show:
        print(f"[{version}] compromise caught: {s['compromise_caught']}")
        print(f"accuracy {s['accuracy']:.0%}  (always saying '{majority}' would score "
              f"{s['majority_baseline']:.0%})   unparsed/error: {s['unparsed']}\n")
        print(confusion.to_string())
    return s


def check_evidence(reply, card):
    """Evidence items whose value does not appear anywhere in the card: things the model made up."""
    items = (reply or {}).get("evidence") or []
    norm = lambda x: " ".join(str(x).lower().split())  # ignore differences in spacing
    text = norm(card)
    return [e for e in items if isinstance(e, dict) and norm(e.get("value", "")) not in text]


def add_result(table, s):
    """Append a score() result to a running list and return it as a DataFrame (one row per prompt version)."""
    table.append({k: v for k, v in s.items() if k != "confusion"})
    return pd.DataFrame(table)
