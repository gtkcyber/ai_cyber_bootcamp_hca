"""
Provided helpers for Worksheet 5.1: turn alerts into text worth embedding, embed it, retrieve the
most similar closed cases, and measure how good the retrieval is.
"""
import os

import numpy as np

MODEL_NAME = "paraphrase-MiniLM-L6-v2"


# ------------------------------------------------------------------------------- what to embed

def strip_header(card):
    """The card without its first line (user name and date), so retrieval matches behaviour, not identity."""
    return card.split("\n", 1)[1] if "\n" in card else card


def summarise(events, user, date):
    """A short plain-English description of one user-day's behaviour. No user names, no dates."""
    today = events[(events.user == user) & (events.date == date)].sort_values("timestamp", kind="stable")
    before = events[(events.user == user) & (events.date < date)]
    if today.empty:
        return "no activity"
    n_ok, n_fail = int(today.success.sum()), int((~today.success).sum())
    parts = [f"{n_ok} successful and {n_fail} failed logins"]

    seen_asn, seen_dev = set(before.asn), set(before.device_id)
    for (org, typ, country), grp in today.groupby(["asn_org", "asn_type", "country"], sort=False):
        new = "" if before.empty or grp.asn.iloc[0] in seen_asn else ", a network never seen for this account"
        res = f"{int(grp.success.sum())} succeeded, {int((~grp.success).sum())} failed"
        parts.append(f"from {org} ({typ} network in {country}{new}): {res}")

    new_devs = [d for d in today.device_id.unique() if d not in seen_dev]
    if before.empty:
        parts.append("the account has no earlier history")
    elif new_devs:
        uas = today[today.device_id.isin(new_devs)].user_agent.iloc[0]
        parts.append(f"{len(new_devs)} device(s) never seen before ({_ua_kind(uas)})")
    else:
        parts.append("only devices this account has used before")

    mfa = today[today.mfa_used]
    if len(mfa):
        rejected = int((~mfa.success).sum())
        parts.append(f"MFA prompted {len(mfa)} times" + (f", {rejected} of them failed" if rejected else ""))
        seq = today.reset_index(drop=True)
        fails = seq[(~seq.success) & seq.mfa_used]
        if len(fails) >= 3:
            later_ok = seq[(seq.index > fails.index[-1]) & seq.success & seq.mfa_used]
            if len(later_ok):
                parts.append("a burst of failed MFA prompts was followed by an approved one")
    else:
        parts.append("no MFA prompts")

    if not before.empty:
        h = before.timestamp.dt.hour
        lo, hi = h.quantile(0.1), h.quantile(0.9)
        outside = (~today.timestamp.dt.hour.between(lo, hi)).mean()
        if outside > 0.5:
            parts.append("mostly outside the account's usual hours")
    if today.user_agent.str.contains("python|AssetScan|Connect/", case=False).any():
        parts.append("an automated or tool user agent")
    if today.kmh.max() > 900:
        parts.append("implied travel speed is impossible")
    return "; ".join(parts) + "."


def _ua_kind(ua):
    ua = str(ua)
    for key, name in [("iPhone", "iPhone"), ("iPad", "iPad"), ("Windows", "Windows browser"),
                      ("Macintosh", "Mac browser"), ("Linux", "Linux browser"), ("python", "Python script")]:
        if key in ua:
            return name
    return ua.split("/")[0]


# --------------------------------------------------------------------------------- embeddings

def load_embedder():
    """Load the Day 3 embedding model, or return None (then embed() uses prepared vectors)."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME, device="cpu")
        model.encode(["check"])
        return model
    except Exception as e:  # noqa: BLE001
        print(f"Embedding model unavailable ({type(e).__name__}). Using prepared embeddings instead.")
        return None


def embed(texts, name, model, data_home):
    """Embed texts with the model, or load data/rag_{name}_embeddings_prepared.npy when model is None."""
    if model is not None:
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    path = os.path.join(data_home, f"rag_{name}_embeddings_prepared.npy")
    vecs = np.load(path).astype(np.float32)
    assert len(vecs) == len(texts), f"{path} has {len(vecs)} rows, expected {len(texts)}"
    return vecs


# ---------------------------------------------------------------------------------- retrieval

def retrieve(queries, corpus, k=5):
    """Cosine similarity top-k. Returns (indices, similarities), each shaped (n_queries, k)."""
    q = np.asarray(queries, dtype=np.float32)
    c = np.asarray(corpus, dtype=np.float32)
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    c = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-9, None)
    k = int(min(max(k, 1), len(c)))
    sims = q @ c.T
    idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(sims, idx, axis=1)


def neighbour_scores(idx, corpus_verdicts, true_verdicts):
    """agreement: share of neighbours with the alert's true verdict. knn_accuracy: majority vote is right."""
    corpus_verdicts = np.asarray(corpus_verdicts)
    agree, correct = [], []
    for row, truth in zip(idx, true_verdicts):
        v = corpus_verdicts[row]
        agree.append((v == truth).mean())
        vals, counts = np.unique(v, return_counts=True)
        correct.append(vals[np.argmax(counts)] == truth)
    return {"agreement": float(np.mean(agree)), "knn_accuracy": float(np.mean(correct))}


def majority(verdicts):
    vals, counts = np.unique(np.asarray(verdicts), return_counts=True)
    return vals[np.argmax(counts)]


# ------------------------------------------------------------------------------------ prompts

def format_cases(cases):
    """Render retrieved closed cases for a prompt: id, verdict, analyst note and behaviour summary."""
    blocks = []
    for r in cases.itertuples():
        blocks.append(f"CASE {r.case_id}  verdict={r.verdict}\n  behaviour: {r.summary}\n"
                      f"  analyst note: {r.resolution}")
    return "\n\n".join(blocks)


def check_citations(reply, retrieved_ids):
    """How many case IDs the model cited, and any it cited that were never retrieved (invented)."""
    cited = reply.get("cited_cases", []) if isinstance(reply, dict) else []
    cited = [str(c) for c in (cited or [])]
    return {"cited": len(cited), "invented": [c for c in cited if c not in set(retrieved_ids)],
            "none_cited": len(cited) == 0}
