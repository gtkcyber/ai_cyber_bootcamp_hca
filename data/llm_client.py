"""
Provided LLM client for Worksheet 4.1: one small `ask()` function over Google Cloud Vertex AI.

It talks to whichever model family your GCP project can reach:
    gemini         Gemini on Vertex AI, through the google-genai SDK
    claude-vertex  Claude on Vertex AI (Model Garden), through anthropic.AnthropicVertex

Authentication is Application Default Credentials: run `gcloud auth application-default login`
on a laptop, or nothing at all inside Vertex AI Workbench / Colab Enterprise. No API keys.

Every answer is cached on disk, so re-running a cell costs nothing. With USE_PREPARED the
reference answers shipped with the lab are returned instead of calling any model.
"""
import hashlib
import json
import os
import time

import pandas as pd

# Model IDs to try, in order. Check the Vertex AI Model Garden for newer ones.
CANDIDATE_MODELS = {
    "gemini": ["gemini-2.5-flash", "gemini-2.5-pro"],
    "claude-vertex": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
}
# Instructor-only development backend (direct Anthropic API). Enabled by TRIAGE_DEV_BACKEND=claude-api.
_DEV_MODELS = {"claude-api": ["claude-haiku-5-5"]}

MAX_OUTPUT_TOKENS = 8000
_RETRIES = 4
_SLEEP = 2.0

PROVIDER = None
MODEL = None
RECORDED = {}
USAGE = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
_CFG = {"project_id": None, "region": None, "use_prepared": False, "prepared": {}, "cache_dir": None}
_CLIENTS = {}
_NOTICED = set()


class LLMError(RuntimeError):
    pass


def configure(project_id, region, use_prepared, prepared_path, cache_dir):
    """Set the GCP project/region, the prepared-answers switch, and where to cache responses."""
    _CFG.update(project_id=project_id, region=region or "global", use_prepared=bool(use_prepared),
                cache_dir=cache_dir or None, prepared={})
    _CLIENTS.clear()
    _NOTICED.clear()
    if use_prepared:
        if not prepared_path or not os.path.exists(prepared_path):
            raise LLMError(f"USE_PREPARED is on but {prepared_path!r} was not found.")
        with open(prepared_path) as f:
            _CFG["prepared"] = json.load(f)


# ------------------------------------------------------------------------------------ backends
# Each backend: (model, system, prompt, json_schema, temperature) -> (text, input_tokens, output_tokens)

def _gemini(model, system, prompt, schema, temperature):
    from google import genai
    from google.genai import types
    if "gemini" not in _CLIENTS:
        _CLIENTS["gemini"] = genai.Client(vertexai=True, project=_CFG["project_id"],
                                          location=_CFG["region"])
    config = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                         max_output_tokens=MAX_OUTPUT_TOKENS)
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = schema
    resp = _CLIENTS["gemini"].models.generate_content(model=model, contents=prompt, config=config)
    u = resp.usage_metadata
    return resp.text, (u.prompt_token_count or 0), (u.candidates_token_count or 0)


def _claude(client, model, system, prompt, schema):
    # Current Claude models reject a non-default temperature, so it is not sent.
    kwargs = dict(model=model, max_tokens=MAX_OUTPUT_TOKENS,
                  messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": "low"})
    if system:
        kwargs["system"] = system
    if schema is not None:
        kwargs["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    resp = client.messages.create(**kwargs)
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, resp.usage.input_tokens, resp.usage.output_tokens


def _claude_vertex(model, system, prompt, schema, temperature):
    from anthropic import AnthropicVertex
    if "claude-vertex" not in _CLIENTS:
        _CLIENTS["claude-vertex"] = AnthropicVertex(project_id=_CFG["project_id"], region=_CFG["region"])
    return _claude(_CLIENTS["claude-vertex"], model, system, prompt, schema)


def _claude_api(model, system, prompt, schema, temperature):
    from anthropic import Anthropic
    if "claude-api" not in _CLIENTS:
        _CLIENTS["claude-api"] = Anthropic()
    return _claude(_CLIENTS["claude-api"], model, system, prompt, schema)


_BACKENDS = {"gemini": _gemini, "claude-vertex": _claude_vertex, "claude-api": _claude_api}


# ------------------------------------------------------------------------------- error handling

def _status(exc):
    for attr in ("status_code", "code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    return None


def _is_transient(exc):
    return _status(exc) in (429, 500, 502, 503, 504) or "RESOURCE_EXHAUSTED" in str(exc)


def explain(exc, provider=None):
    """Turn a cloud error into one line saying what to do about it."""
    msg = f"{type(exc).__name__}: {exc}"
    low, code = msg.lower(), _status(exc)
    if "defaultcredentials" in low or "default credentials" in low or "could not automatically determine credentials" in low:
        return "No Google credentials. Run `gcloud auth application-default login` (or use Vertex AI Workbench)."
    if not _CFG["project_id"] and provider != "claude-api":
        return "PROJECT_ID is not set. Put your GCP project ID in the config cell."
    if "has not been used" in low or "is disabled" in low or "service_disabled" in low:
        return "The Vertex AI API is not enabled for this project. Enable it in the Cloud console (APIs & Services)."
    if code == 429 or "quota" in low or "resource_exhausted" in low:
        return "Quota or rate limit reached. Wait a minute, or ask your GCP admin for more quota."
    if code in (403,) or "permission" in low:
        if provider == "claude-vertex":
            return "No access to this Claude model. Enable it in Vertex AI Model Garden (needs a project admin)."
        return "Permission denied. Your account needs the Vertex AI User role on this project."
    if code == 404 or "not found" in low or "not_found" in low:
        if provider == "claude-vertex":
            return "Model not found. Enable it in Model Garden, or set REGION to 'global' or 'us-east5'."
        return "Model not found in this region. Try REGION = 'us-central1', or another model ID."
    if "api_key" in low or "authentication" in low:
        return "Authentication failed for the development backend (ANTHROPIC_API_KEY)."
    return msg[:200]


# ------------------------------------------------------------------------------------- preflight

def preflight():
    """Ping each candidate model once and report which ones this project can reach. Never raises."""
    global PROVIDER, MODEL
    PROVIDER = MODEL = None
    if os.environ.get("TRIAGE_DEV_BACKEND") == "claude-api":
        candidates = [("claude-api", m) for m in _DEV_MODELS["claude-api"]]
    else:
        candidates = [(p, m) for p, ms in CANDIDATE_MODELS.items() for m in ms]
    rows, ok_seen = [], set()
    for provider, model in candidates:
        if provider in ok_seen:
            rows.append({"provider": provider, "model": model, "ok": None,
                         "detail": "not tried: a model from this family already works"})
            continue
        try:
            t0 = time.time()
            text, _, _ = _BACKENDS[provider](model, None, "Reply with the single word: ok", None, 0.0)
            rows.append({"provider": provider, "model": model, "ok": True,
                         "detail": f"replied {text.strip()[:20]!r} in {time.time() - t0:.1f}s"})
            ok_seen.add(provider)
            if PROVIDER is None:
                PROVIDER, MODEL = provider, model
        except Exception as e:  # noqa: BLE001 - every failure becomes a readable row
            rows.append({"provider": provider, "model": model, "ok": False, "detail": explain(e, provider)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- ask

def _cache_path(*parts):
    if not _CFG["cache_dir"]:
        return None
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]
    return os.path.join(_CFG["cache_dir"], f"{h}.json")


def _result(text, json_schema):
    if json_schema is None:
        return text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"label": None, "raw": text}


def ask(prompt, system=None, json_schema=None, temperature=0.0, key=None, use_cache=True):
    """Send one prompt to the selected model. Returns text, or a dict when json_schema is given."""
    if _CFG["use_prepared"]:
        if key is None or key not in _CFG["prepared"]:
            raise LLMError(f"No prepared answer for {key!r}. This prompt needs a live model "
                           "(set USE_PREPARED = False once preflight finds one).")
        group = key.rsplit("/", 2)[0] if key.count("/") >= 2 else key
        if group not in _NOTICED:
            _NOTICED.add(group)
            print(f"(prepared reference answers for {group}; not generated from your prompt)")
        return _CFG["prepared"][key]
    if PROVIDER is None:
        raise LLMError("No model selected. Run preflight() first, or set USE_PREPARED = True.")

    path = _cache_path(PROVIDER, MODEL, system, prompt, json_schema, temperature)
    if use_cache and path and os.path.exists(path):
        with open(path) as f:
            result = json.load(f)["result"]
    else:
        for attempt in range(_RETRIES + 1):
            try:
                text, n_in, n_out = _BACKENDS[PROVIDER](MODEL, system, prompt, json_schema, temperature)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == _RETRIES or not _is_transient(e):
                    raise LLMError(explain(e, PROVIDER)) from e
                time.sleep(_SLEEP * 2 ** attempt)
        USAGE["input_tokens"] += n_in
        USAGE["output_tokens"] += n_out
        USAGE["calls"] += 1
        if not (text or "").strip():
            raise LLMError("The model returned an empty reply (it may have run out of output tokens). "
                           "Try again, or shorten the prompt.")
        result = _result(text, json_schema)
        if use_cache and path:
            os.makedirs(_CFG["cache_dir"], exist_ok=True)
            with open(path, "w") as f:
                json.dump({"result": result}, f)
    if key is not None:
        RECORDED[key] = result
    return result


def run_over_queue(queue, make_prompt, version, **ask_kwargs):
    """Ask once per alert. make_prompt(user, date) -> prompt. Failures become 'error' and the loop goes on."""
    out = {}
    for user, date in zip(queue.user, queue.date):
        try:
            out[(user, date)] = ask(make_prompt(user, date), key=f"{version}/{user}/{date}", **ask_kwargs)
        except LLMError as e:
            print(f"  {user} {date}: {e}")
            out[(user, date)] = "error"
    return out


def usage_summary():
    return (f"{USAGE['calls']} model calls, {USAGE['input_tokens']:,} input tokens, "
            f"{USAGE['output_tokens']:,} output tokens (cached and prepared answers are free)")


def save_prepared(path):
    """Write every keyed answer from this run to a JSON file (instructors use this to build the fallback)."""
    if not (os.environ.get("TRIAGE_INSTRUCTOR") or os.environ.get("TRIAGE_DEV_BACKEND")):
        raise LLMError("save_prepared is for instructors: set TRIAGE_INSTRUCTOR=1 to rebuild the reference answers.")
    with open(path, "w") as f:
        json.dump(RECORDED, f, indent=1, sort_keys=True)
    print(f"saved {len(RECORDED)} answers to {path}")
