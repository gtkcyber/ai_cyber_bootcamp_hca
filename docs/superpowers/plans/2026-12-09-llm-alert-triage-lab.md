# Worksheet 4.1 Prompt Engineering for Alert Triage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Day 4 lab (Worksheet 4.1): a new synthetic auth-log scenario, helper modules for the alert
queue, alert cards, scoring and LLM calls on Vertex AI, the answers and student notebooks, prepared LLM
responses, and the README section.

**Architecture:** A new generator writes the Day 4 data without touching Day 2's files. Three small modules in
`data/` (imported by the notebooks through `sys.path`, as Worksheet 3.1 does with
`generate_prepared_embeddings.py`) hold the provided code: data/queue/cards, scoring, and the LLM client. The
answers notebook is the source of truth; answer cells carry the cell tag `solution`, and the student notebook is
derived from it mechanically. Until a GCP project exists, the answers notebook runs against an instructor-only
direct Anthropic API backend and its outputs are labelled provisional.

**Tech Stack:** Python 3.13 (existing `venv/`), pandas, numpy, scikit-learn, `google-genai`, `anthropic[vertex]`,
Jupyter `nbconvert --execute`, pytest (installed into `venv/` only, tests kept in the session scratchpad).

**Spec:** `docs/superpowers/specs/2026-12-09-llm-alert-triage-lab-design.md`

## Global Constraints

- Repo root: `/Users/charlesgivre/Documents/CG_Consulting/gtk_cyber/private_courses/hca/ai_cyber_bootcamp_repo`.
  Write only here. `../ai_cyber_bootcamp/` (old course; Worksheets 10.1/10.2 show SDK call patterns) is read-only.
- Notebooks: `notebooks/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage.ipynb`,
  `answers/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage-Answers.ipynb`.
- First code cell constants: `DATA_HOME = '../data'`, `RANDOM_STATE = 33`, `ALERT_BUDGET = 20`,
  `USE_PREPARED = False`, `PROJECT_ID`, `REGION`.
- Day 2 files `data/auth_logs.csv`, `data/ip_geo.csv`, `data/auth_ground_truth.csv`, `data/generate_auth_logs.py`
  must stay byte-identical (check with `shasum` before/after).
- Lab labels: `compromise`, `attack_failed`, `benign`. Ground-truth `benign_odd` and unlabelled user-days map to
  `benign`.
- Providers shown to students: Gemini on Vertex (`google-genai`, `vertexai=True`) and Claude on Vertex
  (`anthropic.AnthropicVertex`). The direct-API backend `claude-api` is instructor-only: enabled solely by env var
  `TRIAGE_DEV_BACKEND=claude-api` plus `ANTHROPIC_API_KEY`, never mentioned in either notebook's markdown.
- Model IDs: look up current Vertex IDs at build time (Gemini docs; for Claude use the `claude-api` skill). Keep
  them in one dict `CANDIDATE_MODELS` in `data/llm_client.py`.
- No prompt injection content anywhere in data or notebooks (spec Non-goals).
- Notebook prose never quotes exact LLM wording or exact scores as fact; it describes patterns and says
  "your numbers will differ".
- House style from `answers/Worksheet_2.1_*` and `answers/Worksheet_3.1_*`: logo cell, `# Part N:` /
  `## Task NX:` headings, Part table, **Time: 90 to 120 minutes**, `# Load Libraries - Make sure to run this
  cell!`, warnings suppressed, British spelling as in 2.1, repo-root guard as in 3.1.
- Course repo: no committed test suite (parent `CLAUDE.md`). Tests live in `$SCRATCHPAD/tests/` (`$SCRATCHPAD` =
  the session scratchpad directory) and run with `venv/bin/python -m pytest`.
- Commits: stage explicit paths only; never stage `answers/Worksheet_1.1_*`, `answers/Worksheet_3.1_*` (unrelated
  local edits) or `anaconda_projects/`. End messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  Do not push.

## Review Focus

1. **No credentials / no project / API disabled** (the likely state on class day): `preflight()` returns a
   status per model with a one-line fix and never raises; the notebook then tells the student to set
   `USE_PREPARED = True`. Pinned in Task 5.
2. **Model replies that are not clean JSON or use an unknown label** (prose around JSON, code fences,
   `"Compromise"`, `"benign_odd"`, `"malicious"`): parsing normalises what it safely can, otherwise yields
   `unparsed`, which scores as wrong and never crashes the loop. Pinned in Task 4.
3. **Rate limit or transient error halfway through 20 alerts**: retried with backoff; a final failure records
   `error` for that alert and the loop continues; rerunning resumes from the cache. Pinned in Task 5.
4. **`USE_PREPARED = True` with a student's own prompt**: the reference response for that key is returned with
   a printed notice that it is the reference prompt's answer, not theirs; an unknown key raises a message saying
   a live model is needed. Pinned in Task 5.
5. **Huge user-days** (the scanner's ~900 events, the relay iPad's ~28/day): the card stays bounded
   (≤ 4,000 characters) through run-length compression of the timeline. Pinned in Task 3.

---

### Task 1: Dependencies and repo plumbing

**Files:**
- Modify: `requirements.txt` (add `google-genai`, `anthropic[vertex]`; verify the extra's name on PyPI)
- Modify: `.gitignore` (add `data/llm_cache/`)
- Commit also: the spec and this plan

- [ ] **Step 1:** Edit both files. `venv/bin/pip install -r requirements.txt pytest`.
- [ ] **Step 2:** Verify: `venv/bin/python -c "from google import genai; from anthropic import AnthropicVertex, Anthropic; print('ok')"` prints `ok`.
- [ ] **Step 3:** `git check-ignore data/llm_cache/x.json` prints the path.
- [ ] **Step 4:** Record Day 2 hashes: `shasum data/auth_logs.csv data/ip_geo.csv data/auth_ground_truth.csv data/generate_auth_logs.py > $SCRATCHPAD/day2.sha`.
- [ ] **Step 5: Commit** `requirements.txt .gitignore docs/superpowers/specs/2026-12-09-llm-alert-triage-lab-design.md docs/superpowers/plans/2026-12-09-llm-alert-triage-lab.md` — "Add Day 4 LLM dependencies and design".

### Task 2: Day 4 data generator

**Files:**
- Create: `data/generate_triage_logs.py`
- Create (output): `data/triage_auth_logs.csv`, `data/triage_ip_geo.csv`, `data/triage_ground_truth.csv`
- Test: `$SCRATCHPAD/tests/test_generator.py`

**Interfaces:**
- Consumes: from `generate_auth_logs` (import, do not edit): `BLOCKS, OFFICES, UA, FIRST, LAST, START, DAYS,
  ip_in, work_time`.
- Produces: `build(seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` (events, geo, key) with the
  same columns as Day 2's three files; CLI `--seed` (default 33) writing the three `triage_*` files.
  `triage_ip_geo.csv` = Day 2 `BLOCKS` plus two new hosting prefixes (attacker infrastructure for the MFA
  fatigue and the spray; fictional, documentation-style ranges).
- Constants exported for tests: `DAY2_PLANTED = {"r.okafor","k.alvarez","t.brennan","d.whitfield","m.delacruz","p.lindqvist","a.nakamura"}`,
  `VICTIM: str`, `SPRAY_DAY: int`, `MFA_DAY: int`.

Scenario (spec "Data" section): MFA fatigue victim with a burst of `result="failure", mfa_used=True` events from
a new hosting prefix and a new device/UA, then one `success, mfa_used=True`, then several `success,
mfa_used=False` from the same attacker device at night; password spray from the other new prefix (2–4 attempts
per account across ~20–30 accounts, spread over hours, all `failure`); benign oddities of the same kinds as
Day 2, moved to different users and varied (different trip city, different service-account name, etc.). The
event convention is documented in the module docstring (rejected push = `failure` + `mfa_used=True`).

- [ ] **Step 1: Write failing tests:**
  `test_day2_names_not_reused` (no planted user, including `VICTIM`, is in `DAY2_PLANTED`);
  `test_columns_match_day2` (each frame's columns equal the corresponding Day 2 file's);
  `test_labels` (`set(key.label) == {"compromise","attack_failed","benign_odd"}`; compromise rows all have
  `user == VICTIM`);
  `test_mfa_fatigue_sequence` (on the victim's compromise day, ordered events show ≥ 5 `failure & mfa_used`
  from the attacker device before the first attacker `success`, then ≥ 3 `success & ~mfa_used` from that device);
  `test_deterministic` (`build(33)` twice gives equal frames; `build(7)` differs);
  `test_all_ips_geolocate` (every `src_ip`'s /24 is in `geo.ip_prefix`).
- [ ] **Step 2:** Run `venv/bin/python -m pytest $SCRATCHPAD/tests/test_generator.py -q`. Expected: fail (module missing).
- [ ] **Step 3:** Implement the generator.
- [ ] **Step 4:** Run tests. Expected: pass. Run `cd data && ../venv/bin/python generate_triage_logs.py`.
  Then `shasum -c $SCRATCHPAD/day2.sha` → all OK.
- [ ] **Step 5:** Do not commit yet: the queue tuning in Task 3 may change scenario parameters.

### Task 3: Queue and alert cards module (+ generator tuning)

**Files:**
- Create: `data/triage_data.py`
- Modify (tuning only): `data/generate_triage_logs.py`
- Test: `$SCRATCHPAD/tests/test_triage_data.py`

**Interfaces:**
- Produces:
  - `load_events(data_home: str, prefix: str = "triage_") -> pd.DataFrame`: reads `{prefix}auth_logs.csv` and
    `{prefix}ip_geo.csv` (`prefix=""` gives Day 2's files), joins geo on /24, adds Day 2's derived columns
    (`date`, `km`, `hours`, `kmh`, `from_hosting`, `success`, novelty columns against the user's history before
    that date).
  - `build_features(events) -> pd.DataFrame`: one row per `(user, date)` with Day 2's `ENRICHED_COLS`
    (Worksheet 2.1 cell defining `enriched`).
  - `build_queue(features, budget: int = 20, random_state: int = 33) -> pd.DataFrame`: `IsolationForest(n_estimators=300)`
    on standardised `ENRICHED_COLS`, top `budget` by score, columns `rank, user, date, score`.
  - `load_truth(data_home, prefix="triage_") -> dict[tuple[str,str], str]` mapping `(user, date)` to lab label
    (`benign_odd` → `benign`); missing keys mean `benign` (use `truth.get(k, "benign")`).
  - `alert_card(events, user: str, date: str) -> str`: plain text with sections `ALERT`, `TODAY'S ACTIVITY (UTC)`
    (run-length timeline: consecutive events with the same source /24, device, result and MFA flag collapse to
    one line `HH:MM–HH:MM  N× result (MFA prompted|no MFA)  ip_prefix  asn_org (asn_type, city, country)  device  ua_short`),
    and `USER BASELINE (before this date)` (usual countries, ASN orgs, devices with counts, typical hours,
    MFA rate, median events/day; "no history" when none). No label or cause text, ever.

- [ ] **Step 1: Write failing tests:** `test_queue_mix` (default seed: compromise on 1–2 rows, `attack_failed`
  on 4–6, rest benign); `test_card_bounded` (every queued card and the scanner's busiest day: `len(card) <= 4000`);
  `test_card_no_leak` (no card contains `compromise`, `attack_failed`, `benign`, or any ground-truth cause
  sentence); `test_card_shows_sequence` (victim's compromise card contains a `failure (MFA prompted)` line
  before a `success (no MFA)` line); `test_day2_cards` (`load_events(DATA_HOME, prefix="")` works and the card
  for `("r.okafor","2026-10-18")` builds; these are the v5 few-shot examples).
- [ ] **Step 2:** Run tests. Expected: fail.
- [ ] **Step 3:** Implement `triage_data.py`.
- [ ] **Step 4:** Run tests. If `test_queue_mix` fails, tune `generate_triage_logs.py` scenario parameters only
  (spray density, burst sizes, benign oddity intensity; never the queue code), regenerate, re-run Task 2 and Task 3
  tests until all pass. Re-check `shasum -c $SCRATCHPAD/day2.sha`.
- [ ] **Step 5: Commit** `data/generate_triage_logs.py data/triage_*.csv data/triage_data.py` — "Add Day 4 triage data, queue and alert cards". Message records the final queue mix.

### Task 4: Scoring module

**Files:**
- Create: `data/triage_scoring.py`
- Test: `$SCRATCHPAD/tests/test_triage_scoring.py`

**Interfaces:**
- Consumes: `load_truth`, `build_queue` output.
- Produces:
  - `LABELS = ("compromise", "attack_failed", "benign")`
  - `normalise_label(x: str | None) -> str`: lowercase/strip; `benign_odd` → `benign`; exact LABELS pass; else
    `"unparsed"`. (`"error"` is passed through unchanged.)
  - `parse_json_reply(text: str) -> dict | None`: strips code fences/surrounding prose, returns the first JSON
    object or `None`.
  - `label_from_text(text: str) -> str`: the deliberately naive v1 mapper (looks for one label word; zero or
    several → `unparsed`).
  - `score(preds: dict[tuple[str,str], str], queue: pd.DataFrame, truth: dict) -> dict` returning
    `{"version", "compromise_caught": "k/n", "accuracy", "majority_baseline", "unparsed", "confusion": DataFrame}`
    and printing it, compromise line first.
  - `check_evidence(reply: dict, card: str) -> list[dict]`: evidence items whose `value` (string-normalised,
    case-insensitive) does not appear in the card.
  - `results_table` helper: `add_result(table: list, version: str, s: dict) -> pd.DataFrame`.

- [ ] **Step 1: Write failing tests** for Review Focus 2: `normalise_label` on `"Compromise"`, `" benign_odd "`,
  `"malicious"`, `None`, `"error"`; `parse_json_reply` on fenced JSON, JSON with prose before/after, and invalid
  text; `score` where all preds are `benign` gives `compromise_caught == "0/k"` and `accuracy == majority_baseline`;
  an `unparsed` pred counts wrong; `check_evidence` flags an invented IP and accepts one present in the card.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement. **Step 4:** Run. Expected: pass.
- [ ] **Step 5: Commit** `data/triage_scoring.py` — "Add Day 4 scoring helpers".

### Task 5: LLM client module

**Files:**
- Create: `data/llm_client.py`
- Test: `$SCRATCHPAD/tests/test_llm_client.py`

**Interfaces:**
- Produces:
  - `CANDIDATE_MODELS: dict[str, list[str]]` keyed `"gemini"`, `"claude-vertex"`.
  - `configure(project_id: str | None, region: str | None, use_prepared: bool, prepared_path: str, cache_dir: str) -> None`.
  - `preflight() -> pd.DataFrame` columns `provider, model, ok, detail`; tries each candidate with a one-word
    ping; maps exceptions to one-line fixes (no ADC → `gcloud auth application-default login`; API disabled →
    enable Vertex AI API; Claude not enabled → Model Garden; 404 model/region → try another region; quota).
    Never raises. Sets module state `PROVIDER`, `MODEL` to the first working pair, or `None`. If
    `TRIAGE_DEV_BACKEND=claude-api` is set, uses that backend and reports it as `claude-api`.
  - `ask(prompt: str, system: str | None = None, json_schema: dict | None = None, temperature: float = 0.0, key: str | None = None, use_cache: bool = True) -> str | dict`:
    returns text, or a dict when `json_schema` is given (Gemini: `response_mime_type="application/json"` +
    `response_schema`; Claude: builder's choice of native structured output or forced tool use). Caches by
    sha256 of `(provider, model, system, prompt, schema, temperature)` under `cache_dir`. Retries transient
    errors (429/5xx) up to 4 times with exponential backoff, then raises `LLMError`. Records every call as
    `{key: response}` into an in-memory `RECORDED` dict when `key` is given.
  - Prepared mode: `ask(..., key=k)` returns `prepared[k]` and prints `(prepared reference answer for {k}; not
    generated from your prompt)`; unknown or missing key raises `LLMError("… needs a live model …")`.
  - `USAGE: dict` with running `input_tokens`, `output_tokens`, `calls` (cache hits and prepared answers not
    counted); `usage_summary() -> str`.
  - `save_prepared(path: str) -> None`: writes `RECORDED` as JSON (used once by the answers notebook).
  - `run_over_queue(queue, make_prompt: Callable[[str,str], str], version: str, **ask_kwargs) -> dict[tuple, str | dict]`:
    calls `ask` per alert with `key=f"{version}/{user}/{date}"`; on `LLMError` stores `"error"` and continues.

- [ ] **Step 1: Write failing tests** with a fake backend injected via monkeypatch (no network):
  `test_preflight_no_credentials` (all backends raise auth errors → DataFrame with `ok=False`, readable
  `detail`, no exception; `PROVIDER is None`); `test_retry_then_error` (fake raises 429 three times then
  succeeds → result returned; raises always → `run_over_queue` yields `"error"` for that alert and continues);
  `test_cache_hit` (second identical `ask` does not call backend); `test_prepared_known_and_unknown_key`
  (Review Focus 4); `test_json_schema_returns_dict`.
- [ ] **Step 2:** Run. Expected: fail. **Step 3:** Implement. **Step 4:** Run. Expected: pass.
- [ ] **Step 5:** Live smoke (only if `ANTHROPIC_API_KEY` is available): `TRIAGE_DEV_BACKEND=claude-api venv/bin/python -c "import sys; sys.path.insert(0,'data'); import llm_client as l; l.configure(None,None,False,'','$SCRATCHPAD/cache'); print(l.preflight()); print(l.ask('Say ok'))"`.
  Expected: one `ok=True` row, reply text. Without a key, record that the live path is unverified and continue.
- [ ] **Step 6: Commit** `data/llm_client.py` — "Add Day 4 Vertex LLM client".

### Task 6: Answers notebook — opening, Part 0, Part 1, Part 2

**Files:**
- Create: `answers/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage-Answers.ipynb`

**Interfaces:**
- Consumes: Tasks 3–5 modules (`sys.path.insert(0, DATA_HOME)`).
- Produces notebook variables: `events`, `features`, `queue`, `truth`, `cards: dict[(user,date), str]`,
  `results: list` (for `add_result`).
- Answer code cells tagged `solution`; prompt-writing cells tagged `solution-prompt`; provided cells untagged.

- [ ] **Step 1:** Opening markdown per spec (framing, Part table, time, synthetic-data/no-real-data note,
  "your numbers will differ"), imports/constants cell with repo-root guard.
- [ ] **Step 2:** Part 0 (0A–0D): config; `preflight()` display with the "if nothing works, set
  `USE_PREPARED = True`" guidance; raw call shown for the working Vertex provider (a cell per provider, each
  guarded to run only when that provider is the one selected; show text, token usage, latency); then show
  `ask`'s source with `inspect.getsource` and one demo call.
- [ ] **Step 3:** Part 1 (1A–1C): chars/4 token estimate for all 30 days vs one day (say it is an estimate);
  naive call on a capped sample of the MFA-fatigue day (≤ ~30k estimated tokens) with `key="1/naive"`;
  Task 1C fact-check cells (solution) that verify three claims against `events`.
- [ ] **Step 4:** Part 2 (2A–2B): Day 2 recap line, `build_queue`, show the 20; render three cards; Task 2B
  "guess first" markdown.
- [ ] **Step 5:** Execute with `TRIAGE_DEV_BACKEND=claude-api`: `cd answers && TRIAGE_DEV_BACKEND=claude-api ../venv/bin/jupyter nbconvert --to notebook --execute --inplace "Worksheet_4.1_Prompt_Engineering_for_Alert_Triage-Answers.ipynb" --ExecutePreprocessor.timeout=900`.
  Expected: exit 0. If no `ANTHROPIC_API_KEY` is available, stop here and ask Charles for one: no prepared
  responses exist yet, so there is nothing to fall back on.
- [ ] **Step 6: Commit** — "Add Worksheet 4.1 answers: Parts 0–2".

### Task 7: Answers notebook — Part 3, Part 4, wrap-up, prepared responses

**Files:**
- Modify: the answers notebook
- Create: `data/triage_llm_responses_prepared.json`

**Interfaces:**
- Consumes: `run_over_queue`, `score`, `add_result`, `check_evidence`, `label_from_text`, `save_prepared`,
  `alert_card` on Day 2 data (`load_events(DATA_HOME, prefix="")`) for v5 examples.
- Produces: `PROMPT_V1`…`PROMPT_V5`, `SYSTEM_V2`…, `TRIAGE_SCHEMA = {label: enum LABELS, confidence: enum
  low/medium/high, evidence: [{field, value}], recommended_action: str}`, results table with one row per version.

- [ ] **Step 1:** Part 3 v1–v5 per spec, keys `3/v1` … `3/v5`. v3 rubric is general security knowledge (no
  dataset-specific users, IPs, dates). v5 examples: the Day 2 cookie replay, a scanner Tuesday, a stuffing
  user-day, with their true labels. Discussion markdown after the results table.
- [ ] **Step 2:** Part 4: 4A three runs of the best version at `temperature=1.0`, `use_cache=False`, keys
  `4/run1..3`, count label flips per alert; 4B misclassification review table and discussion. Wrap-up markdown
  per spec. Final provided cell calls `save_prepared(f"{DATA_HOME}/triage_llm_responses_prepared.json")`
  guarded by `if not USE_PREPARED`.
- [ ] **Step 3:** Execute as Task 6 Step 5 with an empty cache directory. Expected: exit 0, and the final
  `usage_summary()` cell shows total tokens under 500,000 (spec constraint). If over, shrink cards or the Part 1
  sample.
- [ ] **Step 4: Check the lessons hold** in the executed outputs: v1 has `unparsed` > 0 or is unscorable;
  v4 evidence check runs; at least one version change visibly moves `compromise_caught` or the confusion
  matrix. If a lesson does not show, adjust prompts (not data) and re-execute. Then rewrite all discussion
  markdown to match the outputs, phrased as patterns, and re-execute.
- [ ] **Step 5:** Fallback proof: unset credentials and `TRIAGE_DEV_BACKEND`, set `USE_PREPARED = True`,
  execute a copy in `$SCRATCHPAD`. Expected: exit 0; Part 0 shows the preflight table with no working model
  and readable fixes; every later cell runs from prepared answers. (Raw-call cells guard on `PROVIDER`.)
- [ ] **Step 6: Commit** notebook + prepared JSON — "Add Worksheet 4.1 answers: Parts 3–4 (provisional, direct API)".

### Task 8: Student notebook and README

**Files:**
- Create: `notebooks/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage.ipynb`
- Modify: `README.md` (Day 4 section after Day 3; data table rows; instructor notes)

- [ ] **Step 1:** Derive with a throwaway script in `$SCRATCHPAD` (as for 3.1): title drops ` - Answers`;
  `solution` cells → leading comment lines kept + `# Your code here`; `solution-prompt` cells → the variable
  assignments with empty strings (`PROMPT_V2 = """ """  # Write your prompt here`); outputs and execution
  counts cleared; `USE_PREPARED = False`.
- [ ] **Step 2:** Leakage check: no rubric text, few-shot text, or `PROMPT_V*` content from the answers appears
  in the student notebook (grep distinctive phrases from each); tagged cells contain only comments/stubs.
- [ ] **Step 3:** README Day 4 section in the Day 1–3 format: link, pitch, numbered parts, time, **Setup on GCP**
  (ADC login or Workbench/Colab Enterprise; enable Vertex AI API; request Claude in Model Garden; regions),
  `USE_PREPARED` fallback. Data table rows for the three `triage_*` files, the generator, the prepared JSON.
  Instructor notes: hide `triage_ground_truth.csv` and the generator until Part 3 scoring; answers currently
  **provisional** (direct API, model named) and must be re-run on Vertex before teaching, with the exact
  command; `TRIAGE_DEV_BACKEND` documented here only.
- [ ] **Step 4: Commit** — "Add Day 4 lab: Prompt Engineering for Alert Triage".

### Task 9: Final verification

- [ ] **Step 1:** `shasum -c $SCRATCHPAD/day2.sha` → all OK.
- [ ] **Step 2:** Fresh clone into `$SCRATCHPAD/clone`, venv from `requirements.txt`, run the answers notebook
  with `USE_PREPARED = True` and no credentials from `answers/`. Expected: exit 0.
- [ ] **Step 3:** Run all scratchpad tests once more. Expected: pass.
- [ ] **Step 4:** `git status` shows only the pre-existing unrelated changes.
- [ ] **Step 5:** Report to Charles: queue mix, results table per prompt version, token total, which model
  produced the provisional run, what is unverified (Vertex preflight against a real project), and the
  re-run-on-Vertex step still open.
