# Design: Prompt Engineering for Alert Triage lab

Date: 2026-12-09
Repo: `private_courses/hca/ai_cyber_bootcamp_repo` (GitHub `gtkcyber/ai_cyber_bootcamp_hca`, participant-facing)

## Intent

Charles wants a prompt engineering lab in which HCA analysts use an LLM for a **valid security use case**, tied
to anomaly detection.

The use case is **alert triage**. Day 2 (Worksheet 2.1) showed that classical detection produces a ranked alert
queue, and that the hard, human part is deciding which alerts are a real compromise, which are a failed attack
and which are benign oddities. That judgement step is where an LLM is a legitimate SOC tool.

**The one thing students must leave with:** an LLM is not a detector, but given alerts that a detector has
already ranked, plus the right context and a well-built prompt, it can do useful first-pass triage, *and you
measure that the same way you measure a detector: against ground truth, never by how convincing it sounds.*

## Goals

- Teach how to call an LLM on **Google Cloud Vertex AI**, because HCA students work on GCP, and how to find out
  in the first minute which models their project can actually reach.
- Show the naive use ("here are the logs, find the anomalies") failing, and why.
- Teach prompt engineering as iterative, measured improvement: role, label definitions, rubric, structured
  (JSON) output, few-shot examples, required evidence. Each prompt version is scored.
- Score the LLM's triage against ground truth with the tools students already used on Days 1 and 2 (confusion
  matrix, precision/recall).
- Match the house style and the "the obvious approach fails instructively, then here's what works" pattern of
  Worksheets 1.1, 2.1 and 3.1.

## Non-goals

- Agents, tool calling, RAG, LangChain. (Those are the old course's 11.x–13.x labs.)
- Fine-tuning.
- Re-teaching Day 2's detection. The alert queue is built for students by provided code.
- Supporting providers other than Vertex AI (no OpenAI, no Anthropic direct API, no Ollama).
- **Prompt injection** (Charles, 2026-12-09: "that will come later"). No attacker-controlled text aimed at the
  model is planted in the data, and no part of the lab covers it. Keep field values realistic so a later lab
  can build on this data.

## Anti-goals (would make it a failure even if it runs)

- A lab that only runs if one specific model family is enabled in HCA's project.
- Discussion prose that quotes exact LLM wording or exact scores the student will not reproduce. LLM output is
  not deterministic across runs or model versions; prose must describe patterns and ranges, and the notebook
  must tell students their numbers will differ.
- Students pasting real HCA logs or PHI into the model. The notebook says plainly that the data is synthetic
  and that real data goes only through HCA-approved channels.
- Reusing the Day 2 incident, so the answer is already known.
- A step that silently burns large amounts of tokens (for example, sending all 30 days of logs in one call).
- Answers leaking into the participant notebook.

## Constraints

- **Repo layout and naming:** `notebooks/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage.ipynb` and
  `answers/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage-Answers.ipynb`; data in `data/`, loaded via
  `DATA_HOME = '../data'`; `RANDOM_STATE = 33`. (Day 4 / Worksheet 4.1 is my call; see "Calls to check".)
- **Only this repo is written to.** The old course at `private_courses/hca/ai_cyber_bootcamp/` (Worksheets 10.1
  and 10.2 are useful source material for calling patterns) may be read, never written.
- **Model access is Vertex AI**, authenticated with Application Default Credentials: either
  `gcloud auth application-default login` on a laptop, or automatic in Vertex AI Workbench / Colab Enterprise.
  No API keys are distributed. Which models HCA's project has enabled is **unknown**.
- Day 2 data files (`auth_logs.csv`, `ip_geo.csv`, `auth_ground_truth.csv`) and Worksheet 2.1 must not change.
- Token use per student for the whole lab should stay small (target well under 500k tokens), so that quota,
  not cost, is the only realistic limit.

## Approaches considered (model access)

- **A. Gemini only** via `google-genai`. Simplest, and Gemini is on by default in almost every project. But if
  HCA has Claude enabled it goes unused, and the lab diverges from GTK's other LLM material. Rejected.
- **B. Both, chosen by a preflight check (chosen by Charles).** Part 0 tries Gemini and Claude on Vertex with a
  tiny ping, reports what works, shows the raw call for whichever works, then wraps it in a small `ask()`
  helper the rest of the lab uses. Works if either family is enabled; turns "what can my project reach" into
  something taught rather than a mid-lab failure.
- **C. LiteLLM** with `vertex_ai/...` model names. Less code, but hides exactly the Vertex mechanics Charles
  wants explained, and adds a dependency. Rejected.

## Data: a new scenario, not a reseed

`data/generate_auth_logs.py` hardcodes every planted case (victim `r.okafor`, Frankfurt cookie replay, the VPN,
relay, CGNAT, trip, shared account, scanner, bad geo block, stuffing). `--seed` only changes background noise
and stuffing targets. So reseeding would hand students the same mystery.

Build a new generator, `data/generate_triage_logs.py`, that reuses the Day 2 generator's machinery (import its
helpers, or factor shared parts out without changing Day 2's output byte-for-byte) and writes:

- `triage_auth_logs.csv`, same columns as `auth_logs.csv`
- `triage_ground_truth.csv`, same columns as `auth_ground_truth.csv`
- reuses `ip_geo.csv` (add prefixes only if the new scenario needs them, and only if Day 2 output is unaffected;
  otherwise write `triage_ip_geo.csv`)

Scenario changes versus Day 2:

- **A different victim and a different compromise technique: MFA fatigue (push bombing).** A burst of
  MFA-prompting login attempts from a hosting ASN, rejected repeatedly, then one is approved, followed by a
  successful session from a **new device and user agent** at an unusual hour. This is a good LLM triage case,
  because recognising it means reasoning over a *sequence* within the user-day, which a single-row score
  flattens. The builder confirms the event schema can express it (a rejected MFA push may need
  `result="failure"` with `mfa_used=True`; document the convention in the notebook).
- **Benign oddities:** keep a similar mix to Day 2 so the queue is realistic, but move them to different users
  and vary them (for example, a different city for the business trip, a different service account), so a
  student who memorised Day 2 gains nothing.
- **Failed attack:** a password spray (few attempts per account, many accounts, spread over hours) in place of
  Day 2's one-hour stuffing burst.

`--seed` behaves as in Day 2. README data table gets the new rows.

## Structure of the lab (90–120 min)

Opening markdown (house style): logo, title, framing paragraph (Day 2 left you a queue of 20 alerts; can an LLM
help work it?), Part table, time, a synthetic-data and no-real-data note, a "your numbers will differ" note.

### Part 0: Calling an LLM on Vertex AI (~15 min)

0A. **Config cell:** `PROJECT_ID`, `REGION` (defaults read from the environment / `gcloud config` where
possible), and candidate model IDs for each family.

0B. **Preflight:** one provided cell tries a one-line ping against each family via its native SDK, Gemini via
`google-genai` (`vertexai=True`) and Claude via `anthropic`'s `AnthropicVertex`, and prints a clear status per
model, for example `✓ gemini-…   ✗ claude-…: not enabled in Model Garden (enable it at …)`. Translate the common
errors (no ADC credentials, API not enabled, model not enabled, quota/region) into one-line plain-English fixes.
It sets `PROVIDER` to the first working family. If none works, stop with instructions.

0C. **The raw call:** show the raw request and response for the working provider (system prompt, user message,
temperature, max tokens; read the text, token counts and latency from the response). Short markdown on tokens
and why they matter (cost, context window).

0D. **The `ask()` helper (provided):** `ask(prompt, system=None, json_schema=None, temperature=0)` returns text,
or a parsed dict when a schema is given. It hides the two SDKs behind one signature, retries transient errors,
and caches responses on disk keyed by a hash of (model, system, prompt, schema) under `data/llm_cache/`
(gitignored), so reruns are free and instant. Students read it; they don't write it.

### Part 1: The naive approach (~15 min)

1A. Load `triage_auth_logs.csv`. Count tokens for all 30 days (provider token counter, or estimate) and show it
does not fit, or would be absurdly expensive to send.

1B. Send one day of raw logs (or the busiest few users on the incident day), capped by the builder to a safe
size, with "Find any security anomalies in these logs." Show the answer.

1C. **Task: fact-check it.** Students verify three claims the model made against the data with pandas: do the
IPs, users, counts and times it cites exist? Discussion: plausible, unverifiable, often subtly wrong, and blind
to everything outside the window it saw. An LLM is not a detector.

### Part 2: From logs to alert cards (~10 min, mostly provided)

2A. Provided code enriches the new data the same way Day 2 did and ranks user-days with Day 2's **isolation
forest** on general (not scenario-targeted) features, producing the **top-20 user-day alert queue**. One
markdown line recaps Day 2. (Day 2's targeted Part 4 feature encodes cookie theft and would miss MFA fatigue,
so it is not used.)

**Queue requirements (my call, after review).** The generator is tuned together with the queue so that with the
default seed:
- the compromise appears on **1–2** user-days in the top 20;
- the password spray is dense enough on a few user-days to reach the queue, about **4–6** slots (a low-and-slow
  spray that never ranks teaches nothing here);
- the rest are benign: planted oddities plus ordinary noisy days.

Labels are **`compromise` / `attack_failed` / `benign`**. Any queued user-day without a ground-truth entry is
`benign`, and the ground truth's `benign_odd` maps to `benign`. Because "always say benign" scores ~65% accuracy,
`score()` leads with **compromise recall and the attack_failed/benign confusion**, and shows the majority-class
baseline next to accuracy, so prompt improvements stay visible.

2B. Provided `alert_card(user, date)` renders one alert as compact text: the user-day's events (or a summary if
there are many), enrichment (ASN type, country, city, velocity), and the **user's baseline** (usual cities,
ASNs, devices, MFA rate, typical hours). Task: read three cards and guess the label yourself before any LLM sees
them.

### Part 3: Prompt engineering, one change at a time (~40 min)

Each version runs over all 20 cards and is scored with a provided `score(predictions)` that prints accuracy,
a confusion matrix over `compromise / attack_failed / benign`, and **whether the compromise was caught**.
A running results table accumulates across versions. Students write the prompts; the harness is provided.

- **v1 bare:** "Is this alert malicious?" Free text. Task: try to score it and find that free text can't be
  scored reliably.
- **v2 role and labels:** SOC analyst role, the three label definitions, "answer with one label".
- **v3 rubric:** what evidence pushes toward each label (e.g. hosting ASN + success + new device is serious;
  many failures across many accounts from one source is an attack that did not land; known-benign infrastructure
  patterns). The rubric must be general security knowledge, not a description of this dataset's answer.
- **v4 structured output:** JSON schema `{label, confidence, evidence: [field/value], recommended_action}`
  using the provider's native structured output via `ask(json_schema=...)`. Provided check: does every cited
  evidence item actually appear in the card? This is an automated hallucination check.
- **v5 few-shot:** add two or three worked examples taken from **Day 2's** cases (the cookie replay, the
  scanner, the stuffing), so last week's lab becomes this week's training examples. Watch for over-fitting:
  does the model now call everything that looks like Frankfurt a compromise?

Discussion: which change moved the score most; why structured output is what makes an LLM usable in a pipeline.

### Part 4: Trust, but verify (~20 min)

4A. **Consistency:** run the best prompt three times at a non-zero temperature (bypassing the cache) and count
the alerts whose label flips. Discussion: what that means for automation.

4B. **Where it fails:** look at the remaining misclassifications and decide whether the fix is a prompt change,
more context in the card, or "this needs a human".

### Wrap-up (~5 min)

Where an LLM belongs in a SOC pipeline: after detection, on enriched and bounded context, with structured
output, scored against ground truth, with a human deciding. Short list of other valid uses (summarising an
incident timeline, drafting a ticket, explaining a detection rule), phrased as "where else this works".

## Breakpoints and failure handling

- **Prepared responses:** ship `data/triage_llm_responses_prepared.json` holding the answers-notebook responses
  for every prompt version in Parts 1, 3 and 4. A `USE_PREPARED = True` switch in the first cell makes `ask()`
  serve from it (matching prompts exactly, or by part/version key, the builder's choice). If a student's project
  has no working model, or quota runs out mid-class, they still complete every scoring and discussion step.
  Part 0's preflight, and writing their *own* prompt variants, need a live model.
- `.gitignore` adds `data/llm_cache/`.

## Format (house style from 1.1 / 2.1 / 3.1)

- First cell: logo `<img src="../img/GTK_Logo_Social_Icon.jpg" width=175 align="right" />`,
  `# Worksheet 4.1: Prompt Engineering for Alert Triage`, framing paragraph, Part table, time, data note.
- Imports cell titled `# Load Libraries - Make sure to run this cell!`, `DATA_HOME`, `RANDOM_STATE`.
- `# Part N: ...` headings, `## Task NX: ...` subheadings, numbered instructions and hints, short discussion
  markdown after results.
- Student notebook: identical markdown; task code cells stubbed with `# Your code here` (prompt-writing tasks
  stubbed as an empty prompt string); provided helper cells kept. Answers notebook: title suffixed
  ` - Answers`, all cells filled and executed with outputs saved.

## Other deliverables

- `requirements.txt`: add `google-genai`, `anthropic[vertex]` (verify the extra's name at build time), and
  `google-auth` if not pulled in.
- `README.md`: a Day 4 section in the same format as Days 1–3, including a **Setup on GCP** subsection
  (ADC login, which APIs to enable, how to request Claude in Model Garden, which regions), the
  `USE_PREPARED` fallback, and the new data rows.
- Instructor notes in README: don't show `triage_ground_truth.csv` or the generator before Part 3 scoring.
- Slides: out of scope for this design. A Day 4 deck can follow as a separate piece once the notebook's numbers
  exist, as Day 3's did.

## Verification

- Run the generator; confirm Day 2's files are byte-identical before and after.
- Execute the answers notebook top to bottom from inside `answers/` against a real Vertex project, with outputs
  saved. Record which model(s) were used and the total tokens.
- Execute the student notebook with `USE_PREPARED = True` and no credentials: everything except Part 0's live
  cells and prompt-writing cells must run.
- Confirm the student notebook contains no answer code or answer prompts.
- Confirm discussion prose matches the answers notebook's results and is phrased to survive run-to-run variation.

## Left to the builder

- Exact model IDs per family (check current Vertex availability at build time), default region.
- How `ask()` maps a JSON schema onto each SDK's structured-output mechanism.
- Card format and how many raw events a card shows before summarising.
- The day and size of the Part 1 naive sample.
- Exact wording of the rubric and the few-shot examples (within the constraints above).
- Plot choices.

## Calls to check (Charles)

- **Day 4, Worksheet 4.1** as the slot and name.
- **New generator file** rather than editing `generate_auth_logs.py`; Day 2 data stays untouched.
- Slides deferred to a later, separate piece of work.

## Decisions after review

- **Scenario confirmed** (Charles, 2026-12-09): MFA fatigue is the compromise, a password spray is the failed
  attack.
- **No prompt injection** in this lab (Charles); see Non-goals.
- **Alert queue and labels:** see Part 2A (my call, after the builder check).
- **No GCP project is available yet** (Charles). Consequences (my call, Charles to check):
  - Build everything that does not need Vertex: generator, data, queue, cards, scoring harness, both notebooks,
    README.
  - `ask()` also accepts Claude through the **direct Anthropic API** (`anthropic.Anthropic`, same Messages API
    as `AnthropicVertex`, so it is a one-line switch). This backend is for instructor development only: it is
    not mentioned to students and not in the preflight. Use it to develop and check the prompts (does v1 fail
    to score, does each version change the results, does the evidence check catch anything) and to produce a
    **provisional** `triage_llm_responses_prepared.json`.
  - The answers notebook is executed against the direct API for now, and that run is labelled provisional in the
    README's instructor notes. Before teaching, re-run it on a Vertex project (ideally HCA's, with the family
    they have enabled), regenerate the prepared responses, and re-check the discussion prose against the new
    output. The plan ends with this as an explicit open step.
  - Part 0's Vertex preflight and error messages are written from the SDK documentation and cannot be checked
    against a real project until then.

