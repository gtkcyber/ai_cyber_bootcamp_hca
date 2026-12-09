# Worksheet 5.1 RAG: Have We Seen This Before? Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Day 5 (Worksheet 5.1): a case-history generator, retrieval helpers, the answers/student notebooks
with a live Haiku reference run and prepared fallbacks, and the README section.

**Architecture:** A generator builds six history months and one test month from a scenario library, reusing Day 4's
enrichment, queue and card code; closed cases go to `case_history.csv`. A small `data/rag.py` holds summaries,
embedding, retrieval and retrieval scoring. The answers notebook is built by a script (as for 4.1), executed live,
and the student notebook is derived from it.

**Tech Stack:** pandas, numpy, scikit-learn, sentence-transformers (`paraphrase-MiniLM-L6-v2`), Day 4's
`llm_client` (Haiku 5.5 reference), nbconvert. Tests in `$SCRATCHPAD/tests/` (not committed).

**Spec:** `docs/superpowers/specs/2026-12-09-rag-case-history-lab-design.md`

## Global Constraints

- Branch `day5-rag` cut from `day4-llm-triage`. Write only in this repo. Day 2 and Day 4 data files byte-identical.
- Notebooks: `notebooks/Worksheet_5.1_RAG_Have_We_Seen_This_Before.ipynb`,
  `answers/Worksheet_5.1_RAG_Have_We_Seen_This_Before-Answers.ipynb`; `DATA_HOME='../data'`, `RANDOM_STATE=33`.
- Day 4 modules change only backward-compatibly; Day 4's notebook must still execute.
- Embedded text never contains a user name or date. Labels `compromise / attack_failed / benign`.
- Prepared files: `data/rag_*_embeddings_prepared.npy` (float16), `data/rag_llm_responses_prepared.json`.
- House style, no answer leakage, prose describes patterns. Commits end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; stage explicit paths; never stage
  `answers/Worksheet_1.1_*`, `answers/Worksheet_3.1_*`, `anaconda_projects/`, `data/dailybots.csv`, `slides/*Day4*`.

## Review Focus

1. **Embedding model unavailable:** prepared embeddings load and every retrieval step still runs (pinned Task 4).
2. **Test alert identical in format to history but different user:** name/date stripped, so retrieval is by
   behaviour (pinned Task 2 test `test_embedded_text_has_no_names`).
3. **Model cites a case ID that was not retrieved, or none:** citation check reports it, never crashes (Task 3).
4. **k larger than the corpus or 0:** `retrieve` clamps k to [1, len(corpus)] (Task 3).
5. **Reseeded generator:** queue still contains both compromises and the vendor case, or the generator fails loudly
   (Task 2 asserts in `__main__`).

---

### Task 1: Refactor enrichment for in-memory frames
**Files:** Modify `data/triage_data.py`. **Produces:** `enrich(events: DataFrame, geo: DataFrame) -> DataFrame`
(the body of `load_events` after reading CSVs); `load_events` calls it. Existing Day 4 tests stay green.
- [ ] Day 4 test suite passes before and after; commit "Factor enrichment out of load_events".

### Task 2: Case-history generator
**Files:** Create `data/generate_case_history.py`; outputs `data/case_history.csv`, `data/rag_auth_logs.csv`,
`data/rag_ip_geo.csv`, `data/rag_ground_truth.csv`. Test `$SCRATCHPAD/tests/test_case_history.py`.
**Produces:** `build_month(seed, start, scenarios, population_tag) -> (events_raw, key)`; scenario functions for
cookie replay, MFA fatigue, stuffing, spray, VPN egress, relay, CGNAT, trip, shared svc, scanner, geo-IP, new
hire, vendor remote support, stolen VPN credential (test month only). `build_history(seed) -> cases DataFrame`
with columns `case_id, month, user, date, scenario, verdict, resolution, card, summary` + `ENRICHED_COLS`.
Constants `NOVEL_USER`, `KNOWN_COMP_USER`, `VENDOR_USER`, `TEST_START`.
- [ ] Tests (RED first): 6 months; 100–150 cases; history contains ≥1 each of cookie replay, MFA fatigue,
  vendor, VPN egress, and **no** stolen-VPN case; `test_embedded_text_has_no_names` (no case `summary` or stripped
  card contains any user name or `2026-`); history and test share no `(user, date)`; test queue (Day 4
  `build_queue`, top 20) contains `NOVEL_USER`, `KNOWN_COMP_USER` and `VENDOR_USER`; Day 2/Day 4 shasum unchanged.
- [ ] Implement; tune intensities until green; commit with the test-queue mix in the message.

### Task 3: Retrieval helpers
**Files:** Create `data/rag.py`. Test `$SCRATCHPAD/tests/test_rag.py`.
**Produces:** `strip_header(card) -> str`; `summarise(events, user, date) -> str` (deterministic, behaviour only);
`load_embedder() -> model | None` (Day 3 setup-check style); `embed(texts, name, model, data_home) -> ndarray`
(encode when model, else load `rag_{name}_embeddings_prepared.npy`, assert length); `retrieve(q, corpus, k) ->
(idx, sims)` cosine, k clamped; `neighbour_scores(idx, corpus_verdicts, true_verdicts) -> dict(agreement,
knn_accuracy)`; `format_cases(cases_df) -> str` for prompts; `check_citations(reply, retrieved_ids) -> dict`.
- [ ] Tests (RED first): retrieve on toy vectors returns the right order and clamps k (Review Focus 4);
  neighbour_scores on a toy case; check_citations with uncited, invented and valid IDs (Review Focus 3);
  summarise output has no user name/date.
- [ ] Implement; green; commit.

### Task 4: Prepared embeddings
- [ ] Script `data/generate_case_history.py --embeddings` (or a function in rag.py) writes card/summary embeddings
  for history and the test queue as float16; total < 5 MB. Test: offline load path works (Review Focus 1).
- [ ] Commit generator outputs + prepared embeddings.

### Task 5: Answers notebook, live run, student notebook, README
- [ ] Build script in `$SCRATCHPAD/build_nb5.py` per spec Parts 0–4 and wrap-up; Day 4's SYSTEM_V3/PROMPT_V4/
  TRIAGE_SCHEMA copied as provided cells, schema extended with `cited_cases`.
- [ ] Execute live (Haiku via dev backend); check: Part 2 table has all three representations; novel compromise's
  neighbours majority benign; vendor case behaviour reported; prose rewritten to match patterns.
- [ ] USE_PREPARED run with no credentials and `HF_HUB_OFFLINE=1`: 0 errors.
- [ ] Derive student notebook (`solution` cells → `student_source`); leakage grep; README Day 5 section + data rows.
- [ ] Commit; final whole-branch review.
