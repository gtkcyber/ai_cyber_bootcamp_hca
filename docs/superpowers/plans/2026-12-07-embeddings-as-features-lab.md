# Worksheet 3.1 Embeddings as Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Day 3 lab (Worksheet 3.1, student + answers notebooks, data, prepared embeddings, README)
and update the Day 3 Keynote deck (8 new slides, 5 old worksheet slides removed).

**Architecture:** A one-off generator script produces committed float16 embedding files from fixed,
deterministic samples. The answers notebook is the source of truth; answer cells carry the cell tag
`solution`, and the student notebook is derived from it mechanically. Slides are added through Keynote
AppleScript after the answers notebook has run, so their numbers match.

**Tech Stack:** Python 3.13 venv, pandas, numpy, scikit-learn, matplotlib/seaborn, sentence-transformers
(`paraphrase-MiniLM-L6-v2`), Jupyter `nbconvert --execute`, Keynote via `osascript`.

**Spec:** `docs/superpowers/specs/2026-12-07-embeddings-as-features-lab-design.md`

## Global Constraints

- Repo root: `/Users/charlesgivre/Documents/CG_Consulting/gtk_cyber/private_courses/hca/ai_cyber_bootcamp_repo`.
- Files: `notebooks/Worksheet_3.1_Embeddings_as_Features.ipynb`,
  `answers/Worksheet_3.1_Embeddings_as_Features-Answers.ipynb`.
- Constants in the notebook's first code cell: `DATA_HOME = '../data'`, `RANDOM_STATE = 33`,
  `MODEL_NAME = 'paraphrase-MiniLM-L6-v2'`, `EMAIL_SAMPLE_SIZE = 50_000`.
- Device: `mps` if available, else `cuda` if available, else `cpu`. Must run on CPU.
- Encode lists with `model.encode(texts, batch_size=64, show_progress_bar=True)`, never row-by-row `.apply`.
- Any single live encoding step ≤ ~3 minutes on a laptop CPU, and each one has a breakpoint that loads a
  prepared file.
- Prepared files: `data/sqli_synthetic_embeddings_prepared.npy`, `data/sqli_kaggle_embeddings_prepared.npy`,
  `data/email_subject_embeddings_prepared.npy`; float16; total ≤ 60 MB. Student caches end `_cache.npy` and are gitignored.
- House style from `answers/Worksheet_2.1_*`: logo cell, `# Part N:` / `## Task NX:` headings, Part table,
  **Time: 90 to 120 minutes**, `# Load Libraries - Make sure to run this cell!`, warnings suppressed,
  British spelling ("organisation", "neighbour") as in 2.1.
- `injection_type` is never used as a feature, and the notebook says why.
- No answer code in the student notebook.
- Deck: Keynote doc `Module 9 - Artificial Intelligence Introduction and Theory copy`; the original
  Module 9 deck and the Day 1 deck are not modified. Find slides by title, not number.
- Commits: stage explicit paths only. Never stage `answers/Worksheet_1.1_*` (unrelated local edit) or
  `anaconda_projects/`. End messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Notebook launched from the repo root** (so `../data` is wrong): the first cell must stop with a
   message saying to open the notebook from `notebooks/`, not a pandas `FileNotFoundError` three cells later.
2. **Hugging Face blocked or offline**: the setup-check cell must catch the load failure, print what to do
   (pair up for Part 0, use prepared embeddings), and set `MODEL_OK = False` so later breakpoint cells load
   prepared files instead of crashing.
3. **Prepared embeddings out of step with the student's sample** (different pandas version, different
   cleaning): loaders assert row count matches, and when `MODEL_OK`, re-encode 5 rows and require cosine
   similarity > 0.99 with the prepared rows.
4. **Messy SQL input**: the Kaggle set has 1 blank query and queries up to 5,370 characters;
   `lexical_features('')` must return all-zero features, and the blank row is dropped before encoding.
5. **K-Means cluster numbering changes between runs/versions**: never hardcode a cluster id in code or
   text; find the signup cluster as the one with the highest mean similarity to the reference phrases.

---

### Task 1: Environment, data and repo plumbing

**Files:**
- Modify: `requirements.txt` (add `sentence-transformers`)
- Modify: `.gitignore` (add `data/*_cache.npy`)
- Create (copy from `../ai_cyber_bootcamp/data/`): `data/enriched_sql_injection_dataset_1000.csv`,
  `data/Modified_SQL_Dataset.csv`, `data/clean_email.csv`
- Commit also: the spec and this plan under `docs/superpowers/`

**Interfaces:**
- Produces: `venv/` (gitignored) built with `/opt/homebrew/bin/python3.13 -m venv venv` and
  `venv/bin/pip install -r requirements.txt nbconvert ipykernel`. All later tasks run Python as `venv/bin/python`.

- [ ] **Step 1:** Edit `requirements.txt` and `.gitignore`; copy the three CSVs.
- [ ] **Step 2:** Build the venv. Verify:
  `venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; print(S('paraphrase-MiniLM-L6-v2').encode(['hi']).shape)"`
  Expected: `(1, 384)`.
- [ ] **Step 3:** Verify data: `venv/bin/python -c "import pandas as pd; print(pd.read_csv('data/Modified_SQL_Dataset.csv').shape, pd.read_csv('data/enriched_sql_injection_dataset_1000.csv').shape, pd.read_csv('data/clean_email.csv').shape)"`
  Expected: `(30919, 2) (1000, 11) (148000, 12)`.
- [ ] **Step 4:** `git check-ignore data/x_cache.npy` prints the path; `git check-ignore data/x_prepared.npy` prints nothing.
- [ ] **Step 5: Commit** `requirements.txt .gitignore data/*.csv docs/superpowers/` — "Add Day 3 data and embedding dependency".

### Task 2: Prepared embeddings generator

**Files:**
- Create: `data/generate_prepared_embeddings.py` (sits beside `generate_auth_logs.py`, same role)
- Create (output): the three `_prepared.npy` files

**Interfaces:**
- Produces, importable by the notebook (`sys.path` to `../data`) **and** run as a script:
  - `clean_subject(s: str) -> str`: replace `\n` with space, strip, lowercase.
  - `load_email_subjects(data_home: str, sample_size: int = 50_000, random_state: int = 33) -> tuple[pd.DataFrame, list[str]]`:
    reads `clean_email.csv`, drops NaN subjects, `sample(sample_size, random_state=random_state)`, applies
    `clean_subject`, returns `(sampled_emails, sorted(unique non-empty subjects))`.
  - `load_kaggle_queries(data_home: str) -> pd.DataFrame`: reads `Modified_SQL_Dataset.csv`, drops rows whose
    `Query` is blank after strip, `reset_index(drop=True)`.
  - Row order of each prepared file = synthetic CSV row order; `load_kaggle_queries` order; sorted unique subjects.
- The notebook defines its own visible cleaning code for teaching, but must produce the same order; Task 4
  checks this.

- [ ] **Step 1:** Write the script; `__main__` encodes all three sets on `device='cpu'`, prints wall time
  per set, saves float16.
- [ ] **Step 2:** Run `cd data && ../venv/bin/python generate_prepared_embeddings.py`. Expected: shapes
  `(1000, 384)`, `(30918, 384)`, `(39463, 384)`; email encode time printed.
- [ ] **Step 3:** If the email CPU encode time is over 180 s, lower `EMAIL_SAMPLE_SIZE` (both here and in
  Global Constraints usage in the notebook) until it is ≤ 180 s, and re-run. Record the final size and time
  in the commit message.
- [ ] **Step 4:** `du -ch data/*_prepared.npy` total ≤ 60 MB.
- [ ] **Step 5: Commit** the script and the three `.npy` files — "Add prepared embeddings for Worksheet 3.1".

### Task 3: Answers notebook, setup + Part 0 + Part 1

**Files:**
- Create: `answers/Worksheet_3.1_Embeddings_as_Features-Answers.ipynb`

**Interfaces:**
- Consumes: Task 2 loader functions and prepared files.
- Produces (variables later parts and slides rely on): `model`, `MODEL_OK`, `DEVICE`; `sqli_synth`,
  `sqli_kaggle` DataFrames; `X_lex_synth`, `X_emb_synth`, `X_lex_kaggle`, `X_emb_kaggle`; function
  `lexical_features(query: str) -> dict` returning keys `length, num_keywords, has_comment, num_quotes,
  num_semicolons, has_union, has_exec, has_sleep`; function `embed(texts: list[str], prepared: str) -> np.ndarray`
  (encodes when `MODEL_OK`, caching to `<name>_cache.npy`; else loads `<name>_prepared.npy`; asserts length);
  a results table `part1_results` with columns `features, train_on, test_on, precision, recall, f1` (injection class);
  function `is_possibly_malicious(query: str) -> bool`.
- Every answer code cell has metadata `"tags": ["solution"]`; provided cells (imports, setup check,
  helpers like `embed`) have no tag.

- [ ] **Step 1:** Write opening markdown per spec (Part table, time, data note) and the imports/constants cell
  with the repo-root guard (Review Focus 1) and setup check (Review Focus 2).
- [ ] **Step 2:** Part 0 per spec: ~6 phrases incl. "your one-time code" and "your one-time discount",
  shape print, cosine heatmap, discussion.
- [ ] **Step 3:** Part 1 tasks 1A–1F per spec. 1A shows `pd.crosstab(injection_type, label)`. Classifier for all
  runs: `RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)`, `test_size=0.25`,
  `stratify=y`. 1D asserts `lexical_features` reproduces the synthetic CSV's `num_quotes`, `num_semicolons`,
  `has_union` exactly and `length` exactly; `num_keywords` within ±1 on ≥ 95% of rows (keyword list is the
  builder's choice). `lexical_features('')` returns all zeros (Review Focus 4).
- [ ] **Step 4:** Execute: `cd answers && ../venv/bin/jupyter nbconvert --to notebook --execute --inplace "Worksheet_3.1_Embeddings_as_Features-Answers.ipynb" --ExecutePreprocessor.timeout=900`.
  Expected: exit 0.
- [ ] **Step 5:** Read `part1_results` from the executed outputs and rewrite the 1E discussion markdown to match
  the actual numbers (do not assume which feature set degrades more). Re-execute; exit 0.
- [ ] **Step 6: Commit** — "Add Worksheet 3.1 answers: setup, Part 0, Part 1".

### Task 4: Answers notebook, Part 2 + Part 3 + wrap-up

**Files:**
- Modify: `answers/Worksheet_3.1_Embeddings_as_Features-Answers.ipynb`

**Interfaces:**
- Consumes: `embed`, `model`, `MODEL_OK`, Task 2 `clean_subject`/sampling rule.
- Produces: `emails` (sampled, cleaned), `subjects` (sorted unique), `X_subj` (embeddings),
  `REFERENCE_PHRASES: list[str]` (3–5 phrasings per spec), columns `sim_verify` (single phrase) and
  `sim_max` (max over phrases) on `emails`; `THRESHOLD: float`; `keyword_hits` boolean column;
  `kmeans` and `emails['cluster']`; `signup_cluster: int` chosen by highest mean `sim_max`.

- [ ] **Step 1:** 2A–2F per spec. Sampling in the notebook must give the same `subjects` list as Task 2:
  add a provided (untagged) assert cell `assert subjects == load_email_subjects(DATA_HOME)[1]` plus the
  Review Focus 3 spot-check inside `embed`.
- [ ] **Step 2:** 3A–3C: `KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)`, `k` chosen in 20–40 so a
  signup cluster appears; select `signup_cluster` per Review Focus 5; overlap with `sim_max >= THRESHOLD` reported.
- [ ] **Step 3:** Wrap-up markdown table and "where else this works" list per spec.
- [ ] **Step 4:** Execute as Task 3 Step 4, from a clean state (delete any `data/*_cache.npy` first) and time
  it: `time ../venv/bin/jupyter nbconvert ...`. Expected: exit 0; record wall time.
- [ ] **Step 5:** Execute again with the model forced unavailable (`HF_HUB_OFFLINE=1` and a temporary empty
  `HF_HOME`) to prove the prepared-file path. Expected: exit 0 except Part 0 cells, which must print the
  "pair with a neighbour" message rather than raise. (Part 0 cells guard on `MODEL_OK`.)
- [ ] **Step 6:** Rewrite Part 2/3 discussion markdown to match actual outputs (threshold examples, which
  domains, cluster contents). Re-execute normally; exit 0.
- [ ] **Step 7: Commit** — "Add Worksheet 3.1 answers: Parts 2 and 3".

### Task 5: Student notebook and README

**Files:**
- Create: `notebooks/Worksheet_3.1_Embeddings_as_Features.ipynb`
- Modify: `README.md` (add `## Day 3` section after Day 2)

**Interfaces:**
- Consumes: the executed answers notebook and its `solution` tags.

- [ ] **Step 1:** Derive the student notebook with a throwaway script in the session scratchpad (not committed):
  copy answers notebook; title drops ` - Answers`; every `solution`-tagged cell's source becomes
  `# Your code here` (keep any leading comment lines that state the task); clear all outputs and execution counts.
- [ ] **Step 2:** Verify no leakage: no code cell source in the student notebook that is tagged `solution`
  contains anything other than comments/`# Your code here`; grep the student notebook for `RandomForestClassifier(`,
  `KMeans(`, `cosine_similarity(` — each may appear only in untagged provided cells. Also confirm untagged
  provided cells still run: execute the student notebook up to the first solution cell (it should fail only
  with `NameError` at a stub, not earlier).
- [ ] **Step 3:** README Day 3 section in the Day 1/2 format: link, one-paragraph pitch, numbered parts, time,
  and a line on the prepared-embeddings fallback.
- [ ] **Step 4: Commit** — "Add Day 3 lab: Embeddings as Features" (student notebook + README).

### Task 6: Day 3 deck slides

**Files:**
- Modify: Keynote doc `Module 9 - Artificial Intelligence Introduction and Theory copy` (iCloud:
  `GTK Cyber/Blackhat 2026/AI Cyber Bootcamp/`). Not in git.

**Interfaces:**
- Consumes: actual numbers from the executed answers notebook (`part1_results`, threshold, cluster) for
  slides "Will it work on real data?", "Similarity search: picking a cutoff", "Clustering embeddings".
- Masters (by index in this doc): 4 = cream "Title + Bullets", 7 = cream "DEFAULT copy" (title only),
  3 = navy "Title". Title font `SpaceGrotesk-Bold`, body `Inter-Regular`.

- [ ] **Step 1:** Duplicate the Keynote file first as a backup (Finder copy with suffix ` backup 2026-12-07`).
- [ ] **Step 2:** Delete the five "In Class Exercise" slides whose body mentions `Worksheet 9.` (titles
  located by script, expected 5 matches; stop if the count differs).
- [ ] **Step 3:** Insert the 8 slides at the positions in the spec's Slides section (anchored after slides
  titled "Key Concept: Embeddings", the second "Embeddings as Features", and the last "Grouping Unlabeled Data"),
  using master 4 for content slides and the old exercise-slide layout (master 7, centred title + body line)
  for "In Class Exercise". Diagrams/tables from Keynote shapes/tables. Speaker notes name the lab part.
- [ ] **Step 4:** Verify: export slide images; review each new slide and its neighbours for overflow,
  overlap and white-on-cream text; script check that no slide text contains `Worksheet 9.`. Expected: 0 matches,
  slide count = previous − 5 + 8.
- [ ] **Step 5:** Save the Keynote document.

### Task 7: Final verification

- [ ] **Step 1:** Fresh clone check: `git clone . "$SCRATCHPAD/clone"` (`$SCRATCHPAD` = the session scratchpad directory), build venv there,
  run the answers notebook from `answers/`; exit 0.
- [ ] **Step 2:** `git status` shows only the unrelated pre-existing changes (`answers/Worksheet_1.1_*`,
  `anaconda_projects/`) and nothing from this work uncommitted.
- [ ] **Step 3:** Report to Charles: wall times (clean run, offline run), prepared file sizes, final email
  sample size, Part 1 numbers, and screenshots of the new slides.
