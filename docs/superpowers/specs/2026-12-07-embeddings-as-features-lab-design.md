# Design: Embeddings as Features lab (combines Worksheets 9.1 and 9.2)

Date: 2026-12-07
Repo: `private_courses/hca/ai_cyber_bootcamp_repo` (HCA AI Cyber Bootcamp, participant-facing)

## Intent

Charles wants one longer lab that replaces Worksheets 9.1 (SQL injection classification with embeddings) and
9.2 (shadow-IT detection with embedding similarity) from `private_courses/hca/ai_cyber_bootcamp/`.

**The one thing students must leave with:** an embedding model turns text into an ordinary numeric feature
vector, and once you have those vectors, the standard toolbox (classifiers, similarity search, clustering)
applies to any security text problem. The lab makes that point by computing embeddings once per dataset and
then feeding *the same kind of vector* to three different tools for three different cyber problems.

## Goals

- Show embeddings are features: put them side by side with hand-crafted lexical features on the same task.
- Show the same embedding approach working for three problem shapes:
  1. **Classification** (labels available): SQL injection detection.
  2. **Similarity search** (one example of what you want, no labels): finding account-signup / verification
     emails to surface shadow IT.
  3. **Clustering** (no labels, no example): discovering the signup-email group without describing it first.
- Match the house style of Worksheets 1.1 and 2.1 in this repo (see "Format" below).
- Run on a student laptop CPU in 90 to 120 minutes total, including model download.

## Non-goals

- Teaching how transformers or embedding models work internally (that is the slide deck's job).
- Fine-tuning an embedding model, or using a hosted embedding API. Everything runs locally with
  `sentence-transformers`.
- LLM prompting or generative use of models.
- Introducing a SQL tokenizer (the old 9.1 mentions one as an aside; drop it).

## Anti-goals (would make it a failure even if it runs)

- A notebook that reads as "9.1 then 9.2 pasted together". The parts must share one through-line and refer
  back to each other.
- Any step that takes more than ~3 minutes on a laptop CPU with no way to skip it.
- Leaking the label through a feature (the synthetic set's `injection_type` column, see below) without
  calling it out.
- Answers leaking into the participant notebook.

## Constraints

- **Repo layout and naming** (from this repo and the parent `CLAUDE.md`): student notebook in `notebooks/`,
  answer notebook in `answers/`, data in `data/`, loaded by relative path `../data/...`. Filenames use the
  existing underscore style: `Worksheet_3.1_Embeddings_as_Features.ipynb` and
  `Worksheet_3.1_Embeddings_as_Features-Answers.ipynb` (Day 3, confirmed).
- Data path variable is `DATA_HOME = '../data'` (as in 2.1), plus `RANDOM_STATE = 33`.
- `requirements.txt` gains `sentence-transformers` (pulls in `torch`). Use model
  `paraphrase-MiniLM-L6-v2` (384 dims, ~90 MB download), the same one the deck and old worksheets use.
- Device selection: use `mps` / `cuda` if available, else CPU, as the old 9.2 does. Must work on plain CPU.
- Data files copied from `private_courses/hca/ai_cyber_bootcamp/data/`:
  - `enriched_sql_injection_dataset_1000.csv` (1,000 rows, ChatGPT-generated, 500 safe / 500 injection;
    has pre-computed lexical columns `length, num_keywords, has_comment, num_quotes, num_semicolons,
    has_union, has_exec, has_sleep` and a label-leaking `injection_type`).
  - `Modified_SQL_Dataset.csv` (30,919 rows, Kaggle, `Query`/`Label`, 63% / 37%; 14 duplicates;
    a few very long queries up to 5,370 chars).
  - `clean_email.csv` (148,000 rows, 28 MB; 105,150 unique non-empty subjects; columns include
    `from_email_complete_domain` and `subject`). Mostly one Gmail inbox (~135k rows) plus a few other
    recipients; already public in the existing course repo, so committing it here exposes nothing new.
- Student-generated artifacts (cached embeddings, pickles) are gitignored; the prepared embedding files are the exception (see Decisions after review).

## Approaches considered

- **A. Tight merge:** Part 0 intro, Part 1 = 9.1, Part 2 = 9.2. Fast to build, but students could leave
  thinking embeddings are "for classification, and also for search", rather than a general feature
  representation. Rejected.
- **B. One representation, three problems (chosen by Charles):** embeddings compared head-to-head with
  hand-crafted features, then reused for similarity search and clustering, ending with a summary of
  problem → features → tool. Longer (90-120 min) but it is the version that teaches the actual point,
  and it matches the length of the Day 1 and Day 2 labs.
- Keeping 9.1 and 9.2 as two notebooks with a shared intro was considered and dropped: it does not deliver
  "one longer lab".

## Structure of the lab

Opening markdown (house style): logo, title, a short framing paragraph, a Part table, **Time: 90 to 120
minutes**, and a note on the data (synthetic vs real, the inbox is real metadata only).

### Part 0: What an embedding actually is (~10 min)

- Load the model once (it is reused for the whole lab).
- Encode a handful of short security phrases (e.g. "please verify your email", "confirm your email address",
  "your verification code is 123456", "25% off everything this weekend", a SQL query, a SQLi payload).
- Show the shape (384 numbers), print a few raw values ("these are just features"), and show a cosine
  similarity matrix as a heatmap.
- Task: predict which pairs will be close before running; note that similar meaning with different words
  lands close, and same words with different meaning ("one-time code" vs "one-time discount") may not.
- Teaching line: *an embedding is a fixed-length numeric feature vector for a piece of text; everything you
  already know about features applies.*

### Part 1: Classification — SQL injection (~35 min)

1A. Load the synthetic set. Task: inspect columns. Students should spot that `injection_type` is
"none" exactly when `label == "safe"`; call out that it is the label in disguise and must be excluded.

1B. **Hand-crafted baseline.** Train a `RandomForestClassifier` on the eight lexical columns
(25% test split, `random_state=RANDOM_STATE`). Classification report + confusion matrix.

1C. **Embedding features.** Encode each query, stack into an `(n, 384)` matrix, train the same classifier
the same way. Compare. Expect both near-perfect on synthetic data; the lesson is that the embedding matrix
went into exactly the same `.fit()` call as the hand-built columns.

1D. **Write the feature function.** The Kaggle set has only raw text. Students write
`lexical_features(query) -> dict` reproducing the eight columns (keyword list, quote/semicolon counts,
`union`/`exec`/`sleep` flags, comment markers). Check it approximately reproduces the synthetic set's
columns. This is "the work hand-crafted features cost you", which embeddings skip.

1E. **Real data and the generalization test.** On the Kaggle set:
- train/test within Kaggle for both feature sets (expect both good, embeddings likely ahead);
- **train on synthetic, test on Kaggle** for both feature sets. Expect a large drop.
Discussion markdown: a model is only as good as how closely training data matches what it will see; a
1,000-row ChatGPT set does not look like real traffic. Builder should report the actual numbers and write
the discussion to match them (do not assume which feature set degrades more).

1F. Try it yourself: `is_possibly_malicious(query)` wrapper using the Kaggle-trained embedding model, with
a couple of examples, including an obfuscated payload.

Encoding speed note: ~31k Kaggle queries encode in roughly a minute or two on CPU with `batch_size` set;
students must call `model.encode(list_of_texts, batch_size=..., show_progress_bar=True)` on the whole list,
not `.apply()` row by row (the old notebooks do the slow way; fix it and say why).

### Part 2: Similarity search — shadow IT (~25 min)

Scenario (from 9.2): find services employees signed up for by spotting account-verification emails, then
list the sender domains.

2A. Load emails, drop empty subjects, normalize (lowercase, strip, newlines → spaces).

2B. **Keyword baseline first.** A regex for verify/confirm/activate/welcome/one-time/code. Count hits and
look at a sample: many are marketing ("welcome to miami", "one-time discount"). This is the hand-crafted
equivalent for this problem.

2C. **Encode unique subjects only.** Deduplicate, then encode. To stay under the time budget, the lab works
on a fixed random sample of emails (size chosen by the builder so encoding is ≤ ~3 min on an M-series or
recent x86 laptop CPU; target ~30-40k unique subjects) with `random_state=RANDOM_STATE`. Provide a
**breakpoint**: cache the embedding matrix to `../data/email_subject_embeddings_cache.npy` (gitignored; a committed `_prepared.npy` is the fallback) and a
cell that loads it if present, mirroring the breakpoint pattern in Worksheet 1.1. Map embeddings back to
all emails by subject.

2D. Score every subject against a reference phrase ("please verify your email") with cosine similarity,
using vectorized `cosine_similarity(matrix, ref)` rather than per-row apply.

2E. **Pick a threshold.** Look at subjects around several cutoffs, choose one, list distinct
`from_email_complete_domain` values above it. Compare to the keyword baseline: what did each catch that the
other missed?

2F. **Several reference phrases.** Encode 3-5 phrasings (verify email, confirm your account, your
verification code, welcome to your new account, reset your password) and take the max similarity per
subject. Show this finds more of the right thing than one phrase.

### Part 3: Clustering — no labels, no reference phrase (~20 min)

3A. Run `KMeans` on the Part 2 subject embeddings (same matrix, no re-encoding). Builder chooses `k`
(roughly 20-40) so that an account/verification cluster reliably emerges with `RANDOM_STATE`.

3B. For each cluster, print size and a few sample subjects (or the subjects nearest the centroid). Task:
find the cluster(s) that are signup/verification emails and name a few others (shipping, sales, newsletters,
banking alerts).

3C. Cross-check: how much does the "verification" cluster overlap with the Part 2 similarity hits? This
ties back to Day 2's clustering: the same algorithm, now running on embedding features.

### Wrap-up (~5 min)

Markdown table: problem | labels? | features | tool | lab part. Rows: SQLi (yes, embeddings vs lexical,
random forest), shadow IT search (no, embeddings, cosine similarity), shadow IT discovery (no, embeddings,
K-Means). Close with a short list of other cyber uses students could try with the same recipe (phishing
email classification, log-line clustering, alert deduplication, matching CVE descriptions to tickets),
phrased as "where else this works", not as new tasks.

## Format (house style from 1.1 / 2.1)

- First cell: logo `<img src="../img/GTK_Logo_Social_Icon.jpg" width=175 align="right" />`, `# Worksheet
  3.1: Embeddings as Features`, framing paragraph, Part table, time, data note.
- Imports cell titled `# Load Libraries - Make sure to run this cell!`, `warnings` suppressed,
  `DATA_HOME`, `RANDOM_STATE`.
- `# Part N: ...` headings, `## Task NX: ...` subheadings, each task with numbered instructions and hints;
  short discussion markdown after results.
- Student notebook: identical markdown, code cells for tasks left with a comment stub (`# Your code here`);
  provided helper/setup cells kept. Answers notebook: title suffixed ` - Answers`, all cells filled and
  executed with outputs saved.
- British/American spelling: follow 2.1 (it uses "organisation"); keep consistent within the notebook.

## Other deliverables

- `requirements.txt`: add `sentence-transformers`.
- `.gitignore`: add `data/*_cache.npy` (student-generated caches).
- `README.md`: a new Day 3 section in the same format as Day 1 and 2 (link, one-paragraph pitch, numbered
  part list, time).
- Copy the three data files into `data/`.

## Slides (Day 3 deck)

Deck: the open Keynote document **"Module 9 - Artificial Intelligence Introduction and Theory copy"**
(already restyled to the Day 1 theme, 960x540). The original Module 9 deck is not touched. Slide numbers
below are as of 2026-12-07; locate slides by title, not number, since deletions shift them.

**Remove all old worksheet slides** (Charles's request). These are the "In Class Exercise" slides that
point at the old course's worksheets, none of which exist in this repo:

| Now | Title | Points at |
|---|---|---|
| 30 | In Class Exercise | Worksheet 9.1: Classification with Embeddings |
| 35 | In Class Exercise | Worksheet 9.2: Unsupervised Learning with Embeddings |
| 75 | In Class Exercise | Worksheet 9.4: Tokenizers & Embeddings (+ 9.3 PyTorch) |
| 81 | In Class Exercise | Worksheet 9.5: Attention and Your First GPT |
| 105 | In Class Exercise | Worksheet 9.6: Fine Tuning and Poisoning |

**Add 8 slides** in the embeddings section, in this order relative to existing slides:

1. After *Key Concept: Embeddings* (26):
   - **Embeddings are just features**: hand-built columns (length, num_quotes, has_union…) beside a
     384-number embedding row; both feed the same `clf.fit(X, y)`. Diagram from Keynote shapes.
   - **Measuring closeness: cosine similarity**: what the score means (1 same direction, 0 unrelated);
     example pair "your one-time code" vs "your one-time discount".
2. After the second *Embeddings as Features* (29):
   - **Hand-built vs. embedding features**: trade-off table (effort, explainability, robustness to
     obfuscation, compute cost).
   - **Will it work on real data?**: train on a 1,000-row ChatGPT set, test on real traffic; training data
     must look like production.
3. After the last *Grouping Unlabeled Data* (34):
   - **Similarity search: picking a cutoff**: lower cutoff = more found, more junk; several reference phrases
     with max score beat one.
   - **Clustering embeddings**: K-Means on the same vectors finds groups nobody described; callback to Day 2.
   - **One representation, many problems**: summary table problem → labels? → tool, plus other cyber uses
     (phishing, log-line clustering, alert deduplication).
   - **In Class Exercise**: "Complete Worksheet 3.1: Embeddings as Features", built like the existing
     exercise slides (centred title, worksheet line below).

Style: Day 1 masters (cream "Title + Bullets" for content, the existing exercise-slide layout for the
exercise slide), Space Grotesk titles, Inter body, gold accents and navy text as in Day 1. Diagrams and
tables are built from Keynote shapes/tables, not images. Each new slide gets speaker notes naming the lab
part it sets up. Slide content must agree with the numbers the answers notebook actually produces, so
the slides are written **after** the notebook runs.

Verification: export the deck to images and review every new slide and its neighbours; confirm no
"Worksheet 9." text remains anywhere in the deck.

## Verification

- Execute the answers notebook top to bottom from inside `answers/` in a clean venv built from
  `requirements.txt`; it must run without errors and the total wall time recorded.
- Confirm the student notebook contains no answer code (diff code cells against answers).
- Confirm discussion text matches the numbers actually produced.

## Left to the builder

- Exact sample size for the email set and `k` for K-Means (within the constraints above).
- Exact phrases for Part 0 and Part 2F.
- Keyword list for `lexical_features`.
- Plot choices.

## Calls I made (Charles to check)

- Worksheet 3.1 / Day 3 README section (confirmed).
- Old 9.1/9.2 in `private_courses/hca/ai_cyber_bootcamp/` are left untouched; the new lab lives only in
  this repo.
- The SQL tokenizer aside from old 9.1 and the `fasttext` mention from old 9.2 are dropped.
- Email set is sampled for laptop speed rather than encoding all 105k unique subjects.

## Decisions after review

- **Day 3, Worksheet 3.1** (confirmed by Charles). Taught after the restyled Module 9 deck, which covers
  embeddings conceptually, so Part 0 stays short.
- **Prepared embeddings are committed** (my call, pending Charles's check): float16 `.npy` files for the
  sampled email subjects and for the Kaggle queries, plus the synthetic SQLi set if small, in `data/`
  with names ending `_prepared.npy`. Each encoding step gets a breakpoint cell that loads the prepared
  file. This covers slow laptops and Hugging Face being blocked mid-class. `.gitignore` ignores
  student-generated `data/*_cache.npy`, not the prepared files. Keep the total added size under ~60 MB.
- **Network:** assume students can pip install and reach Hugging Face. Add a short "check your setup"
  cell at the top of the notebook that loads the model and encodes one sentence, so failures show up in
  the first minute. Part 0 needs the live model, so if it fails, the student pairs with a neighbour for
  Part 0 and uses the prepared embeddings from Part 1 on.
