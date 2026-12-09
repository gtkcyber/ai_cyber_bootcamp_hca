# Design: RAG over Case History lab ("Have we seen this before?")

Date: 2026-12-09
Repo: `private_courses/hca/ai_cyber_bootcamp_repo` (GitHub `gtkcyber/ai_cyber_bootcamp_hca`, participant-facing)

## Intent

Charles wants a RAG lab centred on **log anomalies**. RAG does not find anomalies (detection does, Day 2); it
helps an analyst understand one by answering **"have we seen this before, and what did we decide?"**

The lab completes the course arc: Day 2 detects, Day 4 triages with hand-picked examples, Day 5 *retrieves* the
right examples automatically from a history of closed cases.

**The one thing students must leave with:** retrieval quality decides answer quality. What you embed, how many
neighbours you take and what you tell the model to do with them are design choices you measure, and when the
history has never seen something, retrieval can make the model confidently *worse*.

## Goals

- Build a retrieval corpus of closed cases (alert card, verdict, resolution note) and a retriever over it.
- Show that **what you embed** matters: compare embedding raw cards, short written summaries, and Day 2's numeric
  features, scored by whether retrieved neighbours have the right verdict.
- Retrieval-augmented triage: Day 4's structured prompt, with retrieved cases instead of fixed examples; the
  model must cite the case IDs it used. Score against ground truth next to Day 4's best prompt.
- Show where it breaks: a **novel attack** with no precedent, whose nearest neighbours are confidently wrong;
  and a short demo that counting/aggregation questions are query jobs, not retrieval jobs.
- House style and "fails instructively, then what works" pattern of Worksheets 1.1–4.1.

## Non-goals

- Retrieval over documents (ATT&CK, Sigma, runbooks) and document chunking (option B, not chosen).
- A vector database product, LangChain, or Vertex embeddings. Retrieval is local and visible.
- Agents, tool calling, fine-tuning. Prompt injection (later lab).
- Re-teaching detection or alert cards.

## Anti-goals

- Retrieval that "wins" only because the test alerts are near-duplicates of history (leakage). Test month must
  be generated independently, with different users and dates, so similarity reflects pattern, not identity.
- A novel-attack part where the model gets it right anyway, so there is no lesson; or one that is contrived
  (the attack must be realistic for authentication logs).
- Prose quoting exact LLM output or scores; prose must survive run-to-run and model variation.
- Real data or PHI anywhere. Answers leaking into the student notebook.
- Token use per student above Day 4's budget (target under 500k tokens).

## Constraints

- Files: `notebooks/Worksheet_5.1_RAG_Have_We_Seen_This_Before.ipynb`,
  `answers/Worksheet_5.1_RAG_Have_We_Seen_This_Before-Answers.ipynb`. `DATA_HOME = '../data'`, `RANDOM_STATE = 33`.
- Depends on Day 4's modules: `triage_data.py` (`load_events`, `build_features`, `build_queue`, `alert_card`),
  `triage_scoring.py`, `llm_client.py` (`ask`, `preflight`, prepared answers). Extend them only in
  backward-compatible ways; Day 4's notebook must still run unchanged.
- Embeddings: Day 3's `sentence-transformers` model `paraphrase-MiniLM-L6-v2` on CPU (already in
  `requirements.txt`). Retrieval: numpy cosine similarity, top-k. Encoding must take < 2 min on a laptop CPU; ship
  prepared embeddings (`_prepared.npy`) as Day 3 does, for students whose model download fails.
- LLM: same Vertex `ask()` and `USE_PREPARED` fallback as Day 4; prepared answers file
  `data/rag_llm_responses_prepared.json`.
- Day 2 and Day 4 data files must stay byte-identical.

## Approaches considered

- **A. Case-history RAG (chosen by Charles).** Retrieve similar past investigated alerts as precedent.
- **B. Knowledge RAG** over ATT&CK / Sigma / event-ID docs to explain anomalies. Teaches chunking; harder to
  score; licence checks on public corpora. Not chosen.
- **C. RAG over raw logs.** Breaks on counting/time-window questions. Kept only as a short demonstration inside A.
- Retrieval stack (my call): local embeddings + numpy over LangChain/Chroma (hides the mechanics, adds setup
  risk) and over Vertex embeddings (second cloud dependency; prepared fallback harder).

## Data

New generator `data/generate_case_history.py`, reusing Day 2/Day 4 generator helpers (import, don't edit), with a
**scenario library** of planted cases parameterised by user, day and intensity:
- compromises: session-cookie replay (Day 2 style), MFA fatigue (Day 4 style);
- failed attacks: credential stuffing burst, password spray;
- benign: VPN egress, privacy relay tablet, carrier NAT, business trip, shared service account, vulnerability
  scanner, bad geo-IP block, new hire.

It writes:
- `case_history.csv`: one row per closed case from **six past months** (each month generated with a random
  scenario mix over a random population, then queued with Day 4's `build_queue`, top 20 per month, ~120 cases):
  `case_id, month, user, date, card, verdict (compromise|attack_failed|benign), resolution` plus the Day 2
  numeric feature columns. `resolution` is a 1–2 sentence analyst note, templated per scenario with variation
  (e.g. "Confirmed with user; corporate VPN egress via Ashburn. Closed as benign."). Unlabelled queued days get a
  benign note ("Normal activity for this account; detector noise.").
- `rag_auth_logs.csv`, `rag_ip_geo.csv`, `rag_ground_truth.csv`: the **new month** (test set), generated
  independently.

The new month contains:
- a known compromise type with precedent in history (cookie replay or MFA fatigue) → retrieval should help;
- failed attacks and benign oddities with precedent;
- **one novel compromise with no precedent: a stolen VPN credential.** The attacker logs in through the
  corporate VPN egress (hosting ASN, Ashburn), which history repeatedly closed as benign. The tell-tale signs are
  in the card (new device and user agent, the user has never used the VPN, unusual hours, MFA prompt approved
  once), but the nearest neighbours are all "VPN egress, benign". Builder confirms with the actual retriever that
  the top-k neighbours are majority benign VPN cases.

Queue for the new month: Day 4's `build_queue`, top 20; the novel compromise and the known compromise must both
be in it (tune intensities as Day 4 did).

## Structure (90–120 min)

Opening markdown: house style; framing (Day 4's v5 used three hand-picked examples; what if the system picked
them from every case you've ever closed?); Part table; time; synthetic-data and numbers-differ notes.

### Part 0: Setup (~5 min)
Imports, repo-root guard, `USE_PREPARED`, `llm.configure` + `preflight()` (as Day 4), embedding model load with
the Day 3 setup check and prepared-embeddings fallback.

### Part 1: The case history (~10 min)
Load `case_history.csv`; verdict counts per month; read three cases (card, verdict, resolution). Task: which
kinds of cases dominate the history, and what does that mean for retrieval? (Mostly benign.)

### Part 2: Retrieval, and what to embed (~30 min)
- 2A: embed the raw card text for every case; write `retrieve(query_vec, k)` (cosine, top-k); retrieve for one
  new alert and read the neighbours.
- 2B: **score retrieval** without any LLM, using the new month's queue and its ground truth: *neighbour verdict
  agreement* (share of top-k with the alert's true verdict) and *majority-vote accuracy* (k-NN classifier).
- 2C: two other representations: a short written **summary** of each card (provided `summarise_card()`,
  deterministic, no LLM: e.g. "successful logins from a hosting network in GB on a new device at night after 9
  rejected MFA prompts"), and Day 2's **numeric features** (standardised). Compare all three in one table; vary k.
- Discussion: raw cards are dominated by formatting and numbers; summaries put the meaning in words; features
  are exact but lose the story. Builder reports actual numbers and writes the discussion to match.

### Part 3: Retrieval-augmented triage (~30 min)
- 3A: prompt = Day 4's best system prompt (role, labels, rubric) + the **k retrieved cases** (card summary,
  verdict, resolution, case ID) + the new card; structured output with `cited_cases: [case_id]` added to the
  schema. Run over the 20 alerts; score with Day 4's `score()`; compare with Day 4-style fixed examples on the
  same month (reuse Day 4's few-shot prompt, run on the new month's cards).
- 3B: citation check: every cited case ID must be among the retrieved ones; report how often the model's label
  matches the majority verdict of what it cited.

### Part 4: Where it breaks (~20 min)
- 4A: **the novel attack.** Show the novel compromise's neighbours (benign VPN cases) and what RAG triage said.
  Compare with Day 4's no-retrieval prompt on the same card. Expected: precedent pulls the model towards benign.
  Then fix it in the prompt ("precedent is evidence, not a verdict; check what differs from the cited cases")
  and/or by showing a similarity threshold ("no close precedent" when the best match is weak). Re-score.
- 4B: **questions retrieval can't answer**: ask the RAG system "how many accounts had failed logins from
  198.18.77.0/24 this month?" and compare with a one-line pandas answer. Retrieval returns k cases, not a count.

### Wrap-up (~5 min)
When RAG helps an analyst (precedent, consistency, institutional memory) and its failure modes (stale or
biased history, no precedent, aggregation questions); the history is only as good as the closing notes analysts
write.

## Breakpoints and failure handling
- Prepared embeddings for each representation: `rag_*_embeddings_prepared.npy` (float16). If the embedding model
  can't download, students load them (Part 0 check as Day 3).
- Prepared LLM answers as Day 4 (`USE_PREPARED`, keys `5.1/<part>/<user>/<date>`).
- `.gitignore`: existing `data/llm_cache/` and `data/*_cache.npy` cover new caches.

## Other deliverables
- `README.md`: Day 5 section (format of Days 1–4), data table rows, instructor notes (hide
  `rag_ground_truth.csv` and the generator until scoring; the novel attack is a surprise).
- Slides: out of scope (separate piece later).

## Verification
- Generator: Day 2 and Day 4 files byte-identical; history and test month share no (user, date) pairs; both
  compromises in the new month's top 20; novel compromise's top-5 neighbours (summary representation) majority
  benign VPN.
- Answers notebook executed live end to end; student notebook leakage check; `USE_PREPARED` run with no
  credentials and no embedding model download succeeds.
- Discussion prose matches outputs and is phrased as patterns.

## Left to the builder
- Scenario intensities and month-by-month mix; resolution-note templates.
- Exact `summarise_card()` wording; k values compared (e.g. 3, 5, 10).
- How retrieved cases are formatted in the prompt.

## Calls to check (Charles)
- Day 5 / Worksheet 5.1 slot and name.
- Six months of history, ~120 cases.
- Local embeddings + numpy rather than a vector database or Vertex embeddings.
- The novel attack is a stolen VPN credential.
- The model used for the reference run follows whatever Day 4 settles on (Opus vs. a smaller model; decision
  pending the Haiku comparison).

## Decisions after review (my calls, Charles to check)

- **Novel attack, if the LLM resists bad precedent.** Do not contrive the case. The lesson is carried first by
  retrieval itself: Part 4A shows the k-NN majority vote over the neighbours gets it wrong. If the LLM still
  gets it right, the prose says so and makes that the point (the rubric outvoted the precedent; a pipeline
  that trusts the neighbours' verdict would not). The generator may make the attack subtler only within realism
  (e.g. working hours instead of 3 a.m.), never by removing evidence an analyst would see.
- **RAG must have something only history can settle.** Add an organisation-specific benign pattern that general
  security knowledge would flag but closing notes explain: an approved vendor remote-support account logging in
  from a foreign hosting network (e.g. "Kestrel Imaging remote support, contract on file, approved by IT").
  It appears in history (closed as benign) and in the test month. Without retrieval a careful model should call it
  suspicious; with retrieval it should call it benign and cite the case. This is where Part 3 can beat Day 4's
  fixed examples; a tie on the other alerts is acceptable and the prose reports what actually happens.
- **Users across months.** Planted human scenarios use different users in every month; recurring infrastructure
  (scanner, service accounts, VPN users, the vendor account) recurs, as in a real organisation. To stop name
  matching, the **embedded text never contains the user name or date**: the card's `ALERT user=... date=...`
  header is removed before embedding (the model still sees it in the prompt). Verification checks that the
  embedded strings contain no user names.
- **Building on Day 4.** Day 5 is built on a branch cut from `day4-llm-triage`, after Day 4's model decision and
  live run are committed. Day 4's final system prompt and schema are copied into Day 5's notebook as provided
  cells (students wrote them in Day 4; they are not moved into a module). If Day 4's prompts change later, Day 5's
  reference run is re-run.
- **Reference model:** follows Day 4's decision (pending the Haiku comparison).
