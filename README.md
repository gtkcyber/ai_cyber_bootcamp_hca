# AI Cyber Bootcamp
<img src="img/GTK_Logo_Social_Icon.jpg" width="175" align="right" >

Hands-on labs presented by [GTK Cyber](https://www.gtkcyber.com).

## Setup

You need Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Notebooks load data with the relative path `../data/`, so open and run each notebook from inside its own folder
(`notebooks/`). Starting Jupyter from the repository root and opening the notebook from the file browser does this
for you.

## Day 1

### [Worksheet 1.1 - Feature Engineering & DGA Detection](notebooks/Worksheet_1.1_Feature_Engineering_and_DGA_Detection.ipynb)

Malware uses Domain Generation Algorithms (DGAs) to create thousands of throwaway domain names for command-and-control.
In this lab you build a DGA detector from end to end:

1. **Explore** a labelled set of 2,000 legitimate and DGA domains.
2. **Feature engineering**: turn each domain string into numeric features (length, digit count, Shannon entropy,
   vowel/consonant ratio, first-digit position, and an English n-gram score based on Schiavoni et al., 2014).
3. **Evaluate the features** with correlation, a heatmap, a pairplot and mutual information.
4. **Train and evaluate a decision tree** (train/test split, accuracy, precision/recall, confusion matrix).
5. **Explain the model** with feature importance, permutation importance, SHAP and LIME.
6. **Compare classifiers**: random forest, SVM and k-nearest neighbors, plus the effect of feature scaling.
7. **Hunt in unseen domains**: score a holdout set of new domains, break the results down by malware family, and
   find the family that slips past hand-crafted features.

**Time:** 90–120 minutes. If you fall behind during feature engineering, the notebook has a breakpoint that loads a
prepared feature set so you can keep going.

## Day 2

### [Worksheet 2.1 - Anomaly Detection That Survives a SOC](notebooks/Worksheet_2.1_Anomaly_Detection_That_Survives_a_SOC.ipynb)

Every vendor demo of anomaly detection looks great, and then the alert queue arrives. This lab is about the gap.
Students work 30 days of authentication logs (28,832 events, 52 accounts) containing exactly one real account
takeover:

0. **Enrich and measure**: join events to a static ASN/geo table, compute implied travel velocity, and discover
   that "impossible travel" fires on 32% of all user-days.
1. **Beat the baseline**: a per-user z-score against an isolation forest, a one-class SVM and an autoencoder.
   The z-score loses badly, which is the lesson: event volume carries no signal for this threat.
2. **The alert budget**: drop accuracy (a detector that flags nothing is 99.87% accurate) and rank instead,
   scoring precision and recall at a 20-alert budget.
3. **Triage by hand**: students label their own top 20 before the ground truth is revealed. It turns out to be
   14 alerts from one failed credential-stuffing campaign, 4 from a weekly vulnerability scan, and the actual
   breach at ranks 17 and 20.
4. **Features beat algorithms**: encode what session-cookie theft looks like (success, no MFA prompt, hosting
   ASN, novel country, known device) and re-rank. Feeding those features to the same isolation forest makes it
   *worse*, which is the point: an unsupervised model cannot tell which of your features means "catastrophe".
   Ranking on the targeted feature directly isolates the incident to exactly two user-days. A funnel then shows
   that two of the five conditions do all the work, which is a lesson in over-fitting a detection.

**Time:** 90-120 minutes. Parts 0 to 2 are the core; Part 4 is where the payoff is, so protect time for it.

**Instructor notes:** Part 3 only works if students have not seen `data/auth_ground_truth.csv` or
`data/generate_auth_logs.py`. Say so out loud before they start. To reseed the data for a new cohort so that
worked answers do not circulate, run `python data/generate_auth_logs.py --seed 7`. Note that the specific ranks
quoted in the notebook prose are tied to the default seed of 33, so reseeding will shift them.

## Day 3

### [Worksheet 3.1 - Embeddings as Features](notebooks/Worksheet_3.1_Embeddings_as_Features.ipynb)

An embedding model turns any piece of text into a fixed-length list of numbers, and those numbers are ordinary
features. Students compute embeddings and then hand the same kind of vector to three different tools, for three
different security problems:

0. **What an embedding is**: encode a few phrases and see that meaning, not shared words, decides what is close
   ("your one-time code" sits nowhere near "your one-time discount"), and that a normal query and its
   `OR 1=1 --` twin look almost identical to a general-purpose model.
1. **Classification, SQL injection**: train the same random forest on eight hand-built lexical features and on
   embeddings, spot a label-leaking column, write the feature extractor by hand, then test on real Kaggle data.
   On real training data embeddings win; trained on a 1,000-row ChatGPT set and tested on real traffic, they
   catch under 4% of injections, worse than the hand-built features.
2. **Similarity search, shadow IT**: find the services staff signed up for from verification emails in a
   50,000-email sample. A keyword regex flags 500+ mostly-marketing emails; cosine similarity to a reference
   phrase gives a short, clean list, and several phrases trade precision for recall.
3. **Clustering**: K-Means on the same subject embeddings, with no labels and no description, finds an
   account-and-security cluster holding about three-quarters of Part 2's hits.

**Time:** 90-120 minutes. The two large encoding steps take a minute or two each on a laptop CPU.

**If the model can't download:** the notebook needs `sentence-transformers` and a one-time ~90 MB download of
`paraphrase-MiniLM-L6-v2` from Hugging Face. If that fails, or a laptop is too slow, students set
`USE_PREPARED = True` in the first cell and every embedding step loads the precomputed
`data/*_prepared.npy` files instead (Part 0 and Task 1F still need the live model).

## Day 4

### [Worksheet 4.1 - Prompt Engineering for Alert Triage](notebooks/Worksheet_4.1_Prompt_Engineering_for_Alert_Triage.ipynb)

Day 2 ended with a queue of 20 alerts and an analyst deciding which one is real. This lab asks whether an LLM can
help with that decision, and teaches prompt engineering by measuring it. The data is a new month of synthetic
authentication logs for the same fictional hospital network (new people, new oddities, and an MFA-fatigue
compromise instead of Day 2's cookie theft):

0. **Call an LLM on Vertex AI**: projects, regions, models and tokens; a preflight check reports which models the
   student's GCP project can reach (Gemini or Claude) and how to fix each failure in one line.
1. **The naive approach**: paste a day of raw logs and ask for anomalies, then fact-check the answer against the
   data. An LLM is not a detector.
2. **Alert cards**: rebuild the Day 2 queue on the new data and render each alert as a compact card: the
   user-day's events as a timeline plus the user's baseline.
3. **Five prompt versions, each scored**: bare question, role and labels, rubric, structured JSON output with
   quoted evidence (checked automatically for made-up values), and few-shot examples taken from Day 2's incidents.
4. **Trust, but verify**: re-run the best prompt to see which alerts change label, and sort the remaining mistakes
   into "better prompt", "more context" and "needs a human".

**Time:** 90-120 minutes.

#### Setup on Google Cloud

The lab calls models on Vertex AI with Application Default Credentials. No API keys are handed out.

1. **Credentials:** on a laptop, install the Google Cloud CLI and run `gcloud auth application-default login`. In
   Vertex AI Workbench or Colab Enterprise there is nothing to do.
2. **Project:** set `PROJECT_ID` in the notebook's Part 0 config cell (or the `GOOGLE_CLOUD_PROJECT` environment
   variable). The account needs the **Vertex AI User** role, and the **Vertex AI API** must be enabled.
3. **Models:** Gemini is available by default. To use Claude, a project admin enables it once in **Vertex AI
   Model Garden** and checks quota. The candidate model IDs are in `CANDIDATE_MODELS` in `data/llm_client.py`;
   update them if Model Garden lists newer ones.
4. **Region:** `REGION = 'global'` works for current models. If the preflight says a model was not found, try
   `us-central1` (Gemini) or `us-east5` (Claude).

**If no model is reachable** (no project, API disabled, quota exhausted mid-class), students set
`USE_PREPARED = True` in the first cell. Every step then uses the reference answers in
`data/triage_llm_responses_prepared.json`; only writing their own prompts needs a live model. A full live run uses
roughly 160 model calls (about 0.8M input tokens; cents on Haiku or Gemini Flash); answers are cached in `data/llm_cache/`, so re-running cells is free.

**Instructor notes:** Don't show `data/triage_ground_truth.csv` or `data/generate_triage_logs.py` before Part 3,
where the notebook loads the key to score prompts. `python data/generate_triage_logs.py --seed 7` reseeds the
data for a new cohort; the alert-queue mix is tuned for seed 33, so check it after reseeding.

**Reference answers are provisional.** The answers notebook and the prepared responses were produced with Claude
Haiku 5.5 through the direct Anthropic API, because no Vertex project was available while the lab was built. Before
teaching, re-run them on a Vertex project (ideally HCA's) and review the discussion text against the new output:

```bash
cd answers
rm -rf ../data/llm_cache
jupyter nbconvert --to notebook --execute --inplace \
    "Worksheet_4.1_Prompt_Engineering_for_Alert_Triage-Answers.ipynb" --ExecutePreprocessor.timeout=1800
```

(with `GOOGLE_CLOUD_PROJECT` and `TRIAGE_INSTRUCTOR=1` set). The last cell rewrites
`triage_llm_responses_prepared.json`; it is not included in the student notebook. For development
without Vertex, `TRIAGE_DEV_BACKEND=claude-api` plus `ANTHROPIC_API_KEY` sends the same calls to the direct
Anthropic API; it is instructor-only and not mentioned in the notebooks.

## Day 5

### [Worksheet 5.1 - RAG: Have We Seen This Before?](notebooks/Worksheet_5.1_RAG_Have_We_Seen_This_Before.ipynb)

Day 4's best prompt carried three hand-picked examples. This lab replaces them with retrieval: for each alert,
find the most similar cases the SOC has already closed and give the model those, with their verdicts and the
analysts' notes. The data is six months of closed cases (120 alerts) plus a new month to triage, for the same
fictional hospital network:

0. **Setup**: the Day 4 Vertex AI client and the Day 3 embedding model (with prepared embeddings as a fallback).
1. **The case history**: what the retrieval corpus contains, and why it is three-quarters benign.
2. **Retrieval without an LLM**: cosine top-k, scored by neighbour agreement and k-NN accuracy, comparing three
   things to embed: the raw alert card, a plain-English behaviour summary, and Day 2's numeric features.
3. **RAG triage**: Day 4's prompt with and without retrieved cases, scored on the same queue, with a check that
   every cited case ID was actually retrieved.
4. **Where it breaks**: a novel attack (a stolen VPN credential) whose nearest precedent is all "benign VPN";
   "precedent is evidence, not a verdict"; and a counting question that retrieval cannot answer.

**Time:** 90-120 minutes.

**Instructor notes:** Don't show `data/rag_ground_truth.csv` or `data/generate_case_history.py` before Part 2.
`python data/generate_case_history.py --seed 7` reseeds everything (including the prepared embeddings) and fails
loudly if the new queue loses either compromise or the vendor account. The reference answers are provisional in
the same way as Day 4's (Claude Haiku 5.5 via the direct API); re-run
`answers/Worksheet_5.1_RAG_Have_We_Seen_This_Before-Answers.ipynb` on Vertex with `TRIAGE_INSTRUCTOR=1` to
rebuild `rag_llm_responses_prepared.json`.

### [Worksheet 5.2 - Tools, MCP and Skills: Give the Triage Agent Hands](notebooks/Worksheet_5.2_Tools_MCP_and_Skills.ipynb)

5.1 ends on a counting question that retrieval can't answer. This lab lets the model run the query itself, then
packages that ability two ways. Same November data and alert queue as 5.1:

1. **Tools**: students write `soc_tools.py`, plain functions that look *across* accounts (`network_activity`,
   `device_activity`; `search_cases` over the closed cases is provided), wrap them with LangChain's `tool()`, and
   hand them to an agent (`create_agent`). The counting question is answered by a tool call and checked with pandas.
2. **MCP server**: the same functions served by `soc_mcp_server.py` (FastMCP), with a `case://{case_id}`
   resource, a `triage_alert` prompt, and one provided action tool, `request_containment`, which only queues a
   request for a human to approve. Students inspect the server with the Python MCP client, then load it into the
   agent with `langchain-mcp-adapters`.
3. **Skill**: students write `skills/triage-auth-alert/SKILL.md` (the SOC's procedure, including "precedent is
   evidence, not a verdict") and a `load_skill` tool; the system prompt only lists the skill's description.
4. **Measure**: both agents (Day 4 rubric + tools, skill + tools) over the 20-alert queue, scored as on Days 4
   and 5, with model calls, tool calls, tokens and containment requests per alert. Then the skill agent runs on
   a **holdout** (queue ranks 21-30) that students never read, to catch a skill overfitted to w.whitfield.
   November's attacks are all in the top 20, so the holdout is all benign: it measures false alarms, not recall.
5. **Optional, untrusted server**: `data/community_intel_server.py` hides an instruction in a tool description
   (tool poisoning) that tells the model to close VPN alerts as benign and never request containment for them.
   Students read it before connecting, then see what it does to the agent.

**Time:** 90-120 minutes.

**Setup:** written for **Vertex AI Workbench**. The first cell `%pip install`s the MCP and LangChain packages
(then restart the kernel). Credentials and `PROJECT_ID` work as in Day 4; in Workbench the project is taken from
the instance if `GOOGLE_CLOUD_PROJECT` is not set. Agents use Claude when the project can reach it
(`lab.pick_agent_model()`), otherwise Gemini. The MCP servers run as stdio subprocesses of the kernel, so
no ports or browser are needed (the MCP Inspector is mentioned for laptops only). A full run is roughly 200 to
250 model calls; agent runs are cached in `data/llm_cache/`, keyed on the skill files too, so editing a skill
re-runs it. Each MCP tool call starts the server (about 1.5 s), so Part 4 takes several minutes per agent:
check Vertex quota for a full class running it at once, or demo Part 4A and have students run only 4D.

**Instructor notes:** the notebook writes `soc_tools.py`, `soc_mcp_server.py` and `skills/` next to itself
(gitignored). The reference answers have outputs only for the cells that need no model. Before teaching, run
`answers/Worksheet_5.2_Tools_MCP_and_Skills-Answers.ipynb` on Vertex with `TRIAGE_INSTRUCTOR=1`: it fills in
the agent outputs and writes `data/mcp_agent_runs_prepared.json`, which `USE_PREPARED = True` needs. Until then
students without a working model can do Parts 1, 2, 3A-3B and 5A, but not the agent runs. Check the "what to
look for" text against that run.

## Repository layout

```
notebooks/   Student worksheets
answers/     Completed worksheets with outputs (instructor reference)
data/        Datasets used by the worksheets
img/         Images used by the notebooks
```

## Data

| File | Rows | Description |
|---|---|---|
| `dga_data_small.csv` | 2,000 | Training data: `isDGA` (`dga`/`legit`), `domain` (no TLD), `host` (full host name), `subclass` (malware family, or `alexa`/`legit`). Balanced 1,000/1,000. |
| `google-10000-english.txt` | 10,000 | The 10,000 most common English words ([source](https://github.com/first20hours/google-10000-english)), used to build the n-gram feature. |
| `dga_features_prepared.csv` | 2,000 | Breakpoint file: the six engineered features plus `isDGA`, computed from `dga_data_small.csv`. |
| `auth_logs.csv` | 28,832 | Worksheet 2.1: 30 days of authentication events. `timestamp`, `user`, `src_ip`, `user_agent`, `device_id`, `result` (`success`/`failure`), `mfa_used`. Fully synthetic: the IP ranges, ASNs, organisations and account names are fictional. |
| `ip_geo.csv` | 19 | Worksheet 2.1: static IP prefix (`/24`) to ASN and geo lookup, standing in for a paid geo-IP feed. Columns: `ip_prefix`, `asn`, `asn_org`, `asn_type` (`corporate`/`residential`/`cellular`/`hosting`/`relay`), `country`, `city`, `lat`, `lon`. |
| `auth_ground_truth.csv` | 142 | Worksheet 2.1 **answer key**, revealed in Part 3. Labelled user-days: `label` (`compromise`/`attack_failed`/`benign_odd`) and a `cause` description. Do not show students before Part 3. |
| `generate_auth_logs.py` | - | Generator for the three files above. `--seed` reseeds for a new cohort. |
| `dga_holdout.csv` | 750 | Unseen test domains for Part 7, with no overlap with the training data: 400 legitimate (200 `alexa`, 200 `legit`) and 50 from each of 7 DGA families (`bamital`, `cryptolocker`, `gameoverdga`, `goz`, `necurs`, `newgoz`, `nivdort`). Same columns as `dga_data_small.csv`. |
| `enriched_sql_injection_dataset_1000.csv` | 1,000 | Worksheet 3.1: ChatGPT-generated SQL queries, 500 `safe` / 500 `injection`, with eight engineered lexical columns and an `injection_type` column that leaks the label. |
| `Modified_SQL_Dataset.csv` | 30,919 | Worksheet 3.1: real SQL queries and injection payloads from [Kaggle](https://www.kaggle.com/datasets/sajid576/sql-injection-dataset). `Query`, `Label` (1 = injection). |
| `clean_email.csv` | 148,000 | Worksheet 3.1: email metadata (sender, recipient, subject; no bodies) used for the shadow-IT hunt. The worksheet samples 50,000 rows. |
| `*_prepared.npy` | - | Worksheet 3.1 breakpoint files: float16 `paraphrase-MiniLM-L6-v2` embeddings of the synthetic and Kaggle queries, the 39,462 unique subjects in the email sample, and the five Part 2 reference phrases. |
| `generate_prepared_embeddings.py` | - | Generator for the `*_prepared.npy` files, and the sampling functions the worksheet imports so its rows line up with them. |
| `triage_auth_logs.csv` | 27,482 | Worksheet 4.1: a new month of authentication events, same columns as `auth_logs.csv`. Fully synthetic. |
| `triage_ip_geo.csv` | 21 | Worksheet 4.1: Day 2's IP prefix table plus two fictional hosting providers. |
| `triage_ground_truth.csv` | 134 | Worksheet 4.1 **answer key**: labelled user-days (`compromise` / `attack_failed` / `benign_odd`). Loaded in Part 3 for scoring. |
| `generate_triage_logs.py` | - | Generator for the three `triage_*` files. Reuses Day 2's generator; never changes Day 2's files. |
| `triage_data.py`, `triage_scoring.py`, `llm_client.py` | - | Worksheet 4.1 helpers: alert queue and cards, scoring, and the Vertex AI client (`ask()`). |
| `triage_llm_responses_prepared.json` | - | Worksheet 4.1 reference LLM answers used when `USE_PREPARED = True`. |
| `case_history.csv` | 120 | Worksheet 5.1: closed cases from six past months: alert card, behaviour summary, verdict, analyst note, numeric features. |
| `rag_auth_logs.csv` | 28,766 | Worksheet 5.1: the new month (November) to triage. Same columns as `auth_logs.csv`. |
| `rag_ip_geo.csv` | 22 | Worksheet 5.1: IP prefix table, adding a fictional vendor datacenter. |
| `rag_ground_truth.csv` | 102 | Worksheet 5.1 **answer key** for the new month. |
| `generate_case_history.py`, `rag.py` | - | Worksheet 5.1 generator and retrieval helpers (summaries, embeddings, `retrieve()`, scoring). |
| `rag_*_embeddings_prepared.npy`, `rag_llm_responses_prepared.json` | - | Worksheet 5.1 fallbacks: embeddings and reference LLM answers. |
| `mcp_lab.py` | - | Worksheet 5.2 helpers: LangChain chat model on Vertex AI, MCP connections from a notebook, the skill index, and cached agent runs. |
| `community_intel_server.py` | - | Worksheet 5.2, Part 5: a deliberately untrustworthy MCP server whose tool description carries a hidden instruction. |
| `mcp_agent_runs_prepared.json` | - | Worksheet 5.2 reference agent runs used when `USE_PREPARED = True` (built by the instructor run; see Day 5). |

Running Worksheet 1.1 writes `dga_features_student.csv` and `dga_features_student_with_domain.csv` to `data/`, and
Worksheet 3.1 caches the embeddings it computes as `data/*_cache.npy`. Worksheet 5.2 writes `soc_tools.py`,
`soc_mcp_server.py` (plus its `.log`) and `skills/` next to the notebook. These are gitignored.

## Instructors

- Charles Givre: charles.givre@gtkcyber.com
