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

Running Worksheet 1.1 writes `dga_features_student.csv` and `dga_features_student_with_domain.csv` to `data/`, and
Worksheet 3.1 caches the embeddings it computes as `data/*_cache.npy`. These are gitignored.

## Instructors

- Charles Givre: charles.givre@gtkcyber.com
