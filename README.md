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
| `dga_holdout.csv` | 750 | Unseen test domains for Part 7, with no overlap with the training data: 400 legitimate (200 `alexa`, 200 `legit`) and 50 from each of 7 DGA families (`bamital`, `cryptolocker`, `gameoverdga`, `goz`, `necurs`, `newgoz`, `nivdort`). Same columns as `dga_data_small.csv`. |

Running the worksheet writes `dga_features_student.csv` and `dga_features_student_with_domain.csv` to `data/`. These
are gitignored.

## Instructors

- Charles Givre: charles.givre@gtkcyber.com
