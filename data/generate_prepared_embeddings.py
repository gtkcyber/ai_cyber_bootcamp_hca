"""Build the prepared embedding files used by Worksheet 3.1.

Worksheet 3.1 asks students to compute these embeddings themselves. This script produces the same
matrices ahead of time so that a student whose laptop is slow, or who cannot reach Hugging Face, can
load them at the breakpoint cells and keep going.

Run it from inside the ``data`` directory:

    python generate_prepared_embeddings.py

It writes four float16 files:

* ``sqli_synthetic_embeddings_prepared.npy``: one row per query in
  ``enriched_sql_injection_dataset_1000.csv``, in file order.
* ``sqli_kaggle_embeddings_prepared.npy``: one row per query returned by ``load_kaggle_queries``.
* ``email_subject_embeddings_prepared.npy``: one row per subject in the sorted list of unique
  subjects returned by ``load_email_subjects``.
* ``reference_phrases_embeddings_prepared.npy``: one row per entry in ``REFERENCE_PHRASES``.

The loader functions below are also imported by the worksheet, so the row order here and in the
notebook always agree.
"""

import time

import numpy as np
import pandas as pd

MODEL_NAME = 'paraphrase-MiniLM-L6-v2'
EMAIL_SAMPLE_SIZE = 50_000
RANDOM_STATE = 33

# The reference phrases Worksheet 3.1 compares email subjects against (Part 2). The first one is the
# single phrase used in Task 2D. They are prepared too, so Part 2 works without the live model.
REFERENCE_PHRASES = [
    'please verify your email',
    'confirm your email address to activate your account',
    'your verification code is 123456',
    'welcome to your new account',
    'reset your password',
]


def clean_subject(subject: str) -> str:
    """Lowercase an email subject, strip it, and turn newlines into spaces."""
    return subject.replace('\n', ' ').strip().lower()


def load_email_subjects(data_home: str, sample_size: int = EMAIL_SAMPLE_SIZE,
                        random_state: int = RANDOM_STATE) -> tuple[pd.DataFrame, list[str]]:
    """Return a fixed random sample of emails and the sorted list of their unique cleaned subjects."""
    emails = pd.read_csv(f'{data_home}/clean_email.csv')
    emails = emails.dropna(subset=['subject'])
    emails = emails.sample(sample_size, random_state=random_state).reset_index(drop=True)
    emails['subject'] = emails['subject'].apply(clean_subject)
    emails = emails[emails['subject'] != ''].reset_index(drop=True)
    subjects = sorted(emails['subject'].unique())
    return emails, subjects


def load_kaggle_queries(data_home: str) -> pd.DataFrame:
    """Return the Kaggle SQL injection set with blank queries removed."""
    queries = pd.read_csv(f'{data_home}/Modified_SQL_Dataset.csv')
    queries = queries[queries['Query'].fillna('').str.strip() != '']
    return queries.reset_index(drop=True)


def _encode(model, texts: list[str], name: str) -> None:
    start = time.time()
    matrix = model.encode(texts, batch_size=64, show_progress_bar=True)
    elapsed = time.time() - start
    np.save(f'{name}_prepared.npy', matrix.astype(np.float16))
    print(f'{name}: {matrix.shape} in {elapsed:.0f}s')


if __name__ == '__main__':
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device='cpu')

    synthetic = pd.read_csv('enriched_sql_injection_dataset_1000.csv')
    _encode(model, synthetic['query'].tolist(), 'sqli_synthetic_embeddings')

    kaggle = load_kaggle_queries('.')
    _encode(model, kaggle['Query'].tolist(), 'sqli_kaggle_embeddings')

    _, subjects = load_email_subjects('.')
    _encode(model, subjects, 'email_subject_embeddings')

    _encode(model, REFERENCE_PHRASES, 'reference_phrases_embeddings')
