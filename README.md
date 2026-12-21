# Intelligent Spam & Threat Detection System

Streamlit cybersecurity application for message HAM/SPAM classification, Gmail mailbox scanning, per-account archiving, scan history, custom model training, and PDF/CSV reports.

## Primary original-model dataset

The original project model uses **only `CEAS_2008_prepared.csv`**. The file must be in the repository root beside `app.py` and `train_and_evaluate.py`.

Required columns:
- `label`: `ham` or `spam`
- `label_num`: `0` for HAM, `1` for SPAM
- `text`: prepared email subject + body

The legacy `spam_ham_dataset.csv` file is retained in this repository for reference only. It is **not** used by the original-model training flow.

The training script validates labels, removes normalized duplicate messages, creates stratified train/validation/test splits, tunes models using stratified 3-fold cross-validation on training data, selects the best model using validation F1, and reports final metrics on an untouched test split. It compares Multinomial Naive Bayes, Logistic Regression, Linear SVM, and Random Forest.

The saved model bundle includes the SHA-256 fingerprint of the exact dataset file. The app refuses to load an original model trained from a different or older dataset.

## Files

- `app.py` — Streamlit interface and application workflow.
- `train_and_evaluate.py` — original-model training and evaluation; CEAS-only.
- `prediction_utils.py` — shared message preprocessing and model-only classification. No hard-coded greeting exceptions.
- `predict_message.py` — command-line single-message prediction.
- `independent_test.py` — evaluates the saved CEAS model on a separate labeled dataset and removes exact normalized overlaps with CEAS before scoring.
- `gmail_service.py` — Gmail OAuth, mailbox connection management, message retrieval, and message hashing.
- `CEAS_2008_prepared.csv` — primary original-model dataset.
- `spam_ham_dataset.csv` — legacy reference file; not used for original-model training.
- `requirements.txt` — Python dependencies.
- `project_logo.png`, `fonts/`, `static/`, `docs/` — project identity and PWA assets.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment where possible.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On first launch, sign in and click **TRAIN PROJECT MODELS**. Training can take time because the dataset contains tens of thousands of messages and the script compares four classifiers. The app creates `model_output/` locally with the model, metrics, reports, and plots.

For Streamlit Community Cloud, set the **Main file path** to `app.py` (repository root). Do not set it to `train_and_evaluate.py` or an old renamed filename.

## Independent evaluation

Prepare a separate CSV that was not used to train, tune, or select the model. It must have the same three columns and valid HAM/SPAM labels. Keep real-world messages separate from the training corpus.

```bash
python independent_test.py --test-data path/to/independent_test.csv
```

The script checks the saved model's CEAS fingerprint, removes normalized text overlaps with CEAS, and writes:
- `model_output/independent_test_metrics.json`
- `model_output/independent_test_metrics.csv`
- `model_output/independent_test_report.txt`

An independent test is meaningful only if its examples are genuinely separate and representative of the messages the app will encounter. CEAS 2008 is an older email corpus and contains relatively few very short legitimate HAM messages; do not assume excellent performance on greetings or modern personal messages without measuring them on a separate, labeled test set. The classifier does not contain a manual `Hi`/`Hello` exception: its decisions come from the selected trained model.

## Gmail and Supabase configuration

The app requires the existing Supabase and Gmail OAuth configuration in Streamlit Secrets. Keep API keys, OAuth client secrets, service-role keys, token-encryption keys, and database credentials private. Do not commit secrets to GitHub.

The existing Gmail connection workflow, per-mailbox archive, scan history, and PDF/CSV exports are preserved. Gmail messages are read through the Gmail read-only scope; the application stores its own scan/archive records in Supabase.

## Important interpretation

The model classifies message text as HAM or SPAM. This is an automated screening result, not proof that a message contains malware, that a sender is authentic, or that a person committed wrongdoing. Review suspicious messages before taking action.

## Quick code checks

Run the included lightweight checks from the repository root:

```bash
python -m unittest discover -s tests -v
python independent_test.py --help
```

These checks validate the dataset contract and confirm that message classification delegates to the trained model. They do not train a new model or verify Gmail/Supabase credentials.
