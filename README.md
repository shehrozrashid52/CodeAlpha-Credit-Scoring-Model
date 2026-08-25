# Loan Approval Prediction – Streamlit

This project trains a leakage-safe preprocessing + Random Forest pipeline and serves it through Streamlit.

## 1. Add the dataset

The training script is configured to read your CSV from:

`E:\Pyhton\loan_approval_dataset.csv`

To use another location, run `python train_model.py --data "C:\path\file.csv"`.

Expected target: `loan_status` (`Approved` or `Rejected`). `loan_id` is automatically excluded. Leading/trailing spaces in column names and categorical values are cleaned.

## 2. Install and train locally

### Windows PowerShell

```powershell
cd credit-scoring-streamlit
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

### macOS/Linux

```bash
cd credit-scoring-streamlit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local URL shown in the terminal (normally `http://localhost:8501`). Training creates `CodeAlpha_CreditScoringModel.joblib` and `metrics.json`.

## 3. Deploy on Streamlit Community Cloud

1. Train locally so `CodeAlpha_CreditScoringModel.joblib` exists.
2. Create a GitHub repository and upload `app.py`, `CodeAlpha_CreditScoringModel.joblib`, `requirements.txt`, and optionally `README.md`. The private training CSV does not need to be uploaded.
3. Sign in at https://share.streamlit.io and click **Create app**.
4. Select the repository/branch, set the main file to `app.py`, and deploy.

If the model is too large for GitHub, reduce `n_estimators` or use Git LFS.

## 4. Deploy on Hugging Face Spaces

1. Create a new Space at https://huggingface.co/new-space and choose **Streamlit** if available; otherwise choose **Docker**.
2. Upload `app.py`, `CodeAlpha_CreditScoringModel.joblib`, and `requirements.txt`.
3. For Docker Spaces, add a Dockerfile that runs Streamlit on port 7860.

Example `Dockerfile` is included in this project.

## Important interpretation

This dataset predicts historical loan approval, not observed repayment/default. Present it as a **Loan Approval Prediction Model**, not a true default-risk score. Before real use, validate on newer out-of-sample data and conduct fairness, calibration, privacy, security, and regulatory reviews.
