# EstateVision AI

A local-first property valuation research toolkit built from the **Advanced Real Estate Valuation using Ensemble Regression Models** project. It provides a reproducible training workflow, a REST API, a responsive dashboard, batch estimates, and uncertainty and scenario analysis.

> **Research only:** the automatically generated 2,500-row dataset is synthetic, not recorded property sales. An estimate is not a certified appraisal or a financial recommendation. No real-market accuracy is claimed.

## What it does

- Compares Random Forest, Gradient Boosting, Extra Trees, Stacking and Voting regression.
- Calculates a split-conformal prediction interval using independent calibration data.
- Reports out-of-training-range inputs, permutation importance and held-out metrics.
- Estimates model-based effects of toggled amenities and hypothetical changes in floor area.
- Accepts a batch of up to 50 properties with row-level validation and errors.
- Provides generated API documentation at `/docs` and machine-readable metrics at `/api/metrics`.

## Quick start (VS Code / PowerShell)

Install Python 3.12, open this folder in VS Code, then run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:8000**, click **Fill sample** and **Estimate value**.

On macOS/Linux:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python app.py
```

Training generates `properties.csv` if missing and produces local files in `artifacts/`. The generated CSV is excluded from version control. Do not download or load model artifacts from untrusted sources.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Model availability |
| GET | /api/schema | Input fields, bounds and sample values |
| POST | /api/predict | Single property |
| POST | /api/batch | Up to 50 properties |
| GET | /api/metrics | Evaluation and diagnostics |

Use the sample shown by the schema endpoint, or try requests in the interactive API explorer at `/docs`. The neighborhood benchmark must be independent of the property's target sale price. Room density and age are computed automatically; the research reference year is fixed to 2026 to match training.

## Evaluation

| Model | Held-out R² | Held-out MAE (INR) |
|---|---:|---:|
| Random Forest | 0.9694 | 1,394,672 |
| Gradient Boosting | 0.9881 | 864,775 |
| Extra Trees | 0.9833 | 1,029,700 |
| Stacking | 0.9912 | 755,383 |
| Voting | 0.9849 | 972,794 |

Measured in the generated synthetic dataset: 60% train, 20% calibration and 20% test. The 90%-nominal stacking interval covered 87.8% of the held-out samples. The metrics are illustrative, not evidence of performance on actual property transactions. See [model card](docs/MODEL_CARD.md) and [measured output](docs/evaluation.json).

## Bring your own dataset

Use a permissioned CSV containing the fields in `/api/schema` plus positive INR `price`. Remove duplicated observations, missing values, inconsistent room counts and target leakage. Keep personal information out of the dataset. Train with:

```bash
python train.py --dataset path/to/clean.csv --dataset-kind user-supplied
```

For actual transactions, a time- and geography-aware external holdout is recommended; the current implementation uses a reproducible random split, so it is unsuitable by itself for market validation. Never commit customer data.

## Tests and Docker

```bash
python train.py
python -m unittest discover -s tests -v
docker build -t estatevision-ai .
docker run --rm -p 127.0.0.1:8000:8000 estatevision-ai
```

The GitHub Actions workflow retrains using deterministic synthetic data and runs the automated API tests. Docker configuration is supplied for convenience; the container build itself has not been tested in this environment.

## Structure

- `schema.py` — input definition and sample.
- `train.py` — synthetic data generator, training and calibration.
- `valuation.py` — validated inference and scenario calculations.
- `app.py` — FastAPI API.
- `static/` — dashboard, reports and batch processing.
- `tests/` — API and validation checks.
- `docs/` — data/model limitations, evaluation and development notes.

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md).
