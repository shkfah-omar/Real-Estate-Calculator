# 🏠 House Price Prediction Platform

An end-to-end machine-learning web application that trains and compares six
regression models on the Ames Housing dataset, automatically selects the best
one, and serves price predictions, model analytics, and interactive
visualizations through a Django + Django REST Framework backend.

Built to demonstrate the full ML engineering lifecycle — data loading, EDA,
preprocessing, feature engineering, model training, evaluation, selection,
persistence, and inference through a clean web application.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Django](https://img.shields.io/badge/Django-4.2-092E20)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E)
![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)

---

## Overview

Businesses and homeowners can estimate a house's sale price from nine
intuitive inputs (living area, quality, bathrooms, neighborhood, …). Behind the
form, a `Gradient Boosting` model — chosen automatically as the best of six —
predicts the price and reports a confidence band. The platform also exposes the
full analytics behind the model: how every algorithm scored, which features
matter most, and the exploratory analysis of the dataset.

**Highlights**

- Six regression models trained and benchmarked on every run
- Automatic best-model selection (by R²) with `joblib` persistence
- Leakage-free scikit-learn pipeline (preprocessing bundled with the estimator)
- REST API with OpenAPI/Swagger docs
- 8-page Bootstrap 5 + Chart.js frontend
- Retrain from the UI or the CLI
- Fully containerized with Docker Compose
- 26 automated tests

---

## Application

| Page | What it does |
|------|--------------|
| **Dashboard** | Total houses, feature count, best model, best R², last trained, RMSE/MAE |
| **Predict price** | Nine-field form → predicted price, confidence band, model used |
| **Compare houses** | 2–3 houses side by side with a price chart and % differences |
| **Model comparison** | Metrics table + RMSE / MAE / R² charts, best model highlighted |
| **Feature importance** | Ranked bar chart with a plain-English explanation |
| **EDA** | Gallery of generated dataset visualizations |
| **Training** | Dataset stats, train/test split, per-model timings, retrain button |
| **About ML** | Dataset, preprocessing, algorithms, metrics, and selection explained |

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI["Bootstrap 5 + Chart.js pages"]
    end
    subgraph Django
        V["Views (thin)"] --> S["Services"]
        S --> ORM["Models · PostgreSQL"]
        S --> ML
    end
    subgraph ML["ml/ package (Django-free)"]
        P["preprocessing"] --> T["trainer"]
        T --> E["evaluator"]
        T --> ART["artifacts: model.joblib + metadata.json"]
        ART --> PR["predictor"]
    end
    UI -->|"REST / HTML"| V
    PR -->|"prediction"| S
```

The `ml/` package has **zero Django imports** — it can be run and tested as a
standalone pipeline. A thin service layer bridges it to the web app, and a
management command imports training results into the database so read endpoints
never re-run the model.

```
apps/
    prediction/     # predict + compare (form pages, /api/predict/)
    training/       # TrainingRun/ModelResult models, train_model command, /api/models,train/
    analytics/      # model comparison, feature importance, statistics, EDA
config/             # Django project settings and URLs
ml/                 # standalone ML pipeline
    data_loader.py  # fetch + cache Ames Housing (OpenML)
    preprocessing.py# cleaning, feature engineering, ColumnTransformer, split
    trainer.py      # train 6 models, select best, persist
    evaluator.py    # MAE / MSE / RMSE / R²
    predictor.py    # load persisted pipeline, run inference
    eda.py          # generate EDA figures
templates/  static/ # Bootstrap 5 UI (vendored, no CDN)
```

---

## ML pipeline

```mermaid
flowchart LR
    A["Ames Housing<br/>(OpenML, cached)"] --> B["Feature engineering<br/>9 curated features"]
    B --> C["Preprocess<br/>impute · scale · one-hot"]
    C --> D["Train 6 models<br/>(pipeline each)"]
    D --> F["Evaluate<br/>MAE·MSE·RMSE·R²"]
    F --> G["Select best (R²)"]
    G --> H["Persist<br/>model.joblib"]
    H --> I["Inference<br/>/api/predict/"]
```

**Data & feature engineering.** The raw dataset has 79 features; the model uses
a curated nine that map exactly to the prediction form, so inference uses only
what the user provides. Full, half, and basement bathrooms are combined into a
single engineered `TotalBath` feature.

**Preprocessing (leakage-free).** A `ColumnTransformer` median-imputes and
standardizes numeric features and mode-imputes + one-hot encodes categoricals.
It is bundled with each estimator in one `Pipeline`, so it is fit on the
training split only and reproduced automatically at inference.

---

## Algorithms & results

Six regression models are trained and evaluated on a held-out 20% test set.
The best (highest R²) is selected automatically.

| Model | MAE | RMSE | R² | Train time |
|-------|----:|-----:|---:|-----------:|
| **Gradient Boosting** ⭐ | $18,332 | $27,350 | **0.9025** | 0.28s |
| Random Forest | $18,625 | $28,605 | 0.8933 | 0.24s |
| Linear Regression | $22,279 | $36,024 | 0.8308 | 0.11s |
| Lasso Regression | $22,277 | $36,025 | 0.8308 | 0.03s |
| Ridge Regression | $22,289 | $36,064 | 0.8304 | 0.01s |
| Decision Tree | $27,811 | $39,854 | 0.7929 | 0.01s |

**Evaluation metrics**

- **MAE** — mean absolute error, in dollars (robust to outliers).
- **MSE / RMSE** — penalize large errors more; RMSE is back in dollars.
- **R²** — proportion of price variance explained (1.0 is perfect).

**Feature importance** (best model): `OverallQual` 57%, `GrLivArea` 17%,
`GarageCars` 6%, `YearBuilt` 5%, `TotalBath` 5% — consistent with the
correlation analysis below.

---

## Exploratory data analysis

Generated by `python -m ml.eda` and served on the EDA page.

| Sale price distribution | Correlation heatmap |
|---|---|
| ![Price distribution](apps/analytics/static/analytics/eda/price_distribution.png) | ![Correlation heatmap](apps/analytics/static/analytics/eda/correlation_heatmap.png) |

---

## Tech stack

- **Backend:** Django 4.2, Django REST Framework, drf-spectacular
- **Machine learning:** pandas, NumPy, scikit-learn, joblib, matplotlib
- **Frontend:** HTML, Bootstrap 5, Chart.js (vendored locally)
- **Database:** PostgreSQL (SQLite fallback for local dev)
- **Serving:** Gunicorn + WhiteNoise
- **Infrastructure:** Docker, Docker Compose
- **Testing:** Django test framework

---

## REST API

Interactive docs at `/api/docs/` (Swagger UI).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/predict/` | Predict a price from nine house features |
| `GET`  | `/api/models/` | Models and metrics from the latest run |
| `POST` | `/api/train/` | Retrain all models and store the results |
| `GET`  | `/api/model-comparison/` | Metrics + chart-ready arrays |
| `GET`  | `/api/feature-importance/` | Ranked feature importance |
| `GET`  | `/api/statistics/` | Dataset and best-model statistics |
| `GET`  | `/api/eda/` | Catalogue of EDA figures |

<details>
<summary>Example: <code>POST /api/predict/</code></summary>

```json
// request
{
  "overall_quality": 7, "living_area": 1800, "bedrooms": 3, "bathrooms": 2.5,
  "lot_size": 9000, "garage_spaces": 2, "year_built": 2005,
  "neighborhood": "CollgCr", "house_style": "2Story"
}

// response
{
  "predicted_price": 201479.78,
  "model_used": "Gradient Boosting",
  "confidence": {
    "rmse": 27349.66, "r2": 0.9025,
    "lower": 174130.11, "upper": 228829.44,
    "message": "Estimated within ±$27,350 of this value (model RMSE). ..."
  }
}
```
</details>

---

## Installation

### Local development

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd "housing predctions"

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment (defaults to SQLite locally)
cp .env.example .env

# 5. Migrate, train the models, and run
python manage.py migrate
python manage.py train_model
python manage.py runserver
```

Visit `http://127.0.0.1:8000/`. Without a `DATABASE_URL`, the app uses SQLite,
so no external services are required.

### Docker

```bash
docker compose up --build
```

Compose starts PostgreSQL and the web app, runs migrations, trains the models,
and serves at `http://localhost:8000/` with static files handled by WhiteNoise.

---

## Testing

```bash
python manage.py test
```

26 tests cover the ML pipeline (preprocessing, training, evaluation, feature
importance), the REST API (prediction, validation, error handling, all read
endpoints), database imports, and page rendering.

---

## Future improvements

- Log-transform the target to lift the linear models
- Hyperparameter tuning (grid/randomized search) and cross-validation
- Persist prediction history and add a "recent predictions" view
- Authentication + rate limiting on the retrain endpoint
- Move training to a background worker (Celery) for large datasets
- Prediction intervals via quantile regression instead of an RMSE band
