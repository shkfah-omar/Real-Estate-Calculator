# House Price Prediction Platform

An end-to-end machine-learning web application that trains regression models on
housing data and serves price predictions, model comparisons, and analytics
through a Django + Django REST Framework backend.

> Work in progress — built milestone by milestone. A full README (screenshots,
> architecture, ML pipeline, results) lands in the final milestone.

## Tech stack

- **Backend:** Django, Django REST Framework
- **Machine learning:** pandas, NumPy, scikit-learn, matplotlib, joblib
- **Frontend:** HTML, Bootstrap 5, Chart.js
- **Database:** PostgreSQL (SQLite fallback for local dev)
- **Infrastructure:** Docker, Docker Compose

## Project structure

```
apps/
    prediction/     # price prediction & house comparison
    training/       # model training runs
    analytics/      # model comparison, feature importance, EDA, statistics
config/             # Django project settings and URLs
ml/                 # standalone ML pipeline (no Django imports)
    preprocessing.py
    trainer.py
    evaluator.py
    predictor.py
```

## Local development

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env

# 4. Apply migrations and run
python manage.py migrate
python manage.py runserver
```

Without a `DATABASE_URL`, the app uses a local SQLite database, so no external
services are required to get started.

## Running with Docker

```bash
cp .env.example .env
docker compose up --build
```

The API is then available at `http://localhost:8000/` and interactive API docs
at `http://localhost:8000/api/docs/`.
