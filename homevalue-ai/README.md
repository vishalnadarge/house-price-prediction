# HomeValue AI

A Flask web app that serves a trained scikit-learn house price model
(`LinearRegression`, 7 features) with a real-estate themed UI.

```
homevalue-ai/
├── app.py                  # Flask app (model loading, validation, prediction)
├── features.json           # Form labels / sections / validation hints
├── model/house_price_model.pkl
├── requirements.txt
├── render.yaml
├── templates/  base.html  index.html  predict.html  result.html  404.html
└── static/     css/style.css   js/script.js
```

## How the model is used

- `model/house_price_model.pkl` is loaded once at startup with `joblib.load`.
- Feature **names and order** come from the model (`feature_names_in_`), so the
  form always matches training. `features.json` only adds labels, sections and
  min/max limits; it may also be a plain list of names.
- Your model is a bare `LinearRegression` (no scaler or pipeline), so inputs go
  straight to `predict()` as a one-row DataFrame, exactly as in training.
- If a prediction comes back zero or negative (a linear model can extrapolate
  badly for unusual inputs) the app tells the user instead of showing it.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                      # http://127.0.0.1:5000
```

Production-style: `gunicorn app:app --workers 1 --threads 4`

## Deploy on Render (via GitHub)

1. Push this folder to a GitHub repository (the `.pkl` must be committed).
2. In Render choose **New → Blueprint**, select the repo, and Render reads `render.yaml`.
   (Or **New → Web Service** with: Build `pip install -r requirements.txt`,
   Start `gunicorn app:app --workers 1 --threads 4 --timeout 60 --bind 0.0.0.0:$PORT`.)
3. If you create the service manually, add env vars `PYTHON_VERSION=3.12.8` and a
   random `SECRET_KEY`.
4. Open the Render URL. `/health` is used as the health check.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | random per process | Signs the session / CSRF token. Set it in production. |
| `CURRENCY_SYMBOL` | `$` | Symbol shown before the price (e.g. `₹`, `€`). |
| `CURRENCY_GROUPING` | `western` | `western` → 1,234,567 · `indian` → 12,34,567 |
| `MODEL_PATH` / `FEATURES_PATH` | `model/…pkl`, `features.json` | Override file locations. |

## Important notes

- **Keep scikit-learn at 1.6.1.** Your model was saved with that version, and
  loading it with another version only warns, but pinning avoids surprises.
  If you retrain in Colab with a newer version, update `requirements.txt` to match
  (`!pip show scikit-learn` in Colab).
- **Tighten `min`/`max` in `features.json`** to the ranges in your training data.
  The values shipped are broad sanity limits (and `Neighborhood_Quality` is assumed
  to be 1–10), not your dataset's real ranges.
- **Units**: the form does not assume units for `Lot_Size` and `Garage_Size`.
  Edit the `help` text once you know them. The currency is a display setting only.
- Retraining: replace `model/house_price_model.pkl`, update `features.json` if
  the features changed, and redeploy.
