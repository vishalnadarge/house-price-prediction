"""HomeValue AI - a Flask front end for a trained scikit-learn house price model.

The model file is the single source of truth for the feature names and their
order. ``features.json`` only adds presentation and validation hints (labels,
sections, min/max). Nothing about the dataset is hardcoded here.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, jsonify, render_template, request, session

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "model" / "house_price_model.pkl"))
FEATURES_PATH = Path(os.environ.get("FEATURES_PATH", BASE_DIR / "features.json"))
CURRENCY_SYMBOL = os.environ.get("CURRENCY_SYMBOL", "$")
CURRENCY_GROUPING = os.environ.get("CURRENCY_GROUPING", "western").lower()  # western | indian

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("homevalue")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=16 * 1024,  # inputs are tiny; reject anything bigger
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER")),  # HTTPS on Render
)
if not os.environ.get("SECRET_KEY"):
    log.warning("SECRET_KEY is not set; using a random key for this process only.")


# --------------------------------------------------------------------------- #
# Model + feature configuration
# --------------------------------------------------------------------------- #
def load_model(path: Path):
    """Load the trained estimator exactly as saved (joblib reads plain pickles too)."""
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError(f"{path.name} does not contain a model with a predict() method.")
    return model


def _read_features_file(path: Path) -> tuple[list[dict], list[dict]]:
    """Return (feature dicts, section dicts) from features.json (dict or plain list)."""
    if not path.exists():
        return [], []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("features") or raw.get("feature_names") or []
        sections = raw.get("sections") or []
    else:
        items, sections = raw, []
    features = [{"name": i} if isinstance(i, str) else dict(i) for i in items]
    return features, sections


def build_feature_specs(model) -> list[dict]:
    """Merge model feature names/order with the optional UI hints in features.json."""
    file_features, _ = _read_features_file(FEATURES_PATH)
    hints = {f["name"]: f for f in file_features if "name" in f}

    model_names = getattr(model, "feature_names_in_", None)
    if model_names is not None:
        names = [str(n) for n in model_names]
        extra = [n for n in hints if n not in names]
        missing = [n for n in names if n not in hints]
        if extra:
            log.warning("features.json lists features the model does not use (ignored): %s", extra)
        if missing:
            log.warning("Model features missing from features.json (using defaults): %s", missing)
    elif hints:
        names = list(hints)
        log.warning("Model has no feature_names_in_; using the order in features.json.")
    else:
        raise RuntimeError("Cannot determine feature names: model has none and features.json is empty.")

    n_expected = getattr(model, "n_features_in_", len(names))
    if n_expected != len(names):
        raise RuntimeError(f"Model expects {n_expected} features but {len(names)} were found.")

    year = datetime.now().year
    specs = []
    for name in names:
        h = hints.get(name, {})
        spec = {
            "name": name,
            "label": h.get("label") or name.replace("_", " ").strip().title(),
            "section": h.get("section", "details"),
            "icon": h.get("icon", "bi-house"),
            "type": h.get("type", "float") if h.get("type") in ("integer", "float") else "float",
            "min": h.get("min"),
            "max": h.get("max"),
            "step": h.get("step", "any"),
            "placeholder": h.get("placeholder", ""),
            "help": h.get("help", ""),
        }
        if spec["max"] == "current_year":
            spec["max"] = year
        if spec["min"] == "current_year":
            spec["min"] = year
        specs.append(spec)
    return specs


def build_sections(specs: list[dict]) -> list[dict]:
    """Group fields into the sections declared in features.json (in order)."""
    _, declared = _read_features_file(FEATURES_PATH)
    order = [dict(s) for s in declared if isinstance(s, dict) and "id" in s]
    known = {s["id"] for s in order}
    for spec in specs:
        if spec["section"] not in known:
            order.append({"id": spec["section"], "title": "Property Details" if spec["section"] == "details"
                          else spec["section"].replace("_", " ").title(),
                          "description": "", "icon": "bi-house-door"})
            known.add(spec["section"])
    sections = []
    for s in order:
        fields = [f for f in specs if f["section"] == s["id"]]
        if fields:
            sections.append({"title": s.get("title", s["id"]), "description": s.get("description", ""),
                             "icon": s.get("icon", "bi-house-door"), "fields": fields})
    return sections


MODEL = load_model(MODEL_PATH)
FEATURES = build_feature_specs(MODEL)
FEATURE_NAMES = [f["name"] for f in FEATURES]
SECTIONS = build_sections(FEATURES)
MODEL_NAME = type(MODEL).__name__
MODEL_LABEL = re.sub(r"(?<!^)(?=[A-Z])", " ", MODEL_NAME)  # "LinearRegression" -> "Linear Regression"
log.info("Loaded %s with %d features: %s", MODEL_NAME, len(FEATURE_NAMES), FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def format_number(value: float) -> str:
    """Plain, readable number (no trailing zeros)."""
    if float(value).is_integer():
        return f"{int(value):,}" if abs(value) >= 10000 else str(int(value))
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def format_currency(amount: float) -> str:
    """Format as currency, e.g. $1,234,567 (or 12,34,567 with Indian grouping)."""
    sign = "-" if amount < 0 else ""
    digits = str(int(round(abs(amount))))
    if CURRENCY_GROUPING == "indian" and len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        digits = f"{head},{tail}"
    else:
        digits = f"{int(digits):,}"
    return f"{sign}{CURRENCY_SYMBOL}{digits}"


def parse_value(spec: dict, raw: str | None) -> float | int:
    """Validate one submitted value. Raises ValueError with a user-friendly message."""
    text = (raw or "").strip().replace(",", "")
    if not text:
        raise ValueError("This field is required.")
    if len(text) > 32:
        raise ValueError("That value is too long.")
    try:
        value = float(text)
    except ValueError:
        raise ValueError("Enter a valid number.") from None
    if not math.isfinite(value):
        raise ValueError("Enter a valid number.")
    if spec["type"] == "integer":
        if not value.is_integer():
            raise ValueError("Enter a whole number.")
        value = int(value)
    lo, hi = spec["min"], spec["max"]
    if lo is not None and value < lo:
        raise ValueError(f"Must be at least {format_number(lo)}.")
    if hi is not None and value > hi:
        raise ValueError(f"Must be at most {format_number(hi)}.")
    return value


def get_csrf_token() -> str:
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(32)
    return session["_csrf"]


def csrf_is_valid() -> bool:
    sent = request.form.get("csrf_token", "")
    expected = session.get("_csrf", "")
    return bool(expected) and secrets.compare_digest(sent, expected)


@app.context_processor
def inject_globals():
    return {
        "csrf_token": get_csrf_token,
        "site_name": "HomeValue AI",
        "year": datetime.now().year,
        "feature_count": len(FEATURES),
        "model_label": MODEL_LABEL,
    }


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.path.startswith("/predict"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", sections=SECTIONS, values={}, errors={})

    values = {f["name"]: (request.form.get(f["name"]) or "").strip() for f in FEATURES}

    if not csrf_is_valid():
        flash("Your session expired. Please submit the form again.", "warning")
        return render_template("predict.html", sections=SECTIONS, values=values, errors={}), 400

    parsed, errors = {}, {}
    for spec in FEATURES:
        try:
            parsed[spec["name"]] = parse_value(spec, request.form.get(spec["name"]))
        except ValueError as exc:
            errors[spec["name"]] = str(exc)

    if errors:
        flash(f"Please fix {len(errors)} field{'s' if len(errors) != 1 else ''} highlighted below.", "danger")
        return render_template("predict.html", sections=SECTIONS, values=values, errors=errors), 422

    try:
        # Column names and order come from the model itself.
        frame = pd.DataFrame([[parsed[n] for n in FEATURE_NAMES]], columns=FEATURE_NAMES)
        prediction = float(MODEL.predict(frame)[0])
    except Exception:  # noqa: BLE001 - never leak internals to the user
        log.exception("Prediction failed")
        flash("Something went wrong while generating the estimate. Please try again.", "danger")
        return render_template("predict.html", sections=SECTIONS, values=values, errors={}), 500

    if not math.isfinite(prediction) or prediction <= 0:
        flash("These inputs fall outside the range the model can estimate reliably "
              "(it returned a non-positive value). Please check your entries and try again.", "warning")
        return render_template("predict.html", sections=SECTIONS, values=values, errors={}), 422

    summary = [{"label": f["label"], "icon": f["icon"], "value": format_number(parsed[f["name"]])}
               for f in FEATURES]
    flash("Estimate generated successfully.", "success")
    return render_template(
        "result.html",
        price=format_currency(prediction),
        price_raw=round(prediction),
        symbol=CURRENCY_SYMBOL,
        summary=summary,
    )


@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_NAME, features=len(FEATURES))


def _error_page(code: int, title: str, message: str):
    return render_template("404.html", code=code, title=title, message=message), code


@app.errorhandler(404)
def not_found(_e):
    return _error_page(404, "This page is off the market",
                       "The page you're looking for doesn't exist or has moved.")


@app.errorhandler(405)
def method_not_allowed(_e):
    return _error_page(405, "That's not how this door opens",
                       "This page doesn't support that request method.")


@app.errorhandler(413)
def too_large(_e):
    return _error_page(413, "That request was too large", "Please submit only the form values.")


@app.errorhandler(500)
def server_error(_e):
    return _error_page(500, "Something broke on our side",
                       "We hit an unexpected error. Please try again in a moment.")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
