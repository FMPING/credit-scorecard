"""
main.py
-------
FastAPI scoring API for the credit scorecard.

Endpoints:
    GET  /health  — liveness check
    POST /score   — score a single applicant
    GET  /model-info — model metadata and validation metrics
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from api.schemas import ScoringRequest, ScoringResponse
from src.scorecard import predict_score
from src.features import run_feature_engineering


# ---------------------------------------------------------------------------
# Model artifacts — loaded once at startup
# ---------------------------------------------------------------------------

ARTIFACTS: dict = {}

MODELS_DIR = Path("models")


def load_artifacts() -> None:
    """Load all model artifacts into memory at startup."""
    required = [
        "models/binning_process.pkl",
        "models/logistic_model.pkl",
    ]
    for path in required:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}. "
                "Run the training pipeline first."
            )

    ARTIFACTS["binning_process"] = joblib.load("models/binning_process.pkl")
    ARTIFACTS["model"]           = joblib.load("models/logistic_model.pkl")
    ARTIFACTS["factor"]          = 28.8539   # PDO calibration factor
    ARTIFACTS["offset"]          = 487.1229  # PDO calibration offset
    ARTIFACTS["selected_features"] = [
        "total_late_payments", "revolving_util", "late_90",
        "has_severe_delinquency", "late_30_59", "credit_line_utilization",
        "age", "income_per_dependent", "monthly_income",
        "open_credit_lines", "debt_ratio", "real_estate_loans",
        "dependents", "estimated_monthly_debt",
    ]
    print("[startup] All artifacts loaded successfully")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Credit Scorecard API",
    description=(
        "End-to-end credit scorecard built on the Give Me Some Credit dataset. "
        "KS=56, Gini=0.71, AUC=0.86, PSI=0.0002."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Decision engine
# ---------------------------------------------------------------------------

def score_to_decision(score: int) -> tuple[str, str]:
    if score >= 610:
        return "APPROVE",  "Low risk (610+)"
    elif score >= 560:
        return "REVIEW",   "Medium risk (560–609)"
    else:
        return "DECLINE",  "High risk (<560)"


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

def prepare_features(req: ScoringRequest) -> pd.DataFrame:
    """
    Convert a ScoringRequest into a feature-engineered DataFrame
    ready for WoE transformation.

    Mirrors the preprocessing + feature engineering pipeline,
    applied to a single applicant.
    """
    raw = pd.DataFrame([{
        "target":             0,           # placeholder — not used
        "revolving_util":     req.revolving_utilization,
        "age":                req.age,
        "late_30_59":         req.number_of_time_30_59_days_past_due,
        "debt_ratio":         req.debt_ratio,
        "monthly_income":     req.monthly_income,
        "open_credit_lines":  req.number_of_open_credit_lines,
        "late_90":            req.number_of_times_90_days_late,
        "real_estate_loans":  req.number_real_estate_loans,
        "late_60_89":         req.number_of_time_60_89_days_past_due,
        "dependents":         req.number_of_dependents,
        "income_missing":     0,
        "age_band":           "unknown",
    }])

    # Feature engineering (same as src/features.py)
    raw = run_feature_engineering(raw)
    return raw


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["ops"])
def health():
    """Liveness check — returns 200 if the API is running."""
    return {"status": "ok", "artifacts_loaded": len(ARTIFACTS) > 0}


@app.get("/model-info", tags=["ops"])
def model_info():
    """Model metadata and out-of-sample validation metrics."""
    return {
        "model":   "Logistic Regression with WoE encoding",
        "dataset": "Give Me Some Credit (Kaggle)",
        "features": len(ARTIFACTS.get("selected_features", [])),
        "calibration": {"pdo": 20, "target_score": 600, "target_odds": 50},
        "validation": {
            "ks":   56.30,
            "gini": 0.7145,
            "auc":  0.8573,
            "psi":  0.0002,
        },
        "score_range": {"min": 300, "max": 850},
    }


@app.post("/score", response_model=ScoringResponse, tags=["scoring"])
def score(req: ScoringRequest):
    """
    Score a single credit applicant.

    Runs the full pipeline:
        1. Feature engineering on raw inputs
        2. WoE transformation using fitted BinningProcess
        3. Logistic regression → P(default)
        4. PDO calibration → credit score (300–850)
        5. Decision engine → APPROVE / REVIEW / DECLINE
    """
    try:
        # 1. Feature engineering
        features_df = prepare_features(req)

        # 2. WoE transformation
        bp = ARTIFACTS["binning_process"]
        selected = ARTIFACTS["selected_features"]
        fitted_features = bp.variable_names
        available = [f for f in fitted_features if f in features_df.columns]

        X_woe_all = bp.transform(features_df[available], metric="woe")
        X_woe_all.columns = [f"{c}_woe" for c in available]

        selected_woe = [f"{f}_woe" for f in selected if f"{f}_woe" in X_woe_all.columns]
        X_woe = X_woe_all[selected_woe]

        # 3 & 4. Score
        model  = ARTIFACTS["model"]
        factor = ARTIFACTS["factor"]
        offset = ARTIFACTS["offset"]

        pd_prob = float(model.predict_proba(X_woe)[0, 1])
        score   = int(predict_score(model, X_woe, factor, offset)[0])

        # 5. Decision
        decision, band = score_to_decision(score)

        return ScoringResponse(
            score=score,
            pd=round(pd_prob, 4),
            decision=decision,
            score_band=band,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))