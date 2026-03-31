"""
scorecard.py
------------
Logistic regression model, PDO calibration, and scorecard points table.

Pipeline:
    1. Fit logistic regression on WoE-transformed features
    2. Calibrate output to a 300-850 score scale using PDO method
    3. Generate a scorecard points table (points per bin per variable)
    4. Persist model artifacts for the API
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV


# ---------------------------------------------------------------------------
# Constants — PDO calibration parameters
# ---------------------------------------------------------------------------

PDO           = 20     # points to double the odds
TARGET_SCORE  = 600    # score assigned at target odds
TARGET_ODDS   = 50     # good:bad odds at target score (50:1)
SCORE_MIN     = 300
SCORE_MAX     = 850
MODELS_DIR    = Path("models")


# ---------------------------------------------------------------------------
# Step 1 — Fit logistic regression
# ---------------------------------------------------------------------------

def fit_logistic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    C: float = 1.0,
    max_iter: int = 1000,
) -> LogisticRegression:
    """
    Fit a logistic regression on WoE-transformed features.

    Why logistic regression (not XGBoost)?
        - WoE-encoded inputs make the log-odds relationship linear,
          which is the theoretical assumption of logistic regression.
        - Coefficients map directly to scorecard points — interpretable
          and auditable, which is required in regulated credit environments.
        - Monotonicity is preserved by design when WoE is monotonic.

    Parameters
    ----------
    C : float
        Inverse regularisation strength. Smaller = more regularisation.
        Default 1.0 works well for WoE-encoded inputs.
    """
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="lbfgs",
        random_state=42,
    )
    model.fit(X_train, y_train)

    print(f"[fit_logistic] Intercept: {model.intercept_[0]:.4f}")
    print(f"[fit_logistic] Coefficients: {len(model.coef_[0])} features")
    return model


# ---------------------------------------------------------------------------
# Step 2 — PDO calibration
# ---------------------------------------------------------------------------

def compute_calibration_params(
    pdo: float = PDO,
    target_score: float = TARGET_SCORE,
    target_odds: float = TARGET_ODDS,
) -> tuple[float, float]:
    """
    Compute factor and offset for the PDO score scale.

    Formula:
        factor = PDO / ln(2)
        offset = target_score - factor * ln(target_odds)

    These two parameters define the linear mapping:
        score = offset + factor * ln(odds)

    where odds = P(good) / P(bad) = (1 - PD) / PD
    """
    factor = pdo / np.log(2)
    offset = target_score - factor * np.log(target_odds)
    print(f"[calibration] factor={factor:.4f}  offset={offset:.4f}")
    return factor, offset


def predict_score(
    model: LogisticRegression,
    X_woe: pd.DataFrame,
    factor: float,
    offset: float,
) -> np.ndarray:
    """
    Convert model probability output to calibrated credit score.

    Steps:
        1. Get P(default) from logistic regression
        2. Compute odds = (1 - PD) / PD
        3. Apply: score = offset + factor * ln(odds)
        4. Clip to [300, 850]
    """
    pd_prob = model.predict_proba(X_woe)[:, 1]   # P(default)
    odds    = (1 - pd_prob) / (pd_prob + 1e-10)   # avoid division by zero
    scores  = offset + factor * np.log(odds + 1e-10)
    scores  = np.clip(scores, SCORE_MIN, SCORE_MAX).round().astype(int)
    return scores


# ---------------------------------------------------------------------------
# Step 3 — Scorecard points table
# ---------------------------------------------------------------------------

def build_scorecard_table(
    model: LogisticRegression,
    binning_process,
    selected_features: list[str],
    factor: float,
    offset: float,
) -> pd.DataFrame:
    """
    Build the scorecard points table — points assigned per bin per variable.

    Formula for points contributed by variable j in bin i:
        points_ij = -(beta_j * WoE_ij + intercept/n_vars) * factor

    The intercept is distributed evenly across all variables.
    This is the classic scorecard points decomposition.

    Returns a DataFrame with columns:
        feature, bin, woe, points
    """
    intercept   = model.intercept_[0]
    coefs       = model.coef_[0]
    n_vars      = len(selected_features)
    records     = []

    for i, feature in enumerate(selected_features):
        if feature not in binning_process.variable_names:
            continue

        optb      = binning_process.get_binned_variable(feature)
        bin_table = optb.binning_table.build()

        # Drop summary rows (Total, etc.)
        bin_table = bin_table[~bin_table.index.astype(str).str.contains("Special|Missing|Total", na=False)].copy()

        for _, row in bin_table.iterrows():
            woe    = row.get("WoE", 0)
            points = -(coefs[i] * woe + intercept / n_vars) * factor
            records.append({
                "feature": feature,
                "bin":     str(row.name),
                "woe":     round(float(woe), 4),
                "points":  round(float(points), 1),
            })

    scorecard_df = pd.DataFrame(records)
    print(f"[build_scorecard_table] {len(scorecard_df)} rows across "
          f"{scorecard_df['feature'].nunique()} features")
    return scorecard_df


# ---------------------------------------------------------------------------
# Step 4 — Persist artifacts
# ---------------------------------------------------------------------------

def save_model(model: LogisticRegression, path: str = "models/logistic_model.pkl") -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, path)
    print(f"[save_model] Saved to {path}")


def load_model(path: str = "models/logistic_model.pkl") -> LogisticRegression:
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_scorecard(
    X_train_woe: pd.DataFrame,
    y_train: pd.Series,
    X_test_woe: pd.DataFrame,
    y_test: pd.Series,
    binning_process,
    selected_features: list[str],
) -> dict:
    """
    Full scorecard pipeline: fit → calibrate → score → scorecard table.

    Returns a dict with:
        model           : fitted LogisticRegression
        factor, offset  : PDO calibration parameters
        train_scores    : calibrated scores for training set
        test_scores     : calibrated scores for test set
        scorecard_table : points per bin per variable
    """
    model  = fit_logistic(X_train_woe, y_train)
    factor, offset = compute_calibration_params()

    train_scores = predict_score(model, X_train_woe, factor, offset)
    test_scores  = predict_score(model, X_test_woe,  factor, offset)

    print(f"\n[run_scorecard] Train score — mean: {train_scores.mean():.0f} "
          f"std: {train_scores.std():.0f} "
          f"min: {train_scores.min()} max: {train_scores.max()}")
    print(f"[run_scorecard] Test  score — mean: {test_scores.mean():.0f} "
          f"std: {test_scores.std():.0f} "
          f"min: {test_scores.min()} max: {test_scores.max()}")

    scorecard_table = build_scorecard_table(
        model, binning_process, selected_features, factor, offset
    )

    save_model(model)

    return {
        "model":           model,
        "factor":          factor,
        "offset":          offset,
        "train_scores":    train_scores,
        "test_scores":     test_scores,
        "scorecard_table": scorecard_table,
    }