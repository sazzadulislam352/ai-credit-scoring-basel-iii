"""
AI-driven credit scoring and default-probability (PD) modeling for
Basel III risk-weighted asset (RWA) optimisation.

Clean, compact implementation of the method described in:
  Islam, S. (2026). "AI-driven credit scoring and default probability
  modeling for Basel III risk-weighted asset optimization in
  banking." American Journal of Scholarly Research and Innovation,
  5(01), 1-32. DOI: 10.63125/pkpawp97

Pipeline:
  1. Train a gradient-boosting PD model on borrower features and
     evaluate discrimination (AUC) and calibration.
  2. Convert PDs into Basel III-style risk weights with the Basel
     corporate IRB risk-weight function, then RWA = EAD x RW and
     minimum capital = 8% of RWA.
  3. Compare portfolio capital under the AI PD model against a
     coarse traditional scorecard (rating buckets) — the paper's
     optimisation argument: finer, better-calibrated PDs allocate
     capital more accurately.

All data are SYNTHETIC DEMO DATA generated in this file. The IRB
formula below is the standard published Basel supervisory function
(simplified, single maturity adjustment omitted). Results
demonstrate the pipeline only and will not reproduce the paper's
figures.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from scipy.stats import norm

RNG = np.random.default_rng(9)

FEATURES = ["credit_utilisation", "debt_to_income", "delinquencies_24m",
            "income", "account_age_years", "loan_to_value",
            "employment_stability"]


# ----------------------------------------------------------------------
# Synthetic demo borrowers
# ----------------------------------------------------------------------
def make_borrowers(n: int = 8000) -> pd.DataFrame:
    util = np.clip(RNG.beta(2.0, 3.5, n), 0, 1)
    dti = np.clip(RNG.beta(2.2, 5.0, n), 0.02, 0.9)
    delinq = RNG.poisson(0.5, n)
    income = RNG.lognormal(10.7, 0.5, n)
    age = RNG.gamma(3.2, 2.4, n)
    ltv = np.clip(RNG.beta(3, 2.2, n), 0.05, 1.05)
    emp = np.clip(RNG.normal(0.65, 0.2, n), 0, 1)
    logit = (-3.4 + 2.6 * util + 2.2 * dti + 0.75 * delinq
             + 1.4 * ltv - 0.9 * emp - 0.10 * age
             + RNG.normal(0, 0.8, n))
    pd_true = 1 / (1 + np.exp(-logit))
    y = (RNG.random(n) < pd_true).astype(int)
    ead = income * RNG.uniform(0.4, 2.4, n)          # exposure at default
    return pd.DataFrame({
        "credit_utilisation": util, "debt_to_income": dti,
        "delinquencies_24m": delinq, "income": income,
        "account_age_years": age, "loan_to_value": ltv,
        "employment_stability": emp, "default": y, "ead": ead,
        "pd_true": pd_true})


# ----------------------------------------------------------------------
# Basel IRB corporate risk-weight function (simplified, LGD = 45%)
# ----------------------------------------------------------------------
def basel_risk_weight(pd_est: np.ndarray, lgd: float = 0.45) -> np.ndarray:
    pd_c = np.clip(pd_est, 0.0003, 0.999)
    rho = (0.12 * (1 - np.exp(-50 * pd_c)) / (1 - np.exp(-50))
           + 0.24 * (1 - (1 - np.exp(-50 * pd_c)) / (1 - np.exp(-50))))
    k = lgd * norm.cdf(np.sqrt(1 / (1 - rho)) * norm.ppf(pd_c)
                       + np.sqrt(rho / (1 - rho)) * norm.ppf(0.999)) \
        - lgd * pd_c
    return 12.5 * k                                   # RW = 12.5 x K


def portfolio_capital(df: pd.DataFrame, pd_col: str) -> dict:
    rw = basel_risk_weight(df[pd_col].values)
    rwa = (df["ead"] * rw).sum()
    return {"total_EAD": df["ead"].sum(), "RWA": rwa,
            "capital_8pct": 0.08 * rwa, "avg_RW": float(
                np.average(rw, weights=df["ead"]))}


def scorecard_pd(df: pd.DataFrame) -> pd.Series:
    """Coarse traditional scorecard: 4 buckets from utilisation+DTI."""
    score = df["credit_utilisation"] + df["debt_to_income"]
    bins = pd.qcut(score, 4, labels=[0.01, 0.03, 0.08, 0.18])
    return bins.astype(float)


def main():
    print("=== AI credit scoring + Basel III RWA (synthetic demo) ===\n")
    df = make_borrowers()
    X, y = df[FEATURES], df["default"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                              random_state=0, stratify=y)
    model = GradientBoostingClassifier(random_state=0)
    model.fit(X_tr, y_tr)
    df_te = df.loc[X_te.index].copy()
    df_te["pd_ai"] = model.predict_proba(X_te)[:, 1]
    df_te["pd_scorecard"] = scorecard_pd(df_te)

    auc = roc_auc_score(y_te, df_te["pd_ai"])
    brier = brier_score_loss(y_te, df_te["pd_ai"])
    print(f"AI PD model:  AUC = {auc:.3f}   Brier = {brier:.4f}   "
          f"(observed default rate {y_te.mean():.1%})")

    cap_ai = portfolio_capital(df_te, "pd_ai")
    cap_sc = portfolio_capital(df_te, "pd_scorecard")
    cap_true = portfolio_capital(df_te, "pd_true")
    table = pd.DataFrame({
        "AI PD model": cap_ai, "Traditional scorecard": cap_sc,
        "Oracle (true PD)": cap_true}).T
    table["capital_8pct"] = table["capital_8pct"].round(0)
    table["RWA"] = table["RWA"].round(0)
    table["total_EAD"] = table["total_EAD"].round(0)
    table["avg_RW"] = table["avg_RW"].round(3)
    print("\n--- Portfolio capital under each PD source (test set) ---")
    print(table.to_string())

    saving = 1 - cap_ai["capital_8pct"] / cap_sc["capital_8pct"]
    print(f"\nCapital vs scorecard: {saving:+.1%} with the AI model; "
          f"distance to oracle capital: "
          f"{abs(cap_ai['capital_8pct'] - cap_true['capital_8pct']) / cap_true['capital_8pct']:.1%}.")
    print("Reading (per the paper): better-calibrated, finer-grained PDs "
          "stop good borrowers subsidising bad ones — capital follows "
          "measured risk instead of coarse buckets.")


if __name__ == "__main__":
    main()
