"""
matching.py
-----------
Loads the synthetic applicants dataset and scores each record against
a user-supplied profile using a weighted similarity function.

No machine learning is used — pure arithmetic comparison.
"""

from __future__ import annotations

import os
import pandas as pd
from typing import Any

# ── Ordered publication levels (used for distance calculation) ─────────────
PUB_LEVELS: dict[str, int] = {
    "None": 0,
    "Submitted": 1,
    "Workshop/Poster": 2,
    "Conference": 3,
    "Journal": 4,
}

# ── Ordered school-tier levels ─────────────────────────────────────────────
TIER_LEVELS: dict[str, int] = {
    "T1 (Top-10)": 4,
    "T2 (Top-25)": 3,
    "T3 (Top-50)": 2,
    "T4 (Top-100)": 1,
    "T5 (Regional/Other)": 0,
}

# ── Default data path (relative to project root) ───────────────────────────
_DEFAULT_CSV = os.path.join(
    os.path.dirname(__file__), "..", "data", "applicants.csv"
)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset loader
# ──────────────────────────────────────────────────────────────────────────────

def load_dataset(csv_path: str = _DEFAULT_CSV) -> pd.DataFrame:
    """Return the applicants DataFrame with cleaned types."""
    df = pd.read_csv(csv_path)
    df["gpa"] = pd.to_numeric(df["gpa"], errors="coerce")
    df["gre"] = pd.to_numeric(df["gre"], errors="coerce")          # NaN when missing
    df["research_experience_count"] = pd.to_numeric(
        df["research_experience_count"], errors="coerce"
    ).fillna(0).astype(int)
    df["research_months"] = pd.to_numeric(
        df["research_months"], errors="coerce"
    ).fillna(0).astype(int)
    df["internship_count"] = pd.to_numeric(
        df["internship_count"], errors="coerce"
    ).fillna(0).astype(int)
    df["pub_level"] = df["publications"].map(PUB_LEVELS).fillna(0).astype(int)
    df["tier_level"] = df["undergraduate_school_tier"].map(TIER_LEVELS).fillna(0).astype(int)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Core similarity scorer
# ──────────────────────────────────────────────────────────────────────────────

def _similarity_score(user: dict[str, Any], row: pd.Series) -> float:
    """
    Returns a similarity score in [0, 1] between the user profile and one
    dataset row.  Higher = more similar.

    Weights (must sum to 1.0):
      GPA similarity              0.25
      Degree type match           0.15
      Field match                 0.20
      Research experience         0.15
      Publication level           0.10
      Internship count            0.08
      GRE similarity (optional)   0.07
    """
    score = 0.0

    # ── GPA similarity (weight 0.25) ──────────────────────────────────────
    user_gpa = float(user.get("gpa") or 0)
    row_gpa  = float(row["gpa"]) if not pd.isna(row["gpa"]) else 0.0
    gpa_sim  = max(0.0, 1.0 - abs(user_gpa - row_gpa) / 1.5)   # 1.5-point range → 0
    score   += 0.25 * gpa_sim

    # ── Degree type match (weight 0.15) ───────────────────────────────────
    if user.get("degree") and str(user["degree"]).strip() == str(row["degree_applied_for"]).strip():
        score += 0.15

    # ── Field match (weight 0.20) ─────────────────────────────────────────
    if user.get("field") and str(user["field"]).strip() == str(row["field"]).strip():
        score += 0.20

    # ── Research experience count (weight 0.15) ───────────────────────────
    user_rc  = int(user.get("research_experience_count") or 0)
    row_rc   = int(row["research_experience_count"])
    rc_sim   = max(0.0, 1.0 - abs(user_rc - row_rc) / 4.0)      # max diff 4
    score   += 0.15 * rc_sim

    # ── Publication level (weight 0.10) ───────────────────────────────────
    user_pub = PUB_LEVELS.get(str(user.get("publications", "None")), 0)
    row_pub  = int(row["pub_level"])
    pub_sim  = max(0.0, 1.0 - abs(user_pub - row_pub) / 4.0)    # max diff 4
    score   += 0.10 * pub_sim

    # ── Internship count (weight 0.08) ────────────────────────────────────
    user_ic  = int(user.get("internship_count") or 0)
    row_ic   = int(row["internship_count"])
    ic_sim   = max(0.0, 1.0 - abs(user_ic - row_ic) / 3.0)      # max diff 3
    score   += 0.08 * ic_sim

    # ── GRE similarity (weight 0.07, only when both have GRE) ─────────────
    user_gre = user.get("gre")
    row_gre  = row["gre"]
    if user_gre and not pd.isna(row_gre):
        gre_sim = max(0.0, 1.0 - abs(float(user_gre) - float(row_gre)) / 45.0)  # 45-pt range
        score  += 0.07 * gre_sim
    else:
        # Neither side has GRE → neutral contribution (half weight)
        score += 0.035

    return round(score, 4)


# ──────────────────────────────────────────────────────────────────────────────
# Public interface
# ──────────────────────────────────────────────────────────────────────────────

def find_similar_applicants(
    user_profile: dict[str, Any],
    top_n: int = 8,
    csv_path: str = _DEFAULT_CSV,
) -> pd.DataFrame:
    """
    Score every applicant in the dataset against the user profile and
    return the top_n most similar rows, sorted descending by similarity.

    Parameters
    ----------
    user_profile : dict
        Keys expected (all optional — missing keys score neutrally):
            gpa, degree, field, research_experience_count,
            publications, internship_count, gre
    top_n : int
        Number of similar applicants to return (default 8).
    csv_path : str
        Path to the applicants CSV.

    Returns
    -------
    pd.DataFrame
        Top-N rows from the dataset with an added `similarity_score` column.
    """
    df = load_dataset(csv_path)
    df["similarity_score"] = df.apply(
        lambda row: _similarity_score(user_profile, row), axis=1
    )
    top = (
        df.sort_values("similarity_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return top


def score_breakdown(user_profile: dict[str, Any], row: pd.Series) -> dict[str, float]:
    """
    Return per-dimension contribution for a single row.
    Useful for debugging / display.
    """
    breakdown: dict[str, float] = {}

    user_gpa = float(user_profile.get("gpa") or 0)
    row_gpa  = float(row["gpa"]) if not pd.isna(row["gpa"]) else 0.0
    breakdown["GPA similarity (×0.25)"] = round(
        0.25 * max(0.0, 1.0 - abs(user_gpa - row_gpa) / 1.5), 4
    )

    breakdown["Degree match (×0.15)"] = 0.15 if (
        user_profile.get("degree") and
        str(user_profile["degree"]).strip() == str(row["degree_applied_for"]).strip()
    ) else 0.0

    breakdown["Field match (×0.20)"] = 0.20 if (
        user_profile.get("field") and
        str(user_profile["field"]).strip() == str(row["field"]).strip()
    ) else 0.0

    user_rc = int(user_profile.get("research_experience_count") or 0)
    row_rc  = int(row["research_experience_count"])
    breakdown["Research count sim (×0.15)"] = round(
        0.15 * max(0.0, 1.0 - abs(user_rc - row_rc) / 4.0), 4
    )

    user_pub = PUB_LEVELS.get(str(user_profile.get("publications", "None")), 0)
    row_pub  = int(row["pub_level"])
    breakdown["Publication sim (×0.10)"] = round(
        0.10 * max(0.0, 1.0 - abs(user_pub - row_pub) / 4.0), 4
    )

    user_ic = int(user_profile.get("internship_count") or 0)
    row_ic  = int(row["internship_count"])
    breakdown["Internship sim (×0.08)"] = round(
        0.08 * max(0.0, 1.0 - abs(user_ic - row_ic) / 3.0), 4
    )

    user_gre = user_profile.get("gre")
    row_gre  = row["gre"]
    if user_gre and not pd.isna(row_gre):
        breakdown["GRE sim (×0.07)"] = round(
            0.07 * max(0.0, 1.0 - abs(float(user_gre) - float(row_gre)) / 45.0), 4
        )
    else:
        breakdown["GRE sim (×0.07, neutral)"] = 0.035

    return breakdown
