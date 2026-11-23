"""
analytics.py
------------
Derives simple statistics from a set of matched applicant rows.
All numbers are computed directly from the dataset — the LLM does not invent them.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Core statistics builder
# ──────────────────────────────────────────────────────────────────────────────

def compute_statistics(matched: pd.DataFrame, user_profile: dict[str, Any]) -> dict[str, Any]:
    """
    Compute a statistics summary from the top-N matched applicants.

    Returns a dict with all figures needed by both the UI and the LLM prompt.
    """
    total = len(matched)
    if total == 0:
        return {"total": 0, "error": "No similar applicants found."}

    outcome_counts = matched["admission_result"].value_counts().to_dict()
    accepted   = outcome_counts.get("Accepted", 0)
    waitlisted = outcome_counts.get("Waitlisted", 0)
    rejected   = outcome_counts.get("Rejected", 0)

    # ── Accepted-applicant sub-group ──────────────────────────────────────
    acc_df = matched[matched["admission_result"] == "Accepted"]

    accepted_gpa_avg   = round(acc_df["gpa"].mean(), 2) if len(acc_df) > 0 else None
    accepted_gpa_range = (
        (round(acc_df["gpa"].min(), 2), round(acc_df["gpa"].max(), 2))
        if len(acc_df) > 0 else None
    )
    accepted_research_avg = (
        round(acc_df["research_experience_count"].mean(), 1) if len(acc_df) > 0 else None
    )
    accepted_pub_dist = (
        acc_df["publications"].value_counts().to_dict() if len(acc_df) > 0 else {}
    )
    accepted_internship_avg = (
        round(acc_df["internship_count"].mean(), 1) if len(acc_df) > 0 else None
    )
    accepted_universities = (
        acc_df["university_applied_to"].value_counts().head(5).to_dict()
        if len(acc_df) > 0 else {}
    )

    # ── Rejected-applicant sub-group ──────────────────────────────────────
    rej_df = matched[matched["admission_result"] == "Rejected"]

    rejected_gpa_avg = round(rej_df["gpa"].mean(), 2) if len(rej_df) > 0 else None
    rejected_research_avg = (
        round(rej_df["research_experience_count"].mean(), 1) if len(rej_df) > 0 else None
    )
    rejected_pub_dist = (
        rej_df["publications"].value_counts().to_dict() if len(rej_df) > 0 else {}
    )

    # ── Overall stats ─────────────────────────────────────────────────────
    overall_gpa_avg = round(matched["gpa"].mean(), 2)
    gpa_range       = (round(matched["gpa"].min(), 2), round(matched["gpa"].max(), 2))
    research_avg    = round(matched["research_experience_count"].mean(), 1)
    pub_dist        = matched["publications"].value_counts().to_dict()
    internship_avg  = round(matched["internship_count"].mean(), 1)
    universities    = matched["university_applied_to"].value_counts().head(8).to_dict()
    programs        = matched["program_name"].value_counts().head(6).to_dict()
    funding_dist    = matched["funding_result"].value_counts().to_dict()

    # ── GRE among those who had it ─────────────────────────────────────────
    gre_df = matched.dropna(subset=["gre"])
    gre_avg = round(gre_df["gre"].mean(), 0) if len(gre_df) > 0 else None

    acc_gre_df = acc_df.dropna(subset=["gre"])
    accepted_gre_avg = round(acc_gre_df["gre"].mean(), 0) if len(acc_gre_df) > 0 else None

    # ── Target program fit (if user specified targets) ────────────────────
    target_programs = user_profile.get("target_programs", [])
    target_universities = user_profile.get("target_universities", [])

    program_fit: list[dict] = []
    for prog in (target_programs or []):
        prog_matches = matched[
            matched["program_name"].str.contains(prog, case=False, na=False) |
            matched["university_applied_to"].str.contains(prog, case=False, na=False)
        ]
        if len(prog_matches) > 0:
            p_outcomes = prog_matches["admission_result"].value_counts().to_dict()
            program_fit.append({
                "target": prog,
                "similar_count": len(prog_matches),
                "outcomes": p_outcomes,
            })

    for uni in (target_universities or []):
        uni_matches = matched[
            matched["university_applied_to"].str.contains(uni, case=False, na=False)
        ]
        if len(uni_matches) > 0:
            u_outcomes = uni_matches["admission_result"].value_counts().to_dict()
            program_fit.append({
                "target": uni,
                "similar_count": len(uni_matches),
                "outcomes": u_outcomes,
            })

    # ── Key differentiators (accepted vs rejected) ─────────────────────────
    differentiators: list[str] = []

    if accepted_gpa_avg and rejected_gpa_avg:
        diff = round(accepted_gpa_avg - rejected_gpa_avg, 2)
        if abs(diff) >= 0.1:
            direction = "higher" if diff > 0 else "lower"
            differentiators.append(
                f"Accepted applicants had a {direction} average GPA "
                f"({accepted_gpa_avg} vs {rejected_gpa_avg})."
            )

    if accepted_research_avg and rejected_research_avg:
        diff = round(accepted_research_avg - rejected_research_avg, 1)
        if abs(diff) >= 0.5:
            direction = "more" if diff > 0 else "fewer"
            differentiators.append(
                f"Accepted applicants had {direction} research experiences on average "
                f"({accepted_research_avg} vs {rejected_research_avg})."
            )

    if accepted_pub_dist and rejected_pub_dist:
        acc_pub_top  = max(accepted_pub_dist, key=accepted_pub_dist.get) if accepted_pub_dist else "None"
        rej_pub_top  = max(rejected_pub_dist, key=rejected_pub_dist.get) if rejected_pub_dist else "None"
        if acc_pub_top != rej_pub_top:
            differentiators.append(
                f"The most common publication level among accepted applicants was '{acc_pub_top}', "
                f"compared to '{rej_pub_top}' among rejected applicants."
            )

    return {
        # Counts
        "total":       total,
        "accepted":    accepted,
        "waitlisted":  waitlisted,
        "rejected":    rejected,

        # Overall matched group
        "overall_gpa_avg":  overall_gpa_avg,
        "gpa_range":        gpa_range,
        "research_avg":     research_avg,
        "pub_dist":         pub_dist,
        "internship_avg":   internship_avg,
        "universities":     universities,
        "programs":         programs,
        "funding_dist":     funding_dist,
        "gre_avg":          gre_avg,

        # Accepted sub-group
        "accepted_gpa_avg":       accepted_gpa_avg,
        "accepted_gpa_range":     accepted_gpa_range,
        "accepted_research_avg":  accepted_research_avg,
        "accepted_pub_dist":      accepted_pub_dist,
        "accepted_internship_avg": accepted_internship_avg,
        "accepted_universities":  accepted_universities,
        "accepted_gre_avg":       accepted_gre_avg,

        # Rejected sub-group
        "rejected_gpa_avg":      rejected_gpa_avg,
        "rejected_research_avg": rejected_research_avg,
        "rejected_pub_dist":     rejected_pub_dist,

        # Differentiators
        "differentiators": differentiators,

        # Target fit
        "program_fit": program_fit,
    }


def format_statistics_for_display(stats: dict[str, Any]) -> str:
    """
    Return a plain-text summary of the statistics block.
    Used as context in the Bedrock prompt.
    """
    lines: list[str] = []
    total = stats.get("total", 0)

    lines.append(f"SIMILAR APPLICANTS ANALYZED: {total}")
    lines.append(
        f"  Accepted: {stats['accepted']}  |  "
        f"Waitlisted: {stats['waitlisted']}  |  "
        f"Rejected: {stats['rejected']}"
    )
    lines.append("")

    lines.append("OVERALL GROUP STATS:")
    lines.append(f"  Average GPA: {stats['overall_gpa_avg']}  (range {stats['gpa_range']})")
    lines.append(f"  Average research experiences: {stats['research_avg']}")
    lines.append(f"  Average internships: {stats['internship_avg']}")
    if stats.get("gre_avg"):
        lines.append(f"  Average GRE (among those who reported): {stats['gre_avg']}")
    if stats.get("pub_dist"):
        pub_str = ", ".join(f"{k}: {v}" for k, v in stats["pub_dist"].items())
        lines.append(f"  Publication distribution: {pub_str}")
    lines.append("")

    if stats["accepted"] > 0:
        lines.append("ACCEPTED APPLICANTS (sub-group):")
        lines.append(f"  Average GPA: {stats['accepted_gpa_avg']}  (range {stats['accepted_gpa_range']})")
        lines.append(f"  Average research experiences: {stats['accepted_research_avg']}")
        lines.append(f"  Average internships: {stats['accepted_internship_avg']}")
        if stats.get("accepted_gre_avg"):
            lines.append(f"  Average GRE: {stats['accepted_gre_avg']}")
        if stats.get("accepted_pub_dist"):
            pub_str = ", ".join(f"{k}: {v}" for k, v in stats["accepted_pub_dist"].items())
            lines.append(f"  Publications: {pub_str}")
        lines.append("")

    if stats["rejected"] > 0:
        lines.append("REJECTED APPLICANTS (sub-group):")
        lines.append(f"  Average GPA: {stats['rejected_gpa_avg']}")
        lines.append(f"  Average research experiences: {stats['rejected_research_avg']}")
        if stats.get("rejected_pub_dist"):
            pub_str = ", ".join(f"{k}: {v}" for k, v in stats["rejected_pub_dist"].items())
            lines.append(f"  Publications: {pub_str}")
        lines.append("")

    if stats.get("differentiators"):
        lines.append("KEY DIFFERENTIATORS (accepted vs rejected):")
        for d in stats["differentiators"]:
            lines.append(f"  - {d}")
        lines.append("")

    if stats.get("universities"):
        uni_str = ", ".join(stats["universities"].keys())
        lines.append(f"UNIVERSITIES IN MATCHED SET: {uni_str}")
        lines.append("")

    if stats.get("program_fit"):
        lines.append("TARGET PROGRAM FIT:")
        for pf in stats["program_fit"]:
            outcomes_str = ", ".join(f"{k}: {v}" for k, v in pf["outcomes"].items())
            lines.append(
                f"  '{pf['target']}': {pf['similar_count']} similar applicant(s) → {outcomes_str}"
            )
        lines.append("")

    return "\n".join(lines)
