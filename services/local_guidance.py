"""
local_guidance.py
----------------
Deterministic, rule-based guidance generator that produces the same
7-section structure as the AWS Bedrock output, but built entirely from
the computed statistics — no LLM, no network, no credentials required.

This is used as an automatic fallback when AWS Bedrock is not configured,
so the prototype remains fully demonstrable without AWS access.

Every claim is derived directly from the statistics dict and matched
applicants — nothing is invented.
"""

from __future__ import annotations

from typing import Any
import pandas as pd


# Ordered publication levels (must match matching.py / prompts.py)
PUB_LEVELS: dict[str, int] = {
    "None": 0,
    "Submitted": 1,
    "Workshop/Poster": 2,
    "Conference": 3,
    "Journal": 4,
}


def _maybe_num(val) -> str:
    """Render a number cleanly, or 'N/A' if missing."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, float):
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


def generate_local_guidance(
    user_profile: dict[str, Any],
    matched_df: pd.DataFrame,
    stats: dict[str, Any],
) -> str:
    """
    Build the full 7-section guidance text from the user profile, the
    matched applicants DataFrame, and the statistics dict.

    Returns a plain-text string with ALL-CAPS section headers, matching
    the format the LLM is instructed to produce.
    """
    sections: list[str] = []

    sections.append(_profile_summary(user_profile))
    sections.append(_similar_applicants(matched_df, stats))
    sections.append(_outcome_patterns(stats))
    sections.append(_strengths(user_profile, stats))
    sections.append(_potential_gaps(user_profile, stats))
    sections.append(_program_fit(stats, user_profile))
    sections.append(_next_steps(user_profile, stats))

    return "\n\n".join(sections)


# ──────────────────────────────────────────────────────────────────────────────
# Section builders
# ──────────────────────────────────────────────────────────────────────────────

def _profile_summary(user: dict[str, Any]) -> str:
    lines = ["PROFILE SUMMARY", ""]

    degree = user.get("degree", "Not specified")
    field  = user.get("field", "Not specified")
    gpa    = user.get("gpa", "Not provided")
    tier   = user.get("undergraduate_school_tier", "Not specified")
    major  = user.get("undergraduate_major", "Not specified")

    lines.append(
        f"You are a {degree} applicant targeting {field}, with an undergraduate "
        f"degree in {major} from a {tier} institution and a GPA of {gpa}."
    )

    rc = int(user.get("research_experience_count", 0) or 0)
    rm = int(user.get("research_months", 0) or 0)
    pub = user.get("publications", "None")
    lines.append(
        f"You have {rc} research experience(s) totalling approximately {rm} months, "
        f"with your best publication level being {pub}."
    )

    ic = int(user.get("internship_count", 0) or 0)
    irel = user.get("internship_relevance", "N/A")
    lines.append(f"You have completed {ic} internship(s), rated as {irel}.")

    gre = user.get("gre")
    if gre:
        lines.append(f"You reported a GRE score of {gre}.")
    else:
        lines.append("You did not report a GRE score.")

    work = user.get("work_experience", "None")
    if work and work != "None":
        lines.append(f"Additional work experience: {work}.")

    interests = user.get("research_interests", "")
    if interests and interests != "Not provided":
        lines.append(f"Your research interests include: {interests}.")

    target_unis = user.get("target_universities", [])
    target_progs = user.get("target_programs", [])
    if target_unis or target_progs:
        parts = []
        if target_unis:
            parts.append("target universities: " + ", ".join(target_unis))
        if target_progs:
            parts.append("target programs: " + ", ".join(target_progs))
        lines.append("You specified " + "; ".join(parts) + ".")

    return "\n".join(lines)


def _similar_applicants(matched_df: pd.DataFrame, stats: dict) -> str:
    lines = ["SIMILAR APPLICANTS", ""]

    total = stats.get("total", len(matched_df))
    fields = matched_df["field"].value_counts()
    degrees = matched_df["degree_applied_for"].value_counts()
    top_field = fields.idxmax() if len(fields) > 0 else "various"
    top_degree = degrees.idxmax() if len(degrees) > 0 else "various"

    lines.append(
        f"We identified {total} applicants in the synthetic test dataset whose "
        f"profiles most closely resemble yours. They were primarily {top_degree} "
        f"applicants in {top_field} and related fields."
    )

    gpa_lo, gpa_hi = stats.get("gpa_range", ("N/A", "N/A"))
    lines.append(
        f"Their GPAs ranged from {_maybe_num(gpa_lo)} to {_maybe_num(gpa_hi)}, "
        f"averaging {stats.get('overall_gpa_avg', 'N/A')}."
    )
    lines.append(
        f"On average they had {stats.get('research_avg', 'N/A')} research experiences "
        f"and {stats.get('internship_avg', 'N/A')} internships."
    )

    if stats.get("gre_avg"):
        lines.append(
            f"Among those who reported a GRE score, the average was "
            f"{int(stats['gre_avg'])}."
        )

    pub_dist = stats.get("pub_dist", {})
    if pub_dist:
        pub_str = ", ".join(f"{k} ({v})" for k, v in pub_dist.items())
        lines.append(f"Their publication backgrounds: {pub_str}.")

    lines.append(
        "All of these records are synthetic and were matched to your profile using "
        "a weighted similarity score across GPA, degree, field, research, publications, "
        "internships, and GRE."
    )
    return "\n".join(lines)


def _outcome_patterns(stats: dict) -> str:
    lines = ["OUTCOME PATTERNS", ""]

    total = stats.get("total", 0)
    acc = stats.get("accepted", 0)
    wl  = stats.get("waitlisted", 0)
    rej = stats.get("rejected", 0)

    lines.append(
        f"Among the {total} most similar applicants in this synthetic test dataset, "
        f"{acc} were accepted, {wl} were waitlisted, and {rej} were rejected."
    )

    if total > 0:
        pct = round(100 * acc / total)
        lines.append(
            f"That is an acceptance rate of approximately {pct}% among these similar "
            f"profiles — a description of this dataset, not a prediction of your outcome."
        )

    # Funding context for accepted applicants
    funding = stats.get("funding_dist", {})
    if acc > 0 and funding:
        fund_parts = [f"{k}: {v}" for k, v in funding.items() if k != "N/A (Rejected)"]
        if fund_parts:
            lines.append(
                "Among accepted applicants in this group, funding outcomes were: "
                + ", ".join(fund_parts) + "."
            )

    # Accepted vs rejected averages
    if acc > 0:
        lines.append(
            f"Accepted applicants in this group averaged a GPA of "
            f"{stats.get('accepted_gpa_avg', 'N/A')} with "
            f"{stats.get('accepted_research_avg', 'N/A')} research experiences."
        )

    lines.append(
        "Remember: these figures describe what happened to similar synthetic records, "
        "not what will happen to you. Admissions outcomes depend on many factors not "
        "captured in this prototype dataset."
    )
    return "\n".join(lines)


def _strengths(user: dict, stats: dict) -> str:
    lines = ["STRENGTHS", ""]

    strengths: list[str] = []
    user_gpa = float(user.get("gpa") or 0)
    acc_gpa  = stats.get("accepted_gpa_avg")
    if acc_gpa and user_gpa >= acc_gpa:
        strengths.append(
            f"Your GPA ({user_gpa}) is at or above the average GPA of accepted "
            f"applicants in the matched set ({acc_gpa})."
        )

    user_rc = int(user.get("research_experience_count", 0) or 0)
    acc_rc  = stats.get("accepted_research_avg")
    if acc_rc is not None and user_rc >= acc_rc:
        strengths.append(
            f"Your research experience ({user_rc} project(s)) matches or exceeds the "
            f"average among accepted applicants ({acc_rc})."
        )

    user_pub = PUB_LEVELS.get(str(user.get("publications", "None")), 0)
    acc_pub_dist = stats.get("accepted_pub_dist", {})
    if acc_pub_dist:
        acc_pub_mode = PUB_LEVELS.get(max(acc_pub_dist, key=acc_pub_dist.get), 0)
        if user_pub >= acc_pub_mode:
            strengths.append(
                f"Your publication level ({user.get('publications', 'None')}) is at "
                f"or above the most common level among accepted applicants."
            )

    user_ic = int(user.get("internship_count", 0) or 0)
    acc_ic  = stats.get("accepted_internship_avg")
    if acc_ic is not None and user_ic >= acc_ic:
        strengths.append(
            f"Your internship experience ({user_ic}) is comparable to or above the "
            f"average among accepted applicants ({acc_ic})."
        )

    user_gre = user.get("gre")
    acc_gre  = stats.get("accepted_gre_avg")
    if user_gre and acc_gre and float(user_gre) >= acc_gre:
        strengths.append(
            f"Your GRE score ({user_gre}) is at or above the average of accepted "
            f"applicants who reported GRE ({int(acc_gre)})."
        )

    if strengths:
        for s in strengths:
            lines.append(f"- {s}")
    else:
        lines.append(
            "Based on the matched synthetic records, no individual dimension of your "
            "profile stands out clearly above the accepted-applicant averages in this "
            "dataset. This does not mean your profile is weak — the dataset is small and "
            "synthetic, and real admissions weigh many qualitative factors not captured here."
        )

    return "\n".join(lines)


def _potential_gaps(user: dict, stats: dict) -> str:
    lines = ["POTENTIAL GAPS", ""]

    gaps: list[str] = []
    user_gpa = float(user.get("gpa") or 0)
    acc_gpa  = stats.get("accepted_gpa_avg")
    if acc_gpa and user_gpa < acc_gpa:
        diff = round(acc_gpa - user_gpa, 2)
        gaps.append(
            f"Your GPA ({user_gpa}) is about {diff} below the average of accepted "
            f"applicants in this group ({acc_gpa})."
        )

    user_rc = int(user.get("research_experience_count", 0) or 0)
    acc_rc  = stats.get("accepted_research_avg")
    if acc_rc is not None and user_rc < acc_rc:
        gaps.append(
            f"Accepted applicants averaged {acc_rc} research experiences, while you "
            f"reported {user_rc}."
        )

    user_pub = PUB_LEVELS.get(str(user.get("publications", "None")), 0)
    acc_pub_dist = stats.get("accepted_pub_dist", {})
    if acc_pub_dist:
        acc_pub_mode = PUB_LEVELS.get(max(acc_pub_dist, key=acc_pub_dist.get), 0)
        if user_pub < acc_pub_mode:
            mode_name = max(acc_pub_dist, key=acc_pub_dist.get)
            gaps.append(
                f"The most common publication level among accepted applicants was "
                f"'{mode_name}', which is above your current level "
                f"('{user.get('publications', 'None')}')."
            )

    user_ic = int(user.get("internship_count", 0) or 0)
    acc_ic  = stats.get("accepted_internship_avg")
    if acc_ic is not None and user_ic < acc_ic:
        gaps.append(
            f"Accepted applicants averaged {acc_ic} internships, while you reported "
            f"{user_ic}."
        )

    user_gre = user.get("gre")
    acc_gre  = stats.get("accepted_gre_avg")
    if acc_gre and not user_gre:
        gaps.append(
            f"You did not report a GRE score; accepted applicants in this group who did "
            f"averaged {int(acc_gre)}. (GRE is optional in many programs, but it can "
            f"strengthen an application when strong.)"
        )
    elif user_gre and acc_gre and float(user_gre) < acc_gre:
        gaps.append(
            f"Your GRE ({user_gre}) is below the average among accepted applicants who "
            f"reported GRE ({int(acc_gre)})."
        )

    if gaps:
        for g in gaps:
            lines.append(f"- {g}")
    else:
        lines.append(
            "Based on the matched data, your profile does not show major gaps relative to "
            "accepted applicants in this dataset. Focus on research alignment, your "
            "statement of purpose, and faculty fit to differentiate yourself further."
        )

    lines.append("")
    lines.append(
        "These observations come from a small synthetic dataset and may not reflect any "
        "real program's actual applicant pool."
    )
    return "\n".join(lines)


def _program_fit(stats: dict, user: dict) -> str:
    lines = ["PROGRAM FIT", ""]

    target_unis = user.get("target_universities", [])
    target_progs = user.get("target_programs", [])
    program_fit = stats.get("program_fit", [])

    if not target_unis and not target_progs:
        lines.append("No target programs specified.")
        return "\n".join(lines)

    if not program_fit:
        lines.append(
            "You specified target programs or universities, but no applicants in the "
            "matched synthetic dataset applied to a matching program or institution. "
            "This is a limitation of the small synthetic dataset, not an assessment of "
            "your fit. In a larger dataset, more matches would likely appear."
        )
        return "\n".join(lines)

    for pf in program_fit:
        outcomes = pf["outcomes"]
        outcome_str = ", ".join(f"{k}: {v}" for k, v in outcomes.items())
        lines.append(
            f"- {pf['target']}: {pf['similar_count']} similar applicant(s) in the dataset "
            f"applied to a matching program or university. Their outcomes: {outcome_str}."
        )

    lines.append("")
    lines.append(
        "These descriptions compare your profile to similar synthetic applicants who "
        "applied to the same targets. They are not labels of 'safe' or 'reach' — they "
        "simply describe what happened to comparable records in the test data."
    )
    return "\n".join(lines)


def _next_steps(user: dict, stats: dict) -> str:
    lines = ["NEXT STEPS", ""]

    steps: list[str] = []

    # Research gap?
    user_rc = int(user.get("research_experience_count", 0) or 0)
    acc_rc  = stats.get("accepted_research_avg")
    if acc_rc is not None and user_rc < acc_rc:
        steps.append(
            "Seek additional research experience, ideally a project aligned with your "
            "target field that could lead to a tangible output (poster, workshop paper, "
            "or submission)."
        )

    # Publication gap?
    user_pub = PUB_LEVELS.get(str(user.get("publications", "None")), 0)
    acc_pub_dist = stats.get("accepted_pub_dist", {})
    if acc_pub_dist:
        acc_pub_mode = PUB_LEVELS.get(max(acc_pub_dist, key=acc_pub_dist.get), 0)
        if user_pub < acc_pub_mode:
            steps.append(
                "Work toward converting an existing research project into a submission, "
                "workshop paper, or conference contribution before you apply."
            )

    # GPA gap?
    user_gpa = float(user.get("gpa") or 0)
    acc_gpa  = stats.get("accepted_gpa_avg")
    if acc_gpa and user_gpa < acc_gpa:
        steps.append(
            "Since your GPA is below the accepted-applicant average in this dataset, "
            "emphasize strong letters of recommendation and a compelling statement of "
            "purpose to provide additional context."
        )

    # Internship gap?
    user_ic = int(user.get("internship_count", 0) or 0)
    acc_ic  = stats.get("accepted_internship_avg")
    if acc_ic is not None and user_ic < acc_ic:
        steps.append(
            "Pursue a relevant internship to strengthen your applied experience and "
            "demonstrate real-world impact in your target field."
        )

    # GRE gap?
    user_gre = user.get("gre")
    acc_gre  = stats.get("accepted_gre_avg")
    if acc_gre and not user_gre:
        steps.append(
            "Consider taking the GRE if your target programs accept it and your practice "
            "scores are strong — it can add a data point to your application."
        )

    # Always: research alignment + faculty fit
    interests = user.get("research_interests", "")
    if interests and interests != "Not provided":
        steps.append(
            "Identify faculty at your target programs whose research aligns with your "
            "stated interests and reference their work in your statement of purpose."
        )
    else:
        steps.append(
            "Clarify your specific research interests and identify faculty at target "
            "programs whose work aligns with them."
        )

    # Always: SOP tailoring
    steps.append(
        "Tailor your statement of purpose to each program, connecting your experience "
        "directly to that program's faculty and research strengths."
    )

    # Trim to 4 concrete steps
    steps = steps[:4]
    for s in steps:
        lines.append(f"- {s}")

    lines.append("")
    lines.append(
        "These suggestions are derived from the patterns in the synthetic test dataset "
        "and general best practices — they are not guarantees of any outcome."
    )
    return "\n".join(lines)
