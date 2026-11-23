"""
app.py
------
GradIQ — Graduate Admissions Guidance Agent
Streamlit frontend: collects a student profile, runs similarity matching
against a synthetic dataset, computes statistics, and calls AWS Bedrock
for personalized evidence-based guidance.

⚠️  All applicant data is SYNTHETIC and for demonstration purposes only.
"""

from __future__ import annotations

import sys
import os

# Make sure sibling packages resolve regardless of working directory
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd

from services.matching import find_similar_applicants, PUB_LEVELS, TIER_LEVELS
from services.analytics import compute_statistics, format_statistics_for_display
from services.bedrock import generate_guidance, check_bedrock_connectivity
from services.local_guidance import generate_local_guidance
from utils.prompts import SYSTEM_PROMPT, build_user_prompt, format_matched_rows

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GradIQ — Graduate Admissions Guidance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

FIELDS = ["CS", "AI/ML", "Data Science", "ECE", "Robotics", "HCI", "Bioinformatics", "NLP"]
MAJORS = [
    "Computer Science", "Electrical Engineering", "Mathematics",
    "Statistics", "Physics", "Information Systems", "Data Science",
    "Biomedical Engineering", "Mechanical Engineering", "Computer Engineering",
    "Other",
]
SCHOOL_TIERS = [
    "T1 (Top-10)",
    "T2 (Top-25)",
    "T3 (Top-50)",
    "T4 (Top-100)",
    "T5 (Regional/Other)",
]
DEGREES = ["MS", "PhD"]
PUBLICATIONS = ["None", "Submitted", "Workshop/Poster", "Conference", "Journal"]
INTERNSHIP_RELEVANCE = ["Highly Relevant", "Somewhat Relevant", "Not Relevant", "N/A"]

OUTCOME_COLORS = {
    "Accepted":   "#2ecc71",
    "Waitlisted": "#f39c12",
    "Rejected":   "#e74c3c",
}

# ──────────────────────────────────────────────────────────────────────────────
# Guidance renderer  (defined early so it can be called inside the form block)
# ──────────────────────────────────────────────────────────────────────────────

def _render_guidance(text: str) -> None:
    """
    Split the Bedrock response into its named sections and render each
    with a visual header + expander-or-block.
    """
    SECTIONS = [
        "PROFILE SUMMARY",
        "SIMILAR APPLICANTS",
        "OUTCOME PATTERNS",
        "STRENGTHS",
        "POTENTIAL GAPS",
        "PROGRAM FIT",
        "NEXT STEPS",
    ]

    SECTION_ICONS = {
        "PROFILE SUMMARY":    "👤",
        "SIMILAR APPLICANTS": "🔍",
        "OUTCOME PATTERNS":   "📈",
        "STRENGTHS":          "💪",
        "POTENTIAL GAPS":     "🎯",
        "PROGRAM FIT":        "🏛️",
        "NEXT STEPS":         "🚀",
    }

    # Split text into section buckets
    buckets: dict[str, str] = {}
    current_section = "__preamble__"
    current_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip().upper()
        if stripped in SECTIONS:
            buckets[current_section] = "\n".join(current_lines).strip()
            current_section = stripped
            current_lines = []
        else:
            current_lines.append(line)

    buckets[current_section] = "\n".join(current_lines).strip()

    # Render any preamble
    if buckets.get("__preamble__"):
        st.markdown(buckets["__preamble__"])

    # Render each recognised section
    for section in SECTIONS:
        content = buckets.get(section, "").strip()
        icon = SECTION_ICONS.get(section, "•")
        label = f"{icon} {section.title()}"

        if section in ("STRENGTHS", "POTENTIAL GAPS", "NEXT STEPS"):
            with st.expander(label, expanded=True):
                if content:
                    st.markdown(content)
                else:
                    st.caption("No content returned for this section.")
        else:
            st.subheader(label)
            if content:
                st.markdown(content)
            else:
                st.caption("No content returned for this section.")
            st.markdown("")


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=64)
    st.title("GradIQ")
    st.caption("Graduate Admissions Guidance Agent")

    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "1. Enter your academic profile\n"
        "2. The system finds similar past applicants\n"
        "3. Statistics are computed from those matches\n"
        "4. AWS Bedrock explains what the data means for you"
    )

    st.markdown("---")
    st.warning(
        "⚠️ **Synthetic data only.**\n\n"
        "All applicant records in this dataset are fake and generated "
        "for demonstration purposes. Results are not real admissions predictions."
    )

    st.markdown("---")
    st.markdown("**AWS Bedrock**")
    if st.button("Check AWS connectivity", key="aws_check"):
        with st.spinner("Checking…"):
            ok, msg = check_bedrock_connectivity()
        if ok:
            st.success(msg)
        else:
            st.error(msg)

    st.markdown("---")
    top_n = st.slider(
        "Similar applicants to retrieve",
        min_value=3, max_value=15, value=8, step=1,
        help="How many historical records to match against your profile.",
    )

# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<h1 style='text-align:center;'>🎓 GradIQ</h1>"
    "<p style='text-align:center; color:#888; font-size:1.1rem;'>"
    "Evidence-backed graduate admissions guidance — powered by your data, explained by AI</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Profile Input
# ──────────────────────────────────────────────────────────────────────────────

st.header("① Your Profile")
st.caption(
    "Fill in as much as you know. Fields marked *(optional)* are used as context "
    "for the AI but do not affect the similarity matching score."
)

with st.form("profile_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Academics")
        gpa = st.number_input(
            "Undergraduate GPA",
            min_value=0.0, max_value=4.0, value=3.5, step=0.01, format="%.2f",
        )
        undergraduate_major = st.selectbox("Undergraduate Major", MAJORS)
        undergraduate_school_tier = st.selectbox(
            "University Tier",
            SCHOOL_TIERS,
            index=2,
            help="Approximate prestige tier of your undergraduate institution.",
        )
        degree = st.selectbox("Intended Degree", DEGREES)
        field = st.selectbox("Intended Field / Specialization", FIELDS)

    with col2:
        st.subheader("Research & Publications")
        research_experience_count = st.number_input(
            "Number of Research Experiences",
            min_value=0, max_value=10, value=1, step=1,
        )
        research_months = st.number_input(
            "Total Research Duration (months)",
            min_value=0, max_value=120, value=6, step=1,
        )
        publications = st.selectbox(
            "Best Publication Level",
            PUBLICATIONS,
            help="Select the highest level of publication you have.",
        )
        research_interests = st.text_area(
            "Research Interests *(optional)*",
            placeholder="e.g. Large language models, reinforcement learning…",
            height=100,
        )

    with col3:
        st.subheader("Experience & Test Scores")
        internship_count = st.number_input(
            "Number of Internships",
            min_value=0, max_value=10, value=1, step=1,
        )
        internship_relevance = st.selectbox(
            "Internship Relevance *(optional)*",
            INTERNSHIP_RELEVANCE,
        )
        work_experience = st.text_input(
            "Work Experience *(optional)*",
            placeholder="e.g. 2 years as software engineer",
        )
        gre_input = st.text_input(
            "GRE Score *(optional)*",
            placeholder="e.g. 325",
            help="Total GRE score (Verbal + Quantitative). Leave blank if not taken.",
        )

    st.markdown("---")
    st.subheader("Target Programs *(optional)*")
    col4, col5 = st.columns(2)
    with col4:
        target_universities_input = st.text_input(
            "Target Universities",
            placeholder="e.g. MIT, Stanford, CMU",
            help="Comma-separated list of universities you are considering.",
        )
    with col5:
        target_programs_input = st.text_input(
            "Target Programs",
            placeholder="e.g. MS Computer Science, PhD Machine Learning",
            help="Comma-separated list of programs you are considering.",
        )

    st.markdown("")
    submitted = st.form_submit_button(
        "🔍  Analyze My Profile",
        use_container_width=True,
        type="primary",
    )

# ──────────────────────────────────────────────────────────────────────────────
# Parse & validate inputs
# ──────────────────────────────────────────────────────────────────────────────

if submitted:
    # Parse GRE
    gre_value = None
    if gre_input.strip():
        try:
            gre_value = int(gre_input.strip())
            if not (260 <= gre_value <= 340):
                st.error("GRE score must be between 260 and 340. Please correct it.")
                st.stop()
        except ValueError:
            st.error("GRE score must be a number (e.g. 325). Please correct it.")
            st.stop()

    # Parse target lists
    target_universities = [
        u.strip() for u in target_universities_input.split(",") if u.strip()
    ]
    target_programs = [
        p.strip() for p in target_programs_input.split(",") if p.strip()
    ]

    # Build the canonical profile dict used throughout the pipeline
    user_profile: dict = {
        "gpa":                       gpa,
        "undergraduate_major":       undergraduate_major,
        "undergraduate_school_tier": undergraduate_school_tier,
        "degree":                    degree,
        "field":                     field,
        "research_experience_count": research_experience_count,
        "research_months":           research_months,
        "publications":              publications,
        "internship_count":          internship_count,
        "internship_relevance":      internship_relevance,
        "work_experience":           work_experience or "None",
        "gre":                       gre_value,
        "research_interests":        research_interests or "Not provided",
        "target_universities":       target_universities,
        "target_programs":           target_programs,
    }

    # ── Run matching ───────────────────────────────────────────────────────
    with st.spinner("Finding similar applicants…"):
        matched_df = find_similar_applicants(user_profile, top_n=top_n)

    # ── Compute statistics ─────────────────────────────────────────────────
    stats = compute_statistics(matched_df, user_profile)
    stats_text = format_statistics_for_display(stats)

    # ──────────────────────────────────────────────────────────────────────
    # SECTION 2 — Data Results
    # ──────────────────────────────────────────────────────────────────────

    st.markdown("---")
    st.header("② Data Results")
    st.caption(
        "These figures come directly from the matched synthetic records — "
        "no AI inference involved."
    )

    # Outcome metric cards
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    with metric_col1:
        st.metric("Similar Applicants Found", stats["total"])
    with metric_col2:
        st.metric("✅ Accepted", stats["accepted"])
    with metric_col3:
        st.metric("⏳ Waitlisted", stats["waitlisted"])
    with metric_col4:
        st.metric("❌ Rejected", stats["rejected"])

    # Framing note
    st.info(
        f"Among the **{stats['total']} most similar profiles** in this synthetic test dataset, "
        f"**{stats['accepted']} were accepted**, {stats['waitlisted']} were waitlisted, "
        f"and {stats['rejected']} were rejected. "
        "This is a data summary — not a prediction of your outcome."
    )

    # Stats expander
    with st.expander("📊 Detailed Statistics", expanded=False):
        scol1, scol2 = st.columns(2)
        with scol1:
            st.markdown("**Overall Matched Group**")
            st.markdown(f"- Average GPA: **{stats['overall_gpa_avg']}**")
            st.markdown(f"- GPA range: {stats['gpa_range']}")
            st.markdown(f"- Avg research experiences: {stats['research_avg']}")
            st.markdown(f"- Avg internships: {stats['internship_avg']}")
            if stats.get("gre_avg"):
                st.markdown(f"- Avg GRE (reported): {int(stats['gre_avg'])}")
            if stats.get("pub_dist"):
                st.markdown("**Publication distribution:**")
                for pub, cnt in stats["pub_dist"].items():
                    st.markdown(f"  - {pub}: {cnt}")

        with scol2:
            if stats["accepted"] > 0:
                st.markdown("**Accepted Sub-group**")
                st.markdown(f"- Average GPA: {stats['accepted_gpa_avg']}")
                st.markdown(f"- GPA range: {stats['accepted_gpa_range']}")
                st.markdown(f"- Avg research experiences: {stats['accepted_research_avg']}")
                st.markdown(f"- Avg internships: {stats['accepted_internship_avg']}")
                if stats.get("accepted_gre_avg"):
                    st.markdown(f"- Avg GRE: {int(stats['accepted_gre_avg'])}")

            if stats.get("differentiators"):
                st.markdown("**Key differentiators (accepted vs rejected):**")
                for d in stats["differentiators"]:
                    st.markdown(f"- {d}")

        if stats.get("program_fit"):
            st.markdown("**Target Program Fit:**")
            for pf in stats["program_fit"]:
                outcome_str = ", ".join(f"{k}: {v}" for k, v in pf["outcomes"].items())
                st.markdown(
                    f"- **{pf['target']}** — {pf['similar_count']} similar applicant(s) → {outcome_str}"
                )

    # Matched applicants table
    st.subheader("Most Similar Applicants")
    st.caption("All records below are SYNTHETIC and generated for demonstration only.")

    display_df = matched_df[[
        "applicant_id", "gpa", "undergraduate_school_tier",
        "degree_applied_for", "field",
        "research_experience_count", "publications",
        "internship_count", "gre",
        "university_applied_to", "program_name",
        "admission_result", "similarity_score",
    ]].copy()

    display_df["gre"] = display_df["gre"].apply(
        lambda x: str(int(x)) if pd.notna(x) else "N/A"
    )
    display_df.columns = [
        "ID", "GPA", "School Tier", "Degree", "Field",
        "Research", "Publications", "Internships", "GRE",
        "University", "Program", "Result", "Similarity",
    ]
    display_df["Similarity"] = display_df["Similarity"].apply(lambda x: f"{x:.2%}")

    # Color-code the Result column
    def color_result(val):
        color = OUTCOME_COLORS.get(val, "#888888")
        return f"color: {color}; font-weight: bold;"

    styled = display_df.style.map(color_result, subset=["Result"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────────────────────
    # SECTION 3 — AI Guidance
    # ──────────────────────────────────────────────────────────────────────

    st.markdown("---")
    st.header("③ AI Guidance")
    st.caption(
        "Guidance is generated from AWS Bedrock (Claude) when configured, "
        "or from a built-in data-driven generator otherwise. Either way it is "
        "grounded in the matched records shown above — not invented from general knowledge."
    )

    with st.spinner("Generating guidance…"):
        matched_text = format_matched_rows(matched_df)
        user_prompt  = build_user_prompt(user_profile, matched_text, stats_text)
        guidance     = generate_guidance(SYSTEM_PROMPT, user_prompt)

    # Check for error responses from bedrock.py
    is_error = any(
        guidance.startswith(prefix)
        for prefix in ["AWS Access Denied", "AWS ClientError", "AWS connection",
                       "Bedrock Validation", "AWS Bedrock is throttling",
                       "Unexpected error", "No response"]
    )

    if is_error:
        # Bedrock unavailable — fall back to the local, data-driven generator
        # so the prototype stays fully functional without AWS credentials.
        st.info(
            "AWS Bedrock is not configured or unreachable, so this guidance was generated "
            "locally from the matched statistics. Configure AWS credentials to get the "
            "richer LLM-written version. See README.md for setup."
        )
        guidance = generate_local_guidance(user_profile, matched_df, stats)
        _render_guidance(guidance)
    else:
        st.success("Guidance generated by AWS Bedrock (Claude).")
        _render_guidance(guidance)

    # Disclaimer footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#888; font-size:0.85rem;'>"
        "⚠️ GradIQ is a prototype using <strong>synthetic data only</strong>. "
        "No real applicant records are included. "
        "Results are not admissions predictions or guarantees."
        "</p>",
        unsafe_allow_html=True,
    )

