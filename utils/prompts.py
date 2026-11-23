"""
prompts.py
----------
Stores all prompt templates used when calling AWS Bedrock.

The system prompt enforces evidence-only reasoning.
The user prompt injects the student's profile, matched applicants, and statistics.
"""

from __future__ import annotations
from typing import Any
import json

# ──────────────────────────────────────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are GradIQ, an academic admissions guidance assistant.

IMPORTANT RULES — follow these strictly:
1. You ONLY make claims that are directly supported by the data provided in this prompt.
   Do NOT use general knowledge about universities, programs, or admissions statistics
   unless it directly matches something in the provided data.
2. You NEVER guarantee or predict a student's admission outcome.
3. You NEVER say a program is "safe," "guaranteed," "impossible," or a "reach" in absolute terms.
   Use evidence-based descriptive language instead (e.g., "Your profile is similar to several
   applicants in the dataset who applied to this program.").
4. When quoting numbers, use only figures calculated from the provided statistics.
5. Always clarify that the dataset is SYNTHETIC and used only for demonstration purposes.
6. Be encouraging but honest. Focus on actionable guidance grounded in the evidence.
7. Structure your response using EXACTLY these section headers (in ALL CAPS with a blank line after each):

PROFILE SUMMARY

SIMILAR APPLICANTS

OUTCOME PATTERNS

STRENGTHS

POTENTIAL GAPS

PROGRAM FIT

NEXT STEPS

If the user did not provide target programs, write "No target programs specified." under PROGRAM FIT.
Keep each section focused and concise. Use plain text — no markdown bullet symbols, no asterisks.
"""

# ──────────────────────────────────────────────────────────────────────────────
# User prompt builder
# ──────────────────────────────────────────────────────────────────────────────

def build_user_prompt(
    user_profile: dict[str, Any],
    matched_rows_text: str,
    statistics_text: str,
) -> str:
    """
    Construct the full user-turn message to send to Bedrock.

    Parameters
    ----------
    user_profile      : dict of user-entered fields
    matched_rows_text : formatted string of the top-N matched applicant rows
    statistics_text   : formatted string of computed statistics
    """

    # ── Serialize user profile cleanly ────────────────────────────────────
    profile_lines = [
        f"  GPA:                          {user_profile.get('gpa', 'Not provided')}",
        f"  Undergraduate Major:          {user_profile.get('undergraduate_major', 'Not provided')}",
        f"  Undergraduate University Tier:{user_profile.get('undergraduate_school_tier', 'Not provided')}",
        f"  Intended Degree:              {user_profile.get('degree', 'Not provided')}",
        f"  Intended Field/Specialization:{user_profile.get('field', 'Not provided')}",
        f"  Research Experiences:         {user_profile.get('research_experience_count', 0)}",
        f"  Research Duration (months):   {user_profile.get('research_months', 0)}",
        f"  Publications:                 {user_profile.get('publications', 'None')}",
        f"  Internships:                  {user_profile.get('internship_count', 0)}",
        f"  Internship Relevance:         {user_profile.get('internship_relevance', 'N/A')}",
        f"  Work Experience:              {user_profile.get('work_experience', 'None')}",
        f"  GRE Score:                    {user_profile.get('gre', 'Not provided')}",
        f"  Research Interests:           {user_profile.get('research_interests', 'Not provided')}",
        f"  Target Universities:          {', '.join(user_profile.get('target_universities', [])) or 'Not specified'}",
        f"  Target Programs:              {', '.join(user_profile.get('target_programs', [])) or 'Not specified'}",
    ]
    profile_text = "\n".join(profile_lines)

    prompt = f"""Here is the student's profile:

{profile_text}

---

RETRIEVED SIMILAR APPLICANTS FROM THE SYNTHETIC DATASET
(These are the {len(matched_rows_text.splitlines())} most similar historical records found. All data is SYNTHETIC.)

{matched_rows_text}

---

COMPUTED STATISTICS FROM MATCHED APPLICANTS

{statistics_text}

---

Please provide guidance using ONLY the data above. Follow the section structure defined in your
system instructions. Remind the student that this dataset is synthetic and for demonstration only.
Do not fabricate any statistics or outcomes beyond what is shown above.
"""
    return prompt


# ──────────────────────────────────────────────────────────────────────────────
# Matched applicants table formatter
# ──────────────────────────────────────────────────────────────────────────────

def format_matched_rows(matched_df) -> str:
    """
    Convert the matched applicants DataFrame to a compact text table
    suitable for inclusion in the LLM prompt.
    """
    import pandas as pd

    display_cols = [
        "applicant_id", "gpa", "undergraduate_school_tier",
        "degree_applied_for", "field",
        "research_experience_count", "research_months",
        "publications", "internship_count",
        "gre", "university_applied_to", "program_name",
        "admission_result", "funding_result",
        "similarity_score",
    ]
    # Only keep columns that actually exist
    cols = [c for c in display_cols if c in matched_df.columns]
    subset = matched_df[cols].copy()

    # Make GRE column clean
    subset["gre"] = subset["gre"].apply(
        lambda x: str(int(x)) if pd.notna(x) and x != "" else "N/A"
    )

    lines = []
    for _, row in subset.iterrows():
        row_parts = [f"{col}: {row[col]}" for col in cols]
        lines.append(" | ".join(row_parts))

    return "\n".join(lines)
