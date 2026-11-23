"""
Synthetic graduate admissions dataset generator.
Run once to produce applicants.csv — all data is FAKE and for prototype use only.
"""

import csv
import random

random.seed(42)

FIELDS = ["CS", "AI/ML", "Data Science", "ECE", "Robotics", "HCI", "Bioinformatics", "NLP"]

MAJORS = [
    "Computer Science", "Electrical Engineering", "Mathematics",
    "Statistics", "Physics", "Information Systems", "Data Science",
    "Biomedical Engineering", "Mechanical Engineering", "Computer Engineering",
]

SCHOOL_TIERS = ["T1 (Top-10)", "T2 (Top-25)", "T3 (Top-50)", "T4 (Top-100)", "T5 (Regional/Other)"]

DEGREES = ["MS", "PhD"]

PUBLICATIONS = ["None", "Submitted", "Workshop/Poster", "Conference", "Journal"]

UNIVERSITIES = [
    "MIT", "Stanford", "Carnegie Mellon", "UC Berkeley", "Caltech",
    "University of Washington", "Cornell", "Georgia Tech", "UIUC",
    "University of Michigan", "UCLA", "Columbia", "Princeton",
    "UT Austin", "USC", "NYU", "Purdue", "Ohio State", "ASU", "UCSD",
]

PROGRAMS = {
    "CS":           ["MS Computer Science", "PhD Computer Science"],
    "AI/ML":        ["MS Artificial Intelligence", "PhD Machine Learning", "MS Machine Learning"],
    "Data Science": ["MS Data Science", "MS Statistics", "PhD Statistics"],
    "ECE":          ["MS Electrical Engineering", "PhD Electrical Engineering"],
    "Robotics":     ["MS Robotics", "PhD Robotics"],
    "HCI":          ["MS Human-Computer Interaction", "PhD HCI"],
    "Bioinformatics":["MS Bioinformatics", "PhD Bioinformatics"],
    "NLP":          ["MS Computational Linguistics", "PhD NLP"],
}

FUNDING = ["Full Funding", "Partial Funding", "No Funding", "N/A (Rejected)"]

YEARS = [2020, 2021, 2022, 2023, 2024]


def pub_index(pub: str) -> int:
    return PUBLICATIONS.index(pub)


def tier_index(tier: str) -> int:
    return SCHOOL_TIERS.index(tier)


def admission_outcome(gpa, tier, degree, pub, research_count, research_months, internships, gre):
    """
    Heuristic rules that make outcomes correlated with profile strength
    so the dataset is useful for demonstrating the matching system.
    """
    score = 0

    # GPA
    if gpa >= 3.8:
        score += 30
    elif gpa >= 3.5:
        score += 20
    elif gpa >= 3.2:
        score += 10
    else:
        score += 0

    # School tier
    score += max(0, (4 - tier_index(tier))) * 5   # T1 → +20, T5 → 0

    # Publications
    score += pub_index(pub) * 8   # Journal → +32

    # Research
    score += min(research_count * 5, 20)
    score += min(research_months // 6, 5) * 3

    # Internships
    score += min(internships * 4, 12)

    # GRE (optional)
    if gre:
        if gre >= 330:
            score += 10
        elif gre >= 320:
            score += 6
        elif gre >= 310:
            score += 3

    # PhD applicants face higher bar
    if degree == "PhD":
        threshold_accept = 75
        threshold_waitlist = 60
    else:
        threshold_accept = 60
        threshold_waitlist = 45

    # Add noise so outcomes aren't perfectly deterministic
    noise = random.randint(-10, 10)
    final = score + noise

    if final >= threshold_accept:
        return "Accepted"
    elif final >= threshold_waitlist:
        return "Waitlisted"
    else:
        return "Rejected"


rows = []
for i in range(1, 86):
    degree = random.choice(DEGREES)
    field  = random.choice(FIELDS)
    major  = random.choice(MAJORS)
    tier   = random.choices(SCHOOL_TIERS, weights=[10, 20, 30, 25, 15])[0]

    gpa = round(random.uniform(2.8, 4.0), 2)

    research_count  = random.choices([0, 1, 2, 3, 4], weights=[10, 25, 35, 20, 10])[0]
    research_months = research_count * random.randint(3, 12) if research_count > 0 else 0

    pub_weights = [30, 20, 20, 20, 10] if research_count >= 2 else [50, 20, 15, 10, 5]
    pub = random.choices(PUBLICATIONS, weights=pub_weights)[0]

    internships = random.choices([0, 1, 2, 3], weights=[20, 40, 30, 10])[0]
    relevant_intern = random.choice(["Yes", "No", "N/A"]) if internships > 0 else "N/A"

    has_gre = random.random() < 0.55
    gre = random.randint(295, 340) if has_gre else None

    university = random.choice(UNIVERSITIES)
    program    = random.choice(PROGRAMS[field])

    result  = admission_outcome(gpa, tier, degree, pub, research_count, research_months, internships, gre)
    funding = random.choice(["Full Funding", "Partial Funding"]) if result == "Accepted" else \
              ("Partial Funding" if result == "Waitlisted" else "N/A (Rejected)")

    year = random.choice(YEARS)

    rows.append({
        "applicant_id":             f"APP{i:04d}",
        "gpa":                      gpa,
        "undergraduate_major":      major,
        "undergraduate_school_tier": tier,
        "degree_applied_for":       degree,
        "field":                    field,
        "research_experience_count": research_count,
        "research_months":          research_months,
        "publications":             pub,
        "internship_count":         internships,
        "relevant_internship":      relevant_intern,
        "gre":                      gre if gre else "",
        "university_applied_to":    university,
        "program_name":             program,
        "admission_result":         result,
        "funding_result":           funding,
        "year":                     year,
    })

fieldnames = list(rows[0].keys())
with open("applicants.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Generated {len(rows)} synthetic applicant records → applicants.csv")

# Quick sanity check
outcomes = [r["admission_result"] for r in rows]
print(f"  Accepted:   {outcomes.count('Accepted')}")
print(f"  Waitlisted: {outcomes.count('Waitlisted')}")
print(f"  Rejected:   {outcomes.count('Rejected')}")
