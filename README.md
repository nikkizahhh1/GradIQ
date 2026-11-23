# GradIQ — Graduate Admissions Guidance Agent

> **⚠️ All applicant data in this project is SYNTHETIC and generated solely for demonstration purposes.
> No real student records are included. Results are not admissions predictions or guarantees.**

GradIQ is a prototype web application that gives graduate school applicants
evidence-backed guidance by comparing their profile against a structured dataset of
past (synthetic) applicants. The key idea: the LLM explains retrieved evidence rather
than inventing admissions statistics from general knowledge.

The app runs **with or without AWS**. When AWS Bedrock is configured, guidance is
written by Claude. When it isn't, the app falls back to a built-in, data-driven
generator that produces the same guidance structure from the computed statistics — so
the prototype is fully demonstrable with zero cloud setup.

---

## Architecture

```
User
 └─► Streamlit UI (app.py)
      ├─► services/matching.py        — weighted similarity scoring
      ├─► services/analytics.py       — statistics from matched records
      ├─► utils/prompts.py            — prompt construction
      ├─► services/bedrock.py          — AWS Bedrock (Claude) response
      └─► services/local_guidance.py  — built-in fallback guidance generator
           └─► Streamlit UI           — structured guidance display
```

Guidance engine selection is automatic:
- **AWS Bedrock configured** → richer, LLM-written guidance
- **AWS Bedrock unavailable** → local, deterministic guidance derived from the same
  computed statistics (no network, no credentials, no cost)

Both paths produce the identical 7-section structure.

---

## Project Structure

```
GradIQ/
├── app.py                       # Streamlit application (entry point)
├── requirements.txt
├── README.md
├── data/
│   ├── applicants.csv           # Synthetic dataset (85 records)
│   └── generate_data.py         # Script used to generate the dataset
├── services/
│   ├── __init__.py
│   ├── matching.py              # Similarity scoring logic
│   ├── analytics.py             # Statistics computation
│   ├── bedrock.py               # AWS Bedrock integration
│   └── local_guidance.py        # Built-in fallback guidance generator
└── utils/
    ├── __init__.py
    └── prompts.py               # Prompt templates
```

---

## Prerequisites

- **Python 3.9+** (tested on 3.9; the `map` Styler API used requires pandas 1.13+/2.x)
- **AWS is optional.** If you want the LLM-written guidance, you need an AWS account
  with Bedrock access and the `anthropic.claude-3-5-sonnet-20241022-v2:0` model enabled
  (or set `GRADIQ_BEDROCK_MODEL` to another supported model). Without AWS, the app
  uses the built-in local guidance generator.

---

## Installation

```bash
# Clone or download the project
cd GradIQ

# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the App

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` in your browser.

### Without AWS (zero setup)

Just run the command above. Fill in the profile form, click **Analyze My Profile**,
and you'll see all three sections:

1. **Profile Input** — the form
2. **Data Results** — matched-applicant counts, statistics, and a similarity table
3. **AI Guidance** — generated locally from the computed statistics, with a banner
   explaining that AWS Bedrock is not configured

The local guidance is dynamic: it compares your GPA, research, publications,
internships, and GRE against the averages of the matched accepted-applicant subgroup
and reports genuine, data-grounded strengths and gaps.

### With AWS Bedrock

Configure credentials (see below), run the app, and Section 3 automatically switches
to LLM-written guidance from Claude. A confirmation banner indicates the source.

---

## AWS Credentials Setup (optional)

GradIQ calls AWS Bedrock using `boto3`. Choose one of the following methods.

### Option 1 — AWS CLI (recommended for local development)

```bash
pip install awscli
aws configure
# Enter your AWS Access Key ID, Secret Access Key, region (e.g. us-east-1), and output format
```

### Option 2 — Environment variables

```bash
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key
export AWS_DEFAULT_REGION=us-east-1
```

### Option 3 — IAM role (for EC2 / ECS / Lambda deployments)

Attach an IAM role with the `AmazonBedrockFullAccess` policy (or a scoped-down version)
to your compute resource. No additional credential configuration is needed.

### Required IAM Permissions

At minimum your IAM user or role needs:

```json
{
  "Effect": "Allow",
  "Action": [
    "bedrock:InvokeModel",
    "bedrock:InvokeModelWithResponseStream",
    "bedrock:ListFoundationModels"
  ],
  "Resource": "*"
}
```

### Enable the Model in Bedrock

1. Open the [AWS Bedrock console](https://console.aws.amazon.com/bedrock/)
2. Navigate to **Model access**
3. Request access to **Anthropic Claude 3.5 Sonnet** (or your preferred model)
4. Wait for access to be granted (usually instant for Anthropic models)

### Changing the Bedrock Model

The default model is `anthropic.claude-3-5-sonnet-20241022-v2:0`.
To use a different model, set the environment variable before running:

```bash
export GRADIQ_BEDROCK_MODEL=anthropic.claude-3-haiku-20240307-v1:0
streamlit run app.py
```

Any model available in your account via the Bedrock Converse API is supported.

---

## Regenerating the Synthetic Dataset

The dataset was produced by `data/generate_data.py` with a fixed random seed.
To regenerate it:

```bash
cd data
python3 generate_data.py
```

This overwrites `applicants.csv` with a fresh set of 85 synthetic records.

---

## How the Similarity Scoring Works

Each applicant in the dataset is scored against the user's profile using a weighted
sum across seven dimensions:

| Dimension                | Weight |
|--------------------------|--------|
| GPA similarity           | 0.25   |
| Degree type match        | 0.15   |
| Field match              | 0.20   |
| Research experience count| 0.15   |
| Publication level        | 0.10   |
| Internship count         | 0.08   |
| GRE score (if provided)  | 0.07   |

The top-N (default: 8, adjustable in the sidebar) most similar applicants are returned.

---

## Important Disclaimers

- **Synthetic data only.** The `applicants.csv` dataset contains entirely fake records.
  No real student names, GPAs, or outcomes are included.
- **Not a prediction tool.** GradIQ never predicts whether a specific student will be
  admitted. It describes patterns observed in the matched synthetic records.
- **Not professional admissions advice.** Consult a qualified admissions counselor
  for real guidance.
- **AWS costs.** Calling AWS Bedrock incurs usage charges on your AWS account.
  See [Bedrock pricing](https://aws.amazon.com/bedrock/pricing/) for details.

---

## Current State

The prototype is feature-complete for its MVP scope:

- ✅ Streamlit web app with a three-section layout (Profile Input, Data Results, AI Guidance)
- ✅ Synthetic dataset of 85 applicant records with realistic outcome correlations
- ✅ Weighted similarity matching across 7 dimensions, returning the top similar applicants
- ✅ Statistics computed directly from matched records (counts, averages, differentiators)
- ✅ Guidance in the required 7-section format, generated two ways:
  - AWS Bedrock (Claude) when credentials are configured
  - Built-in local generator as an automatic fallback when AWS is unavailable
- ✅ Explicit "not a prediction" framing throughout the UI and the guidance text
- ✅ Verified end-to-end via Streamlit's headless `AppTest` runner (no exceptions on form
  submit; all sections render; dynamic strengths/gaps confirmed across profile types)

What is deliberately out of scope for the first version (per the design brief):
no user accounts, no authentication, no large/real databases, no vector databases, no
web scraping, no live university data, no model fine-tuning, and no multi-agent systems.

---

## Roadmap & Future Expansion

The differentiator of this system is the **admissions dataset**, not the LLM. The LLM
is a commodity interface layer; the proprietary applicant-outcome data is the long-term
product. The roadmap below is organized around growing that data asset — from synthetic,
to self-reported, to institutional — and the capabilities that become possible as it grows.

### Stage 1 — Self-reported applicant outcomes (near-term)

Let users voluntarily contribute their own structured application profiles and outcomes
(anonymous, consented). Each submission would mirror the existing `applicants.csv`
schema: GPA, major, school tier, target degree/field, research, publications,
internships, GRE, programs applied to, and results.

- **Submission flow** in the UI with explicit consent and an anonymized identifier
- **Storage** in SQLite (prototype) → DynamoDB or S3 (production)
- **Moderation / validation** to reduce low-quality or fabricated entries
- The dataset becomes more useful as more real outcomes accumulate — a classic
  data-network effect

### Stage 2 — University & institutional data partnerships (medium-term)

Augment or replace self-reported data with data sourced from institutions:

- **Anonymized admissions outcome data** shared by participating programs, where
  permitted by policy (de-identified, aggregate-friendly)
- **Published program statistics** (admitted-student GPA ranges, funding rates,
  cohort sizes) sourced from public university reports
- **Faculty research profiles** scraped or imported (with permission) to power
  research-interest alignment
- **Standardized data-sharing agreements** so the platform is a trusted conduit,
  not a scraper

This is the most valuable but also the hardest stage — it depends on institutional
trust and legal/privacy alignment. It is the stage that would make the product
genuinely differentiated rather than a demo.

### Stage 3 — Richer retrieval and personalization (as the dataset grows)

With more data, the retrieval and matching can mature beyond a single weighted score:

- **Per-program similarity** — match within a specific target program instead of the
  whole dataset, so guidance is calibrated to that program's actual applicant pool
- **Outcome-conditioned retrieval** — surface what specifically differentiated
  accepted vs. rejected applicants *for the user's exact profile cluster*
- **Time-aware trends** — recognize that admissions competitiveness shifts year over year
- **Confidence-aware framing** — larger matched sets allow narrower, better-calibrated
  descriptive statements (still never phrased as a personal probability)

### Stage 4 — Productization & scale

- Persistent backend (DynamoDB / S3) replacing the local CSV
- User accounts with optional save-history (consented only)
- Deploy to AWS (Elastic Beanstalk / ECS / App Runner) or Streamlit Community Cloud
- Faculty / research-interest matching as a dedicated feature
- Simple outcome visualizations (bar / pie via Altair or Plotly)
- Optional tiered access (free guidance, richer analytics for contributed data)

### Stage 5 — Guardrails as the stakes rise

As the data becomes real and the audience grows, the "not a prediction" discipline
matters more, not less:

- Keep the framing descriptive ("among similar profiles, X were accepted"), never
  predictive ("you have a Y% chance")
- Never label programs as guaranteed, safe, reach, or impossible
- Show the evidence (the matched records) alongside the guidance so users can audit it
- Make the synthetic-vs-real provenance of every record transparent in the UI

### Data provenance, privacy & consent

Any move to real data carries real responsibility. Principles for all stages:

- **Consent first.** Self-reported contributions are explicit, opt-in, and revocable.
- **Anonymization.** No names, emails, or directly identifying details are stored.
  PII is stripped or hashed before storage.
- **Provenance transparency.** The UI distinguishes synthetic, self-reported, and
  institution-sourced records so users know what backs a given claim.
- **Right to deletion.** Contributors can remove their own submitted records.
- **Compliance.** Align with applicable data-protection regulations (e.g. FERPA in the
  US, GDPR where relevant) before handling any real applicant data.

---

## License & Attribution

This prototype is provided for educational and demonstration purposes. All applicant
data is synthetic. AWS Bedrock usage is governed by your own AWS account terms.
