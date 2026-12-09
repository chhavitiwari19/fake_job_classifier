import math
import re
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Custom Dark Emerald / Obsidian Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VeriHire Sentinel | Fraud Intelligence Suite",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* Dark Obsidian & Emerald Theme */
        .stApp {
            background-color: #0b1120;
            color: #f1f5f9;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        [data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #1e293b;
        }
        /* Top Banner Card */
        .hero-header {
            background: linear-gradient(135deg, #064e3b 0%, #0f172a 55%, #115e59 100%);
            padding: 1.75rem 2rem;
            border-radius: 14px;
            border: 1px solid #10b98144;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ecfdf5;
        }
        .hero-header p {
            margin: 0.45rem 0 0 0;
            font-size: 0.95rem;
            color: #a7f3d0;
        }
        /* Section Titles */
        .section-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #ecfdf5;
            border-bottom: 1px solid #1e293b;
            padding-bottom: 0.55rem;
            margin-bottom: 1rem;
        }
        /* Result Callouts */
        .risk-box-high {
            background: linear-gradient(135deg, #450a0a 0%, #1f1218 100%);
            border: 1px solid #ef444466;
            border-left: 6px solid #ef4444;
            border-radius: 10px;
            padding: 1.4rem;
            color: #fecaca;
        }
        .risk-box-low {
            background: linear-gradient(135deg, #052e16 0%, #0f1f1c 100%);
            border: 1px solid #10b98166;
            border-left: 6px solid #10b981;
            border-radius: 10px;
            padding: 1.4rem;
            color: #bbf7d0;
        }
        /* Factor Cards on Report Page */
        .factor-card {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Constants & Lexicons
# ---------------------------------------------------------------------------
MODEL_PATH = Path("fake_job_detector.pkl")

MONEY_KEYWORDS = {
    "earn", "income", "cash", "bonus", "salary", "fee", "deposit",
    "refundable", "usd", "inr", "eur", "gbp", "cad", "aud", "sgd", "aed",
    "payment", "payments", "incentives", "passive", "unlimited", "weekly", "daily",
}

URGENCY_KEYWORDS = {
    "urgent", "uregnt", "immediate", "immediately", "instant", "today",
    "limited", "fast", "quick", "hurry", "now", "asap", "guaranteed",
}

HIGH_RISK_PLATFORMS = {
    "WhatsApp Group", "Telegram Channel", "Facebook Group", "Instagram", "Unknown Classifieds"
}


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "active_view" not in st.session_state:
    st.session_state.active_view = "input"
if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------------------------------------------------------------------
# Model & Feature Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifact(path: Path) -> dict:
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "model" in artifact:
        return artifact
    return {"model": artifact, "threshold": 0.5}


def extract_text_features(text: str) -> dict:
    clean_text = text.strip()
    words = re.findall(r"\b\w+\b", clean_text)
    word_count = len(words)

    alpha_chars = [c for c in clean_text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    uppercase_ratio = (len(upper_chars) / len(alpha_chars)) if alpha_chars else 0.0

    exclamation_count = clean_text.count("!")
    lower_words = [w.lower() for w in words]
    money_keyword_count = sum(1 for w in lower_words if w in MONEY_KEYWORDS)
    urgency_score = sum(1 for w in lower_words if w in URGENCY_KEYWORDS)

    return {
        "description_word_count": word_count,
        "uppercase_ratio": round(uppercase_ratio, 4),
        "exclamation_count": exclamation_count,
        "money_keyword_count": money_keyword_count,
        "urgency_score": urgency_score,
    }


def render_section_header(step_num: str, title: str, subtitle: str = "") -> None:
    sub_html = f"<div style='font-size:0.84rem;color:#94a3b8;margin-top:2px;'>{subtitle}</div>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-title">
            <span style="color:#10b981;font-weight:700;">{step_num}</span> &nbsp;|&nbsp; {title}
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_explanations(model, raw_inputs: dict, payload_df: pd.DataFrame, base_prob: float) -> dict:
    """
    Computes model-driven sensitivity impacts by perturbing individual signals toward a
    neutral/legitimate baseline and measuring the resulting change in fraud probability,
    combined with domain-specific forensic explanations.
    """
    neutral_defaults = {
        "asks_for_upfront_payment": (0, "Requests upfront/registration payment from candidates"),
        "requests_bank_or_id_details": (0, "Requests sensitive banking, ID, or OTP credentials"),
        "contact_via_chat_app_only": (0, "Restricts recruiter communication strictly to chat apps"),
        "free_email_domain": (0, "Recruiter operates from a free consumer email domain"),
        "interview_mode": ("Video", f"Interview conducted via '{raw_inputs['interview_mode']}'"),
        "posting_platform": ("LinkedIn", f"Sourced from '{raw_inputs['posting_platform']}'"),
        "has_company_logo": (1, "Missing official employer logo"),
        "has_company_profile": (1, "Missing verified employer profile"),
        "company_website_present": (1, "No corporate website linked"),
        "company_linkedin_present": (1, "No active corporate LinkedIn presence"),
        "has_salary": (1, "Salary range omitted from posting"),
        "salary_vs_market_ratio": (1.0, f"Salary-to-market ratio is {raw_inputs['salary_vs_market_ratio']:.2f}x"),
        "log_fee": (0.0, f"Requested upfront fee of ${raw_inputs['upfront_fee']:.2f}"),
        "log_domain_age": (math.log1p(1825), f"Domain age is only {raw_inputs['domain_age_days']} days"),
        "company_review_count": (30, f"Employer has {raw_inputs['company_review_count']} public reviews"),
        "same_title_repost_count": (0, f"Identical title reposted {raw_inputs['same_title_repost_count']} times"),
        "uppercase_ratio": (0.04, f"Elevated uppercase text ratio ({raw_inputs['uppercase_ratio']:.1%})"),
        "exclamation_count": (0, f"Contains {raw_inputs['exclamation_count']} exclamation marks"),
        "money_keyword_count": (1, f"Contains {raw_inputs['money_keyword_count']} financial/money keywords"),
        "urgency_score": (0, f"Contains {raw_inputs['urgency_score']} high-urgency trigger words"),
        "description_word_count": (250, f"Description length is {raw_inputs['description_word_count']} words"),
    }

    risk_drivers = []
    trust_signals = []

    for col, (neutral_val, label) in neutral_defaults.items():
        current_val = payload_df.iloc[0][col]
        if current_val == neutral_val:
            continue
        perturbed = payload_df.copy()
        perturbed.loc[0, col] = neutral_val
        new_prob = float(model.predict_proba(perturbed)[0][1])
        delta = base_prob - new_prob  # Positive = this feature increased fraud risk

        if delta > 0.002:
            risk_drivers.append((label, delta))
        elif delta < -0.002:
            trust_signals.append((col, abs(delta)))

    # Also test text contribution by replacing text with neutral corporate copy
    text_perturbed = payload_df.copy()
    text_perturbed.loc[0, "text"] = "Software Engineer responsible for developing and maintaining enterprise applications."
    prob_without_text = float(model.predict_proba(text_perturbed)[0][1])
    text_delta = base_prob - prob_without_text
    if text_delta > 0.005:
        risk_drivers.append(("Job title & description wording matches fraudulent linguistic patterns", text_delta))
    elif text_delta < -0.005:
        trust_signals.append(("text_authenticity", abs(text_delta)))

    # Friendly labels for trust signals
    trust_label_map = {
        "has_company_logo": "Official company logo is verified on the listing",
        "has_company_profile": "Employer profile is complete and verified",
        "company_website_present": "Valid corporate website is associated with the employer",
        "company_linkedin_present": "Active corporate LinkedIn presence confirmed",
        "has_salary": "Transparent compensation range is disclosed",
        "log_domain_age": f"Established domain history ({raw_inputs['domain_age_days']} days old)",
        "company_review_count": f"Established employer reputation ({raw_inputs['company_review_count']} reviews)",
        "interview_mode": f"Standard '{raw_inputs['interview_mode']}' interview workflow",
        "posting_platform": f"Published on reputable channel ({raw_inputs['posting_platform']})",
        "text_authenticity": "Job description language aligns with legitimate recruitment copy",
    }

    formatted_trust = [
        (trust_label_map.get(k, f"Verified signal: {k}"), score)
        for k, score in trust_signals
    ]

    risk_drivers.sort(key=lambda x: x[1], reverse=True)
    formatted_trust.sort(key=lambda x: x[1], reverse=True)

    # Rule-based audit checklist for explicit human-readable context
    audit_notes = []
    if raw_inputs["asks_for_upfront_payment"] or raw_inputs["upfront_fee"] > 0:
        audit_notes.append("Direct financial solicitation detected (registration/training fee requested).")
    if raw_inputs["requests_bank_or_id_details"]:
        audit_notes.append("Early harvesting of sensitive banking details, national ID, or OTPs.")
    if raw_inputs["contact_via_chat_app_only"] or raw_inputs["interview_mode"] == "Chat only":
        audit_notes.append("Off-platform / chat-only recruitment workflow bypasses standard HR vetting.")
    if raw_inputs["posting_platform"] in HIGH_RISK_PLATFORMS:
        audit_notes.append(f"Listing originated on an unverified social/messaging channel ({raw_inputs['posting_platform']}).")
    if raw_inputs["domain_age_days"] < 90:
        audit_notes.append(f"Newly registered company domain ({raw_inputs['domain_age_days']} days) indicates elevated shell-company risk.")
    if raw_inputs["salary_vs_market_ratio"] >= 1.8:
        audit_notes.append(f"Compensation offered is {raw_inputs['salary_vs_market_ratio']:.1f}x the market benchmark.")
    if not audit_notes:
        audit_notes.append("No major structural or solicitation red flags triggered in employer metadata.")

    return {
        "risk_drivers": risk_drivers[:6],
        "trust_signals": formatted_trust[:6],
        "audit_notes": audit_notes,
    }


# ---------------------------------------------------------------------------
# Page 1: Job Input & Screening Form
# ---------------------------------------------------------------------------
def render_input_page(model, default_threshold: float) -> None:
    st.markdown(
        """
        <div class="hero-header">
            <h1>🔍 VeriHire Sentinel — Fraud Intelligence Suite</h1>
            <p>Submit job listing copy, employer credentials, and channel telemetry to generate a full risk & explainability report.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Section 1: Job Listing Content
    with st.container(border=True):
        render_section_header(
            "SECTION 1",
            "Job Listing Copy & Description",
            "Analyzed using TF-IDF n-gram modeling and automated linguistic forensics.",
        )
        job_title = st.text_input(
            "Job Title",
            placeholder="e.g., Cloud Security Engineer",
        )
        job_description = st.text_area(
            "Full Job Description & Requirements",
            height=170,
            placeholder="Paste the complete job posting text here...",
        )
        combined_text = f"{job_title} {job_description}".strip()
        auto_stats = extract_text_features(combined_text)

    # Section 2: Role & Channel Metadata
    with st.container(border=True):
        render_section_header(
            "SECTION 2",
            "Role Taxonomy & Sourcing Channel",
            "Employment classification, market region, and candidate intake channel.",
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            employment_type = st.selectbox(
                "Employment Type",
                ["Full-time", "Part-time", "Contract", "Temporary", "Internship"],
            )
            country = st.selectbox(
                "Country / Market",
                ["US", "IN", "GB", "CA", "AU", "DE", "SG", "AE"],
            )
        with c2:
            required_experience = st.selectbox(
                "Experience Level",
                ["Entry level", "Associate", "Mid-Senior level", "Director", "Internship", "Not Applicable"],
            )
            posting_platform = st.selectbox(
                "Posting Platform",
                [
                    "LinkedIn", "Indeed", "Company Website", "Naukri", "Glassdoor",
                    "Referral Portal", "WhatsApp Group", "Telegram Channel",
                    "Facebook Group", "Instagram", "Unknown Classifieds",
                ],
            )
        with c3:
            required_education = st.selectbox(
                "Required Education",
                ["Bachelor's Degree", "Master's Degree", "Diploma", "High School", "Unspecified"],
            )
            interview_mode = st.selectbox(
                "Interview Mode",
                ["Video", "Phone only", "Chat only"],
            )
        with c4:
            department = st.selectbox(
                "Department",
                [
                    "Information Technology", "Sales", "Customer Service", "Marketing",
                    "Finance", "Operations", "Healthcare", "Human Resources",
                    "Administration", "Education",
                ],
            )
            posted_date = st.date_input("Posted Date", value=date.today())

    # Section 3: Employer Verification & Fraud Indicators
    with st.container(border=True):
        render_section_header(
            "SECTION 3",
            "Employer Verification & Solicitation Red Flags",
            "Digital footprint legitimacy signals and high-risk candidate requests.",
        )
        v1, v2, v3 = st.columns(3)
        with v1:
            st.markdown("**Brand & Corporate Footprint**")
            has_company_logo = st.checkbox("Official Company Logo Present", value=True)
            has_company_profile = st.checkbox("Verified Company Profile", value=True)
            company_website_present = st.checkbox("Corporate Website Linked", value=True)
            company_linkedin_present = st.checkbox("Corporate LinkedIn Active", value=True)
        with v2:
            st.markdown("**Listing Transparency**")
            has_salary = st.checkbox("Salary Range Disclosed", value=True)
            has_screening_questions = st.checkbox("Screening Questions Included", value=False)
            telecommuting = st.checkbox("Remote / Telecommuting Role", value=False)
            free_email_domain = st.checkbox("Uses Free Email Domain (Gmail/Yahoo)", value=False)
        with v3:
            st.markdown("**High-Risk Solicitation Signals**")
            contact_via_chat_app_only = st.checkbox("Contact via WhatsApp/Telegram Only", value=False)
            asks_for_upfront_payment = st.checkbox("Asks for Upfront / Registration Fee", value=False)
            requests_bank_or_id_details = st.checkbox("Requests Bank / National ID / OTP", value=False)

    # Section 4: Quantitative Employer & Market Metrics
    with st.container(border=True):
        render_section_header(
            "SECTION 4",
            "Quantitative Employer & Market Metrics",
            "Compensation ratios, domain maturity, and listing activity.",
        )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            salary_vs_market_ratio = st.number_input(
                "Salary vs. Market Ratio",
                min_value=0.0,
                value=1.0,
                step=0.1,
            )
            upfront_fee = st.number_input(
                "Upfront Fee Requested ($)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )
        with m2:
            domain_age_days = st.number_input(
                "Domain Age (Days)",
                min_value=0,
                value=1825,
                step=30,
            )
            employees = st.number_input(
                "Company Headcount",
                min_value=1,
                value=250,
                step=10,
            )
        with m3:
            applicants = st.number_input(
                "Applicant Count",
                min_value=0,
                value=45,
                step=5,
            )
            company_review_count = st.number_input(
                "Company Review Count",
                min_value=0,
                value=30,
                step=1,
            )
        with m4:
            same_title_repost_count = st.number_input(
                "Same-Title Repost Count",
                min_value=0,
                value=0,
                step=1,
            )

    # Section 5: Auto-Extracted Text Signals
    with st.expander("SECTION 5  |  Auto-Extracted Linguistic Signals (Optional Override)", expanded=False):
        f1, f2, f3, f4, f5 = st.columns(5)
        description_word_count = f1.number_input("Word Count", min_value=0, value=auto_stats["description_word_count"])
        uppercase_ratio = f2.number_input(
            "Uppercase Ratio",
            min_value=0.0,
            max_value=1.0,
            value=auto_stats["uppercase_ratio"],
            format="%.4f",
        )
        exclamation_count = f3.number_input("Exclamation Count", min_value=0, value=auto_stats["exclamation_count"])
        money_keyword_count = f4.number_input("Money Keywords", min_value=0, value=auto_stats["money_keyword_count"])
        urgency_score = f5.number_input("Urgency Score", min_value=0, value=auto_stats["urgency_score"])

    if st.button("Analyze & Open Prediction Report →", type="primary", use_container_width=True):
        if not combined_text:
            st.warning("Please provide a Job Title or Job Description in Section 1 before running the analysis.")
            st.stop()

        raw_inputs = {
            "job_title": job_title or "(Untitled Listing)",
            "job_description": job_description,
            "employment_type": employment_type,
            "country": country,
            "required_experience": required_experience,
            "posting_platform": posting_platform,
            "required_education": required_education,
            "interview_mode": interview_mode,
            "department": department,
            "posted_date": str(posted_date),
            "has_company_logo": has_company_logo,
            "has_company_profile": has_company_profile,
            "company_website_present": company_website_present,
            "company_linkedin_present": company_linkedin_present,
            "has_salary": has_salary,
            "has_screening_questions": has_screening_questions,
            "telecommuting": telecommuting,
            "free_email_domain": free_email_domain,
            "contact_via_chat_app_only": contact_via_chat_app_only,
            "asks_for_upfront_payment": asks_for_upfront_payment,
            "requests_bank_or_id_details": requests_bank_or_id_details,
            "salary_vs_market_ratio": float(salary_vs_market_ratio),
            "upfront_fee": float(upfront_fee),
            "domain_age_days": int(domain_age_days),
            "employees": int(employees),
            "applicants": int(applicants),
            "company_review_count": int(company_review_count),
            "same_title_repost_count": int(same_title_repost_count),
            "description_word_count": int(description_word_count),
            "uppercase_ratio": float(uppercase_ratio),
            "exclamation_count": int(exclamation_count),
            "money_keyword_count": int(money_keyword_count),
            "urgency_score": int(urgency_score),
        }

        feature_payload = pd.DataFrame(
            [
                {
                    "salary_vs_market_ratio": float(salary_vs_market_ratio),
                    "log_domain_age": math.log1p(domain_age_days),
                    "log_applicants": math.log1p(applicants),
                    "log_fee": math.log1p(upfront_fee),
                    "log_employees": math.log1p(employees),
                    "company_review_count": int(company_review_count),
                    "same_title_repost_count": int(same_title_repost_count),
                    "description_word_count": int(description_word_count),
                    "uppercase_ratio": float(uppercase_ratio),
                    "exclamation_count": int(exclamation_count),
                    "money_keyword_count": int(money_keyword_count),
                    "urgency_score": int(urgency_score),
                    "posted_dow": posted_date.weekday(),
                    "posted_month": posted_date.month,
                    "telecommuting": int(telecommuting),
                    "has_company_logo": int(has_company_logo),
                    "has_company_profile": int(has_company_profile),
                    "has_screening_questions": int(has_screening_questions),
                    "free_email_domain": int(free_email_domain),
                    "company_website_present": int(company_website_present),
                    "company_linkedin_present": int(company_linkedin_present),
                    "contact_via_chat_app_only": int(contact_via_chat_app_only),
                    "asks_for_upfront_payment": int(asks_for_upfront_payment),
                    "requests_bank_or_id_details": int(requests_bank_or_id_details),
                    "has_salary": int(has_salary),
                    "employment_type": employment_type,
                    "required_experience": required_experience,
                    "required_education": required_education,
                    "department": department,
                    "country": country,
                    "posting_platform": posting_platform,
                    "interview_mode": interview_mode,
                    "text": combined_text,
                }
            ]
        )

        fraud_prob = float(model.predict_proba(feature_payload)[0][1])
        explanations = compute_explanations(model, raw_inputs, feature_payload, fraud_prob)

        st.session_state.last_result = {
            "fraud_prob": fraud_prob,
            "threshold": default_threshold,
            "raw_inputs": raw_inputs,
            "explanations": explanations,
        }
        st.session_state.active_view = "report"
        st.rerun()


# ---------------------------------------------------------------------------
# Page 2: Prediction & Explainability Report
# ---------------------------------------------------------------------------
def render_report_page(active_threshold: float) -> None:
    st.markdown(
        """
        <div class="hero-header">
            <h1>📊 Fraud Risk & Explainability Report</h1>
            <p>Detailed model verdict, feature sensitivity attribution, and compliance audit breakdown.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Job Screening Form", use_container_width=False):
        st.session_state.active_view = "input"
        st.rerun()

    result = st.session_state.last_result
    if result is None:
        st.info("No job listing has been analyzed yet. Return to the screening form to submit a posting.")
        return

    fraud_prob = result["fraud_prob"]
    raw_inputs = result["raw_inputs"]
    explanations = result["explanations"]
    is_flagged = fraud_prob >= active_threshold

    st.markdown("")

    # Top Verdict Banner & Score Card
    col_score, col_verdict = st.columns([1, 2.3])
    with col_score:
        with st.container(border=True):
            st.metric("Predicted Fraud Risk", f"{fraud_prob * 100:.2f}%")
            st.progress(min(max(fraud_prob, 0.0), 1.0))
            st.caption(f"Threshold: {active_threshold * 100:.1f}%  |  Role: {raw_inputs['job_title']}")

    with col_verdict:
        if is_flagged:
            st.markdown(
                f"""
                <div class="risk-box-high">
                    <h3 style="margin:0 0 0.5rem 0;">🚨 HIGH RISK — Fraudulent Posting Suspected</h3>
                    <p style="margin:0;line-height:1.55;">
                        The model assigned a fraud probability of <strong>{fraud_prob:.2%}</strong>, exceeding the
                        active threshold of <strong>{active_threshold:.2%}</strong>. Multiple risk signals were detected
                        across solicitation patterns, platform telemetry, or employer verification attributes.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-box-low">
                    <h3 style="margin:0 0 0.5rem 0;">✅ LOW RISK — Listing Appears Legitimate</h3>
                    <p style="margin:0;line-height:1.55;">
                        The model assigned a fraud probability of <strong>{fraud_prob:.2%}</strong>, remaining safely
                        below the alert threshold of <strong>{active_threshold:.2%}</strong>. Employer verification
                        indicators and job copy align with authentic listings.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")

    # Feature Attribution Breakdown (Two Columns)
    c_risk, c_trust = st.columns(2)

    with c_risk:
        with st.container(border=True):
            render_section_header(
                "EXPLAINABILITY A",
                "Top Factors Increasing Fraud Risk",
                "Signals pushing the model probability upward (perturbation impact).",
            )
            if explanations["risk_drivers"]:
                chart_df = pd.DataFrame(
                    explanations["risk_drivers"],
                    columns=["Signal", "Risk Impact"],
                ).set_index("Signal")
                st.bar_chart(chart_df, color="#ef4444", height=220)
                for label, impact in explanations["risk_drivers"]:
                    st.markdown(
                        f"<div class='factor-card'>🔺 <strong>+{impact * 100:.2f}%</strong> &nbsp;—&nbsp; {label}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.success("No individual input features significantly increased the fraud probability.")

    with c_trust:
        with st.container(border=True):
            render_section_header(
                "EXPLAINABILITY B",
                "Top Trust & Authenticity Signals",
                "Verified employer attributes reducing the predicted fraud risk.",
            )
            if explanations["trust_signals"]:
                trust_df = pd.DataFrame(
                    explanations["trust_signals"],
                    columns=["Signal", "Risk Reduction"],
                ).set_index("Signal")
                st.bar_chart(trust_df, color="#10b981", height=220)
                for label, reduction in explanations["trust_signals"]:
                    st.markdown(
                        f"<div class='factor-card'>🛡️ <strong>-{reduction * 100:.2f}%</strong> &nbsp;—&nbsp; {label}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.warning("Few trust-establishing signals were present to offset risk.")

    # Forensic Audit Summary & Submitted Snapshot
    with st.container(border=True):
        render_section_header(
            "COMPLIANCE SUMMARY",
            "Forensic Audit Notes & Listing Snapshot",
            "Human-readable explanation of key indicators evaluated during screening.",
        )
        for note in explanations["audit_notes"]:
            st.markdown(f"- {note}")

        with st.expander("View Full Submitted Feature Snapshot"):
            st.json(raw_inputs)


# ---------------------------------------------------------------------------
# Entrypoint & Navigation Router
# ---------------------------------------------------------------------------
def main() -> None:
    if not MODEL_PATH.exists():
        st.error(
            f"Model file `{MODEL_PATH}` not found. Place `fake_job_detector.pkl` in the same directory as `app.py`."
        )
        st.stop()

    try:
        artifact = load_artifact(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load `{MODEL_PATH}`: {exc}")
        st.stop()

    model = artifact["model"]
    default_threshold = float(artifact.get("threshold", 0.5))

    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        nav_choice = st.radio(
            "Select View",
            options=["input", "report"],
            format_func=lambda x: "1. Screening Form" if x == "input" else "2. Prediction & Explanation",
            index=0 if st.session_state.active_view == "input" else 1,
        )
        if nav_choice != st.session_state.active_view:
            st.session_state.active_view = nav_choice
            st.rerun()

        st.divider()
        st.markdown("### ⚙️ Risk Threshold")
        threshold = st.slider(
            "Alert Sensitivity",
            min_value=0.05,
            max_value=0.95,
            value=default_threshold,
            step=0.01,
        )

        st.divider()
        st.markdown("### 📈 Model Telemetry")
        if "holdout_roc_auc" in artifact:
            st.metric("Holdout ROC-AUC", f"{artifact['holdout_roc_auc']:.4f}")
        st.metric("Active Threshold", f"{threshold:.0%}")

    if st.session_state.active_view == "input":
        render_input_page(model, threshold)
    else:
        render_report_page(threshold)


if __name__ == "__main__":
    main()
