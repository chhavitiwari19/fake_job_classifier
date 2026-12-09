import math
import re
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Custom Professional Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TrustGuard AI | Job Listing Fraud Screener",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* Main background & typography */
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        /* Top Banner Card */
        .hero-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.75rem 2rem;
            border-radius: 12px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-header p {
            margin: 0.45rem 0 0 0;
            font-size: 0.95rem;
            color: #cbd5e1;
        }
        /* Section Containers */
        .section-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #1e293b;
            border-bottom: 2px solid #eff6ff;
            padding-bottom: 0.5rem;
            margin-bottom: 1rem;
        }
        /* Risk Result Badges */
        .risk-box-high {
            background-color: #fef2f2;
            border-left: 5px solid #dc2626;
            border-radius: 8px;
            padding: 1.25rem;
            color: #991b1b;
        }
        .risk-box-low {
            background-color: #f0fdf4;
            border-left: 5px solid #16a34a;
            border-radius: 8px;
            padding: 1.25rem;
            color: #166534;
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
    sub_html = f"<div style='font-size:0.84rem;color:#64748b;margin-top:2px;'>{subtitle}</div>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-title">
            <span style="color:#1d4ed8;font-weight:700;">{step_num}</span> &nbsp;|&nbsp; {title}
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(
        """
        <div class="hero-header">
            <h1>🛡️ TrustGuard AI — Recruitment Fraud Screening</h1>
            <p>Enterprise risk evaluation combining NLP text forensics, employer verification signals, and platform telemetry.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(
            f"Model artifact `{MODEL_PATH}` was not found in the application directory. "
            "Place `fake_job_detector.pkl` alongside `app.py` and reload."
        )
        st.stop()

    try:
        artifact = load_artifact(MODEL_PATH)
    except Exception as exc:
        st.error(f"Error loading model artifact: {exc}")
        st.info("Verify that your environment has `scikit-learn==1.9.1` installed.")
        st.stop()

    model = artifact["model"]
    default_threshold = float(artifact.get("threshold", 0.5))

    # -----------------------------------------------------------------------
    # Sidebar: Calibration & Model Governance
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### ⚙️ Risk Calibration")
        threshold = st.slider(
            "Fraud Alert Threshold",
            min_value=0.05,
            max_value=0.95,
            value=default_threshold,
            step=0.01,
            help="Listings with predicted fraud probability at or above this threshold are flagged.",
        )

        st.divider()
        st.markdown("### 📊 Model Telemetry")
        if "holdout_roc_auc" in artifact:
            st.metric("Validation ROC-AUC", f"{artifact['holdout_roc_auc']:.4f}")
        st.metric("Active Threshold", f"{threshold:.0%}")
        if "sklearn_version" in artifact:
            st.caption(f"Runtime Engine: scikit-learn `{artifact['sklearn_version']}`")

        st.divider()
        st.markdown("### 🧭 Screening Guide")
        st.caption(
            "Complete Sections 1 through 4, then run the risk assessment. "
            "Linguistic features are extracted automatically from the job copy."
        )

    # -----------------------------------------------------------------------
    # Section 1: Job Listing Content
    # -----------------------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            "SECTION 1",
            "Job Listing Content",
            "Primary title and full description analyzed via TF-IDF and linguistic forensics.",
        )
        job_title = st.text_input(
            "Job Title",
            placeholder="e.g., Senior Cloud Solutions Architect",
        )
        job_description = st.text_area(
            "Job Description, Responsibilities & Qualifications",
            height=175,
            placeholder="Paste the complete job posting text here...",
        )
        combined_text = f"{job_title} {job_description}".strip()
        auto_stats = extract_text_features(combined_text)

    # -----------------------------------------------------------------------
    # Section 2: Role Classification & Posting Channel
    # -----------------------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            "SECTION 2",
            "Role Classification & Posting Channel",
            "Structured role taxonomy, geographic market, and sourcing channel.",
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
                "Education Requirement",
                ["Bachelor's Degree", "Master's Degree", "Diploma", "High School", "Unspecified"],
            )
            interview_mode = st.selectbox(
                "Interview Process",
                ["Video", "Phone only", "Chat only"],
            )
        with c4:
            department = st.selectbox(
                "Functional Department",
                [
                    "Information Technology", "Sales", "Customer Service", "Marketing",
                    "Finance", "Operations", "Healthcare", "Human Resources",
                    "Administration", "Education",
                ],
            )
            posted_date = st.date_input("Listing Date", value=date.today())

    # -----------------------------------------------------------------------
    # Section 3: Employer Verification & Fraud Red Flags
    # -----------------------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            "SECTION 3",
            "Employer Verification & Fraud Red Flags",
            "Digital footprint legitimacy indicators and high-risk solicitation behaviors.",
        )
        v1, v2, v3 = st.columns(3)
        with v1:
            st.markdown("**Brand & Web Presence**")
            has_company_logo = st.checkbox("Official Company Logo Displayed", value=True)
            has_company_profile = st.checkbox("Verified Employer Profile", value=True)
            company_website_present = st.checkbox("Corporate Website Linked", value=True)
            company_linkedin_present = st.checkbox("Corporate LinkedIn Page Active", value=True)

        with v2:
            st.markdown("**Listing Transparency**")
            has_salary = st.checkbox("Compensation Range Disclosed", value=True)
            has_screening_questions = st.checkbox("Structured Screening Questions", value=False)
            telecommuting = st.checkbox("Remote / Work-From-Home Role", value=False)
            free_email_domain = st.checkbox("Recruiter Uses Free Email (Gmail/Yahoo)", value=False)

        with v3:
            st.markdown("**High-Risk Solicitation Signals**")
            contact_via_chat_app_only = st.checkbox("Contact Restricted to WhatsApp/Telegram", value=False)
            asks_for_upfront_payment = st.checkbox("Requests Registration / Training Fee", value=False)
            requests_bank_or_id_details = st.checkbox("Requests Bank / National ID / OTP Early", value=False)

    # -----------------------------------------------------------------------
    # Section 4: Quantitative Employer & Market Metrics
    # -----------------------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            "SECTION 4",
            "Quantitative Employer & Market Metrics",
            "Compensation benchmarks, domain maturity, and application volume.",
        )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            salary_vs_market_ratio = st.number_input(
                "Salary-to-Market Ratio",
                min_value=0.0,
                value=1.0,
                step=0.1,
                help="1.0 = market average; >2.0 indicates unusually inflated pay promises.",
            )
            upfront_fee = st.number_input(
                "Requested Fee Amount ($)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )
        with m2:
            domain_age_days = st.number_input(
                "Company Domain Age (Days)",
                min_value=0,
                value=1825,
                step=30,
            )
            employees = st.number_input(
                "Estimated Headcount",
                min_value=1,
                value=250,
                step=10,
            )
        with m3:
            applicants = st.number_input(
                "Current Applicant Count",
                min_value=0,
                value=45,
                step=5,
            )
            company_review_count = st.number_input(
                "Public Employer Reviews",
                min_value=0,
                value=30,
                step=1,
            )
        with m4:
            same_title_repost_count = st.number_input(
                "Identical Title Reposts",
                min_value=0,
                value=0,
                step=1,
            )

    # -----------------------------------------------------------------------
    # Section 5: Automated Linguistic Forensics (Inspectable)
    # -----------------------------------------------------------------------
    with st.expander("SECTION 5  |  Automated Linguistic Forensics (Auto-Extracted)", expanded=False):
        st.caption("Computed dynamically from Section 1 text. Adjust manually only if overriding raw counts.")
        f1, f2, f3, f4, f5 = st.columns(5)
        description_word_count = f1.number_input("Word Count", min_value=0, value=auto_stats["description_word_count"])
        uppercase_ratio = f2.number_input(
            "Uppercase Ratio",
            min_value=0.0,
            max_value=1.0,
            value=auto_stats["uppercase_ratio"],
            format="%.4f",
        )
        exclamation_count = f3.number_input("Exclamation Marks", min_value=0, value=auto_stats["exclamation_count"])
        money_keyword_count = f4.number_input("Financial Keywords", min_value=0, value=auto_stats["money_keyword_count"])
        urgency_score = f5.number_input("Urgency Triggers", min_value=0, value=auto_stats["urgency_score"])

    # -----------------------------------------------------------------------
    # Evaluation Action & Results Panel
    # -----------------------------------------------------------------------
    run_analysis = st.button("Run Fraud Risk Assessment", type="primary", use_container_width=True)

    if run_analysis:
        if not combined_text:
            st.warning("Please enter a Job Title or Job Description in Section 1 before running the assessment.")
            st.stop()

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
        is_flagged = fraud_prob >= threshold

        st.markdown("### 📋 Assessment Report")
        r1, r2 = st.columns([1, 2.5])
        with r1:
            with st.container(border=True):
                st.metric("Fraud Probability Score", f"{fraud_prob * 100:.2f}%")
                st.progress(min(max(fraud_prob, 0.0), 1.0))
                st.caption(f"Decision Boundary: {threshold * 100:.1f}%")
        with r2:
            if is_flagged:
                st.markdown(
                    f"""
                    <div class="risk-box-high">
                        <h4 style="margin:0 0 0.4rem 0;">🚨 High Fraud Risk Detected</h4>
                        <p style="margin:0;">
                            This listing scored <strong>{fraud_prob:.2%}</strong>, exceeding the active risk threshold of
                            <strong>{threshold:.2%}</strong>. Recommend manual compliance review and blocking publication
                            until employer credentials are verified.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-box-low">
                        <h4 style="margin:0 0 0.4rem 0;">✅ Low Risk — Listing Appears Legitimate</h4>
                        <p style="margin:0;">
                            This listing scored <strong>{fraud_prob:.2%}</strong>, remaining below the active risk threshold
                            of <strong>{threshold:.2%}</strong>. Standard automated approval criteria satisfied.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
