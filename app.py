import math
import re
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Fake Job Posting Detector",
    page_icon="🛡️",
    layout="wide",
)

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


@st.cache_resource
def load_artifact(path: Path):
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


def main():
    st.title("🛡️ Fake Job Posting Detector")
    st.markdown(
        "Evaluate job listings for potential recruitment fraud using text signals, "
        "company metadata, and behavioral red flags."
    )

    if not MODEL_PATH.exists():
        st.error(
            f"Model file `{MODEL_PATH}` not found. Place `fake_job_detector.pkl` in the "
            "same directory as `app.py`."
        )
        st.stop()

    try:
        artifact = load_artifact(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load `{MODEL_PATH}`: {exc}")
        st.info("Ensure your environment matches the scikit-learn version used to train the model (1.9.1).")
        st.stop()

    model = artifact["model"]
    default_threshold = float(artifact.get("threshold", 0.5))

    with st.sidebar:
        st.header("Model Settings")
        threshold = st.slider(
            "Fraud Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=default_threshold,
            step=0.01,
        )
        if "holdout_roc_auc" in artifact:
            st.metric("Holdout ROC-AUC", f"{artifact['holdout_roc_auc']:.4f}")
        if "sklearn_version" in artifact:
            st.caption(f"Trained with scikit-learn `{artifact['sklearn_version']}`")

    # --- Job Description Input ---
    st.subheader("1. Job Listing Text")
    job_title = st.text_input("Job Title", placeholder="e.g., Data Entry Operator / Cloud Support Associate")
    job_description = st.text_area(
        "Full Job Description & Requirements",
        height=180,
        placeholder="Paste the complete job description here...",
    )
    combined_text = f"{job_title} {job_description}".strip()
    auto_text_stats = extract_text_features(combined_text)

    # --- Categorical & Posting Metadata ---
    st.subheader("2. Role & Platform Details")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        employment_type = st.selectbox(
            "Employment Type",
            ["Full-time", "Part-time", "Contract", "Temporary", "Internship"],
        )
        country = st.selectbox(
            "Country",
            ["US", "IN", "GB", "CA", "AU", "DE", "SG", "AE"],
        )
    with col2:
        required_experience = st.selectbox(
            "Required Experience",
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
    with col3:
        required_education = st.selectbox(
            "Required Education",
            ["Bachelor's Degree", "Master's Degree", "Diploma", "High School", "Unspecified"],
        )
        interview_mode = st.selectbox(
            "Interview Mode",
            ["Video", "Phone only", "Chat only"],
        )
    with col4:
        department = st.selectbox(
            "Department",
            [
                "Information Technology", "Sales", "Customer Service", "Marketing",
                "Finance", "Operations", "Healthcare", "Human Resources",
                "Administration", "Education",
            ],
        )
        posted_date = st.date_input("Posted Date", value=date.today())

    # --- Red Flags & Verification Signals ---
    st.subheader("3. Verification & Red-Flag Indicators")
    b1, b2, b3 = st.columns(3)
    with b1:
        has_company_logo = st.checkbox("Has Company Logo", value=True)
        has_company_profile = st.checkbox("Has Company Profile", value=True)
        company_website_present = st.checkbox("Company Website Present", value=True)
        company_linkedin_present = st.checkbox("Company LinkedIn Present", value=True)
    with b2:
        has_salary = st.checkbox("Salary Disclosed", value=True)
        has_screening_questions = st.checkbox("Has Screening Questions", value=False)
        telecommuting = st.checkbox("Remote / Telecommuting", value=False)
        free_email_domain = st.checkbox("Uses Free Email Domain (e.g., Gmail/Yahoo)", value=False)
    with b3:
        contact_via_chat_app_only = st.checkbox("Contact via WhatsApp/Telegram Only", value=False)
        asks_for_upfront_payment = st.checkbox("Asks for Upfront / Registration Fee", value=False)
        requests_bank_or_id_details = st.checkbox("Requests Bank / ID / OTP Details", value=False)

    # --- Quantitative Metrics ---
    st.subheader("4. Company & Listing Metrics")
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        salary_vs_market_ratio = st.number_input("Salary vs. Market Ratio", min_value=0.0, value=1.0, step=0.1)
        upfront_fee = st.number_input("Upfront Fee Requested ($)", min_value=0.0, value=0.0, step=10.0)
    with n2:
        domain_age_days = st.number_input("Company Domain Age (days)", min_value=0, value=1825, step=30)
        employees = st.number_input("Company Employee Count", min_value=1, value=250, step=10)
    with n3:
        applicants = st.number_input("Applicant Count", min_value=0, value=45, step=5)
        company_review_count = st.number_input("Company Review Count", min_value=0, value=30, step=1)
    with n4:
        same_title_repost_count = st.number_input("Same-Title Repost Count", min_value=0, value=0, step=1)

    with st.expander("Auto-Computed Text Statistics (Override if needed)"):
        t1, t2, t3, t4, t5 = st.columns(5)
        description_word_count = t1.number_input("Word Count", min_value=0, value=auto_text_stats["description_word_count"])
        uppercase_ratio = t2.number_input("Uppercase Ratio", min_value=0.0, max_value=1.0, value=auto_text_stats["uppercase_ratio"], format="%.4f")
        exclamation_count = t3.number_input("Exclamation Count", min_value=0, value=auto_text_stats["exclamation_count"])
        money_keyword_count = t4.number_input("Money Keywords", min_value=0, value=auto_text_stats["money_keyword_count"])
        urgency_score = t5.number_input("Urgency Score", min_value=0, value=auto_text_stats["urgency_score"])

    # --- Prediction ---
    if st.button("Analyze Job Posting", type="primary", use_container_width=True):
        if not combined_text:
            st.warning("Please enter a job title or description before running analysis.")
            st.stop()

        input_row = pd.DataFrame(
            [
                {
                    # Numerical features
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
                    # Binary features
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
                    # Categorical features
                    "employment_type": employment_type,
                    "required_experience": required_experience,
                    "required_education": required_education,
                    "department": department,
                    "country": country,
                    "posting_platform": posting_platform,
                    "interview_mode": interview_mode,
                    # Text feature
                    "text": combined_text,
                }
            ]
        )

        fraud_prob = float(model.predict_proba(input_row)[0][1])
        is_fake = fraud_prob >= threshold

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.metric("Fraud Probability", f"{fraud_prob * 100:.2f}%")
            st.progress(min(max(fraud_prob, 0.0), 1.0))
        with res_col2:
            if is_fake:
                st.error(
                    f"🚨 **High Fraud Risk Detected** (Probability `{fraud_prob:.2%}` ≥ Threshold `{threshold:.2%}`)"
                )
            else:
                st.success(
                    f"✅ **Likely Legitimate Posting** (Probability `{fraud_prob:.2%}` < Threshold `{threshold:.2%}`)"
                )


if __name__ == "__main__":
    main()
