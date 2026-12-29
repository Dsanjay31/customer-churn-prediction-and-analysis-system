"""
Customer Churn Prediction & Analysis System (Streamlit Web App)
---------------------------------------------------------------
Summary:
An interactive, open-source AI & Data Science dashboard built with Streamlit,
pandas, Plotly, and scikit-learn. Provides executive churn KPIs, exploratory
visual analytics, live training/evaluation of Random Forest & Logistic Regression
models, single-customer churn risk scoring, and batch CSV prediction downloads.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from model_pipeline import load_data, train_and_evaluate, predict_single

# --- Page Config ---
st.set_page_config(
    page_title="Customer Churn Prediction & Analysis",
    page_icon="📉",
    layout="wide",
)

# --- Load Dataset ---
df = load_data()

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Model Settings")
    model_choice = st.selectbox(
        "Select Classifier",
        ["Random Forest", "Logistic Regression"],
    )
    st.divider()
    st.caption(
        "Dataset: 1,200 pre-seeded telecom/subscription customer records "
        "stored locally in `data/customer_churn.csv`."
    )

# Train selected model (cached for snappy UI)
@st.cache_resource
def get_trained_model(choice: str, data_len: int):
    return train_and_evaluate(df, model_name=choice)

bundle = get_trained_model(model_choice, len(df))
pipeline = bundle["pipeline"]
metrics = bundle["metrics"]
fi_df = bundle["feature_importance"]

# --- Header ---
st.title("📉 Customer Churn Prediction & Analysis System")
st.caption("Explore churn drivers, evaluate ML classifiers, and score customer retention risk in real time.")

# Top KPIs
total_customers = len(df)
churned = int((df["churn"] == "Yes").sum())
churn_rate = round((churned / total_customers) * 100, 1)
avg_monthly = df["monthly_charges_inr"].mean()
revenue_at_risk = df[df["churn"] == "Yes"]["monthly_charges_inr"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{total_customers:,}")
k2.metric("Churned Customers", f"{churned:,}", delta=f"{churn_rate}% rate", delta_color="inverse")
k3.metric("Avg. Monthly Charge", f"₹{avg_monthly:,.0f}")
k4.metric("Monthly Revenue Lost", f"₹{revenue_at_risk:,.0f}")

st.divider()

# --- Tabs ---
tab_eda, tab_model, tab_predict = st.tabs([
    "Exploratory Analytics",
    "Model Performance",
    "Predict Churn Risk",
])

# === TAB 1: EDA ===
with tab_eda:
    st.subheader("Key Churn Drivers")
    c1, c2 = st.columns(2)

    with c1:
        contract_churn = (
            df.groupby("contract_type")["churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .reset_index(name="churn_rate_pct")
        )
        fig_contract = px.bar(
            contract_churn,
            x="contract_type",
            y="churn_rate_pct",
            color="contract_type",
            title="Churn Rate by Contract Type (%)",
            labels={"contract_type": "Contract Type", "churn_rate_pct": "Churn Rate (%)"},
        )
        st.plotly_chart(fig_contract, use_container_width=True)

    with c2:
        fig_tenure = px.histogram(
            df,
            x="tenure_months",
            color="churn",
            barmode="overlay",
            nbins=24,
            title="Customer Tenure Distribution vs. Churn",
            labels={"tenure_months": "Tenure (Months)", "churn": "Churned"},
        )
        st.plotly_chart(fig_tenure, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        pay_churn = (
            df.groupby("payment_method")["churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .reset_index(name="churn_rate_pct")
        )
        fig_pay = px.bar(
            pay_churn,
            x="payment_method",
            y="churn_rate_pct",
            title="Churn Rate by Payment Method (%)",
            labels={"payment_method": "Payment Method", "churn_rate_pct": "Churn Rate (%)"},
        )
        st.plotly_chart(fig_pay, use_container_width=True)

    with c4:
        fig_tickets = px.box(
            df,
            x="churn",
            y="monthly_charges_inr",
            color="churn",
            title="Monthly Charges (₹) by Churn Status",
            labels={"churn": "Churned", "monthly_charges_inr": "Monthly Charges (₹)"},
        )
        st.plotly_chart(fig_tickets, use_container_width=True)

    with st.expander("Preview Raw Dataset (First 20 Rows)"):
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)

# === TAB 2: MODEL PERFORMANCE ===
with tab_model:
    st.subheader(f"Evaluation Metrics — {model_choice}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    m2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    m3.metric("Recall", f"{metrics['recall']*100:.1f}%")
    m4.metric("F1-Score", f"{metrics['f1']*100:.1f}%")
    m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        cm = metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Stay", "Actual: Churn"],
            columns=["Pred: Stay", "Pred: Churn"],
        )
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion Matrix",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_m2:
        fig_fi = px.bar(
            fi_df.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            title="Top 12 Influential Features",
            labels={"importance": "Relative Importance", "feature": "Feature"},
        )
        st.plotly_chart(fig_fi, use_container_width=True)

# === TAB 3: SINGLE PREDICTION ===
with tab_predict:
    st.subheader("Score an Individual Customer")
    with st.form("churn_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            tenure_months = st.slider("Tenure (Months)", 1, 72, 12)
            support_tickets = st.slider("Support Tickets (Last 6 Months)", 0, 10, 2)
        with p2:
            contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security Add-on", ["No", "Yes"])
        with p3:
            tech_support = st.selectbox("Tech Support Add-on", ["No", "Yes"])
            payment_method = st.selectbox("Payment Method", ["UPI", "Auto-Debit (Bank)", "Credit Card", "Net Banking"])
            monthly_charges_inr = st.number_input("Monthly Charges (₹)", min_value=199, max_value=3000, value=1199, step=50)

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", use_container_width=True)

    if submitted:
        record = {
            "gender": gender,
            "senior_citizen": senior_citizen,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "payment_method": payment_method,
            "support_tickets": support_tickets,
            "monthly_charges_inr": monthly_charges_inr,
            "total_charges_inr": monthly_charges_inr * tenure_months,
        }
        label, prob = predict_single(pipeline, record)
        if prob >= 0.5:
            st.error(f"**{label}** — Estimated Churn Probability: **{prob*100:.1f}%**")
            st.info("Suggested Retention Action: Offer a 1-year discounted plan or complimentary tech support add-on.")
        else:
            st.success(f"**{label}** — Estimated Churn Probability: **{prob*100:.1f}%**")
            st.caption("Customer appears stable. Maintain standard engagement and loyalty perks.")
