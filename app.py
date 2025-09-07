import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# --------------------------
# Load Pension Dataset
# --------------------------
@st.cache_data
def load_data():
    return pd.read_csv("pension_data.csv")

df = load_data()

# --------------------------
# Sidebar Navigation
# --------------------------
st.sidebar.title("Capital Codex – Pension Fund Optimizer")
user_type = st.sidebar.radio("Select Role:", ["Member", "Fund Manager", "Regulator"])

# --------------------------
# MEMBER DASHBOARD
# --------------------------
if user_type == "Member":
    st.title("👤 Member Dashboard")
    st.write("Personalized retirement insights")

    member_id = st.selectbox("Select Member ID:", df["MemberID"].unique())
    member = df[df["MemberID"] == member_id].iloc[0]

    # Basic Details
    st.markdown(f"**Age:** {member.Age} | **Gender:** {member.Gender}")
    st.markdown(f"**Salary:** ${member.Salary:,} | **Years of Service:** {member.YearsOfService}")
    st.markdown(f"**Current Contribution %:** {member['Contribution%']}% | **Fund Value:** ${member.FundValue:,}")

    # What-if Analysis
    st.subheader("📊 What-if Contribution Scenario")
    new_contribution = st.slider("Adjust Contribution %", 5, 20, int(member['Contribution%']))
    years_left = max(65 - member.Age, 0)
    future_value = member.FundValue + (member.Salary * new_contribution/100) * years_left

    st.success(f"💡 If you contribute **{new_contribution}%**, "
               f"your projected retirement fund = **${round(future_value, 2):,}** at age 65.")

    # Simple Visualization
    fig, ax = plt.subplots()
    ax.bar(["Current Fund"], [member.FundValue], color="blue", label="Current")
    ax.bar(["Projected Fund"], [future_value], color="green", label="Projected")
    ax.set_ylabel("Fund Value ($)")
    ax.legend()
    st.pyplot(fig)

# --------------------------
# FUND MANAGER DASHBOARD
# --------------------------
elif user_type == "Fund Manager":
    st.title("💼 Fund Manager Dashboard")
    st.write("Portfolio and liability insights")

    # Risk Profile Distribution
    st.subheader("📌 Portfolio by Risk Profile")
    risk_counts = df["RiskProfile"].value_counts()
    st.bar_chart(risk_counts)

    # Liability Forecast using Regression
    st.subheader("📈 Liability Forecast")
    X = df[["Age"]]
    y = df["FundValue"]
    model = LinearRegression().fit(X, y)
    future_ages = np.array(range(30, 70)).reshape(-1, 1)
    predictions = model.predict(future_ages)

    fig, ax = plt.subplots()
    ax.scatter(df["Age"], df["FundValue"], alpha=0.6, label="Current Data")
    ax.plot(future_ages, predictions, color="red", label="Forecast")
    ax.set_xlabel("Age")
    ax.set_ylabel("Fund Value ($)")
    ax.legend()
    st.pyplot(fig)

    st.info("🔍 Forecast suggests liabilities grow sharply after age 55. "
            "Adjust portfolio allocations to manage long-term risk.")

# --------------------------
# REGULATOR DASHBOARD
# --------------------------
elif user_type == "Regulator":
    st.title("📜 Regulator Dashboard")
    st.write("Compliance and solvency checks")

    # Solvency Ratio
    solvency_ratio = df["FundValue"].sum() / (df["Withdrawals"].sum() + 1)
    if solvency_ratio > 10:
        st.success(f"✅ Solvency Ratio: {round(solvency_ratio, 2)} – Healthy")
    elif solvency_ratio > 5:
        st.warning(f"⚠️ Solvency Ratio: {round(solvency_ratio, 2)} – Monitor Closely")
    else:
        st.error(f"❌ Solvency Ratio: {round(solvency_ratio, 2)} – Risk of Default")

    # High-risk Members
    risky = df[df["RiskProfile"] == "High"]
    st.subheader("⚠️ High-Risk Member Summary")
    st.dataframe(risky[["MemberID", "Age", "Salary", "FundValue", "RiskProfile"]].head(10))

    # Download Compliance Report
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Compliance Report", csv, "compliance_report.csv", "text/csv")
