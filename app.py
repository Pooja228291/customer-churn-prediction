
import streamlit as st
import pandas as pd
import joblib
import shap
import numpy as np

# Page settings
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load saved files
model = joblib.load("models/customer_churn_model.pkl")
scaler = joblib.load("models/customer_churn_scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.title("📊 Customer Churn Prediction")
st.write("Machine Learning and Explainable AI (XAI)")

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        subscription_length = st.number_input(
            "Subscription Length (Months)", min_value=0, value=12
        )
        satisfaction = st.number_input(
            "Customer Satisfaction Score (1-10)",
            min_value=1, max_value=10, value=7
        )
        watch_time = st.number_input(
            "Daily Watch Time (Hours)",
            min_value=0.0, max_value=24.0, value=2.0
        )
        engagement = st.number_input(
            "Engagement Rate (1-10)",
            min_value=1, max_value=10, value=7
        )
        support = st.number_input(
            "Support Queries Logged", min_value=0, value=1
        )
        age = st.number_input(
            "Age", min_value=1, max_value=100, value=25
        )
        income = st.number_input(
            "Monthly Income ($)", min_value=0.0, value=3000.0
        )

    with col2:
        offers = st.number_input(
            "Promotional Offers Used", min_value=0, value=1
        )
        profiles = st.number_input(
            "Number of Profiles Created", min_value=1, value=2
        )

        device = st.selectbox(
            "Device Used Most Often",
            ["Desktop", "Laptop", "Mobile", "Smart TV", "Tablet"]
        )

        genre = st.selectbox(
            "Genre Preference",
            ["Action", "Thriller", "Comedy", "Drama",
             "Romance", "Sci-Fi", "Documentary"]
        )

        region = st.selectbox(
            "Region",
            ["Africa", "Asia", "Europe",
             "North America", "South America"]
        )

        payment = st.selectbox(
            "Payment History",
            ["Delayed", "On-Time"]
        )

        plan = st.selectbox(
            "Subscription Plan",
            ["Basic", "Premium", "Standard"]
        )

    submitted = st.form_submit_button("Predict Churn")


# --------------------------------
# PREDICTION AND SHAP EXPLANATION
# --------------------------------

if submitted:

    customer = {
        "Subscription Length (Months)": subscription_length,
        "Customer Satisfaction Score (1-10)": satisfaction,
        "Daily Watch Time (Hours)": watch_time,
        "Engagement Rate (1-10)": engagement,
        "Support Queries Logged": support,
        "Age": age,
        "Monthly Income ($)": income,
        "Promotional Offers Used": offers,
        "Number of Profiles Created": profiles,
    }

    # One-hot encoding

    for value in ["Laptop", "Mobile", "Smart TV", "Tablet"]:
        customer[f"Device Used Most Often_{value}"] = int(device == value)

    for value in ["Comedy", "Documentary", "Drama",
                  "Romance", "Sci-Fi", "Thriller"]:
        customer[f"Genre Preference_{value}"] = int(genre == value)

    for value in ["Asia", "Europe", "North America", "South America"]:
        customer[f"Region_{value}"] = int(region == value)

    customer["Payment History (On-Time/Delayed)_On-Time"] = int(
        payment == "On-Time"
    )

    customer["Subscription Plan_Premium"] = int(plan == "Premium")
    customer["Subscription Plan_Standard"] = int(plan == "Standard")

    input_data = pd.DataFrame([customer])

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale input data
    scaled_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")
    else:
        st.success("✅ Customer is likely to Stay")

    st.write(f"Predicted Churn Probability: {probability:.2%}")

    # --------------------------------
    # SHAP EXPLANATION
    # --------------------------------

    st.subheader("🔍 SHAP Explanation")

    st.write(
        "Understand which features influenced the churn prediction."
    )

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(scaled_data)

    # Extract SHAP values for Churn class

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1])[0]

    else:
        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:
            values = shap_array[0, :, 1]
        else:
            values = shap_array[0]

    # Feature importance

    feature_impact = pd.Series(
        values,
        index=feature_columns
    )

    # Select top 10 features

    top_features = feature_impact.loc[
        feature_impact.abs().nlargest(10).index
    ]

    plot_data = top_features.sort_values()

    # Prepare chart data

    chart_data = plot_data.rename_axis(
        "Feature"
    ).reset_index(name="SHAP Impact")

   # Display SHAP Feature Importance Graph

st.subheader("🔍 SHAP Feature Importance")
st.write("Top 10 features influencing customer churn prediction.")

chart_data = plot_data.rename_axis(
    "Feature"
).reset_index(name="SHAP Impact")

chart_data["Direction"] = chart_data["SHAP Impact"].apply(
    lambda x: "Churn" if x > 0 else "Stay"
)

chart_data["Color"] = chart_data["Direction"].map({
    "Churn": "#F28C28",
    "Stay": "#2878D0"
})

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(
    chart_data["Feature"],
    chart_data["SHAP Impact"],
    color=chart_data["Color"]
)

ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Top 10 Features Affecting Customer Churn")
ax.set_xlabel("SHAP Impact")
ax.set_ylabel("Features")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "🟠 Orange: Pushes towards Churn | 🔵 Blue: Pushes towards Stay"
)
    # Base value

    expected_value = explainer.expected_value

    if isinstance(expected_value, (list, np.ndarray)):
        base_value = np.asarray(expected_value).flatten()[-1]
    else:
        base_value = expected_value

    st.write(f"**Base value:** {float(base_value):.4f}")

    st.write(f"**Predicted churn probability:** {probability:.2%}")

    st.caption(
        "Positive SHAP values push the model output towards Churn. "
        "Negative SHAP values push it towards Stay."
    )
