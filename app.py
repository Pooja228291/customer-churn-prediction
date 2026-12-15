
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction - LIME",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction using LIME")
st.write(
    "Predict customer churn and understand predictions "
    "using Explainable AI."
)

# --------------------------------
# LOAD MODEL FILES
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


@st.cache_resource
def load_files():

    model = joblib.load(
        os.path.join(MODEL_DIR, "customer_churn_model.pkl")
    )

    scaler = joblib.load(
        os.path.join(MODEL_DIR, "customer_churn_scaler.pkl")
    )

    feature_columns = joblib.load(
        os.path.join(MODEL_DIR, "feature_columns.pkl")
    )

    training_data = joblib.load(
        os.path.join(MODEL_DIR, "lime_training_data.pkl")
    )

    categorical_options = joblib.load(
        os.path.join(MODEL_DIR, "categorical_options.pkl")
    )

    explainer = LimeTabularExplainer(
        training_data=np.asarray(training_data),
        feature_names=feature_columns,
        class_names=["No Churn", "Churn"],
        mode="classification"
    )

    return (
        model,
        scaler,
        feature_columns,
        categorical_options,
        explainer
    )


try:
    (
        model,
        scaler,
        feature_columns,
        categorical_options,
        explainer
    ) = load_files()

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# --------------------------------
# CUSTOMER INPUT FORM
# --------------------------------

st.header("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        subscription_length = st.number_input(
            "Subscription Length (Months)",
            min_value=1,
            max_value=120,
            value=12
        )

        satisfaction = st.number_input(
            "Customer Satisfaction Score (1-10)",
            min_value=1,
            max_value=10,
            value=7
        )

        watch_time = st.number_input(
            "Daily Watch Time (Hours)",
            min_value=0.0,
            max_value=24.0,
            value=2.0,
            step=1.0
        )

        engagement = st.number_input(
            "Engagement Rate (1-10)",
            min_value=1,
            max_value=10,
            value=7
        )

        support_queries = st.number_input(
            "Support Queries Logged",
            min_value=0,
            value=1
        )

        age = st.number_input(
            "Age",
            min_value=13,
            max_value=100,
            value=25
        )

        income = st.number_input(
            "Monthly Income ($)",
            min_value=0.0,
            value=30000.0,
            step=1000.0
        )

    with col2:

        promotional = st.number_input(
            "Promotional Offers Used",
            min_value=0,
            value=1
        )

        profiles = st.number_input(
            "Number of Profiles Created",
            min_value=1,
            value=2
        )

        device = st.selectbox(
            "Device Used Most Often",
            categorical_options["Device Used Most Often"]
        )

        genre = st.selectbox(
            "Genre Preference",
            categorical_options["Genre Preference"]
        )

        region = st.selectbox(
            "Region",
            categorical_options["Region"]
        )

        payment = st.selectbox(
            "Payment History (On-Time/Delayed)",
            categorical_options[
                "Payment History (On-Time/Delayed)"
            ]
        )

        plan = st.selectbox(
            "Subscription Plan",
            categorical_options["Subscription Plan"]
        )

    submit = st.form_submit_button("Predict Churn")


# --------------------------------
# PREDICTION
# --------------------------------

if submit:

    # Create input values

    input_values = {
        "Subscription Length (Months)": subscription_length,
        "Customer Satisfaction Score (1-10)": satisfaction,
        "Daily Watch Time (Hours)": watch_time,
        "Engagement Rate (1-10)": engagement,
        "Support Queries Logged": support_queries,
        "Age": age,
        "Monthly Income ($)": income,
        "Promotional Offers Used": promotional,
        "Number of Profiles Created": profiles
    }

    categorical_values = {
        "Device Used Most Often": device,
        "Genre Preference": genre,
        "Region": region,
        "Payment History (On-Time/Delayed)": payment,
        "Subscription Plan": plan
    }

    # --------------------------------
    # MATCH TRAINING ENCODING
    # --------------------------------

    # Start with all saved training columns set to zero
    encoded_row = {
        column: 0 for column in feature_columns
    }

    # Add numerical values
    for column, value in input_values.items():

        if column in encoded_row:
            encoded_row[column] = value

    # Add categorical values using training dummy columns
    for column, selected_value in categorical_values.items():

        options = sorted(
            categorical_options[column]
        )

        # drop_first=True was used during training.
        # Therefore, the first sorted category is the baseline.
        for category in options[1:]:

            dummy_column = f"{column}_{category}"

            if dummy_column in encoded_row:

                if selected_value == category:
                    encoded_row[dummy_column] = 1

    input_encoded = pd.DataFrame(
        [encoded_row],
        columns=feature_columns
    )

    # --------------------------------
    # SCALING
    # --------------------------------

    input_scaled = scaler.transform(input_encoded)

    # --------------------------------
    # MODEL PREDICTION
    # --------------------------------

    prediction = model.predict(input_scaled)[0]

    probabilities = model.predict_proba(input_scaled)[0]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("Customer is likely to Churn")

    else:

        st.success("Customer is likely to Stay")

    st.write(
        f"No Churn Probability: {probabilities[0] * 100:.2f}%"
    )

    st.write(
        f"Churn Probability: {probabilities[1] * 100:.2f}%"
    )

    # --------------------------------
    # LIME EXPLANATION
    # --------------------------------

    st.subheader("LIME Explanation")

    explanation = explainer.explain_instance(
        data_row=input_scaled[0],
        predict_fn=model.predict_proba,
        num_features=10
    )

    lime_results = explanation.as_list(
        label=int(prediction)
    )

    features = [
        item[0] for item in lime_results
    ]

    weights = [
        item[1] for item in lime_results
    ]

    # --------------------------------
    # LIME GRAPH
    # --------------------------------

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.bar(
        features,
        weights
    )

    ax.axhline(
        y=0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel("Features")
    ax.set_ylabel("LIME Weight")
    ax.set_title("LIME Feature Contribution")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------
    # FEATURE CONTRIBUTION TABLE
    # --------------------------------

    st.subheader("Feature Contribution Details")

    explanation_df = pd.DataFrame({
        "Feature": features,
        "LIME Weight": weights
    })

    st.dataframe(
        explanation_df,
        use_container_width=True
    )


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("About")

st.sidebar.info(
    "This application predicts customer churn "
    "using Random Forest and explains individual "
    "predictions using LIME."
)


