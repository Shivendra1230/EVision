import streamlit as st
import pandas as pd
import joblib
import os


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="EV Charging Demand Predictor",
    page_icon="⚡",
    layout="wide"
)




# ============================================================
# PROJECT PATHS
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Works whether app.py is inside EVision/ or EVision/Src/
if os.path.basename(CURRENT_DIR).lower() == "src":
    BASE_DIR = os.path.dirname(CURRENT_DIR)
else:
    BASE_DIR = CURRENT_DIR


MODEL_PATH = os.path.join(
    BASE_DIR,
    "Model",
    "xgboost_ev_demand.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "Model",
    "feature_names.pkl"
)

DEMO_PATH = os.path.join(
    BASE_DIR,
    "data",
    "demo",
    "demo_samples.csv"
)

# ============================================================
# LOAD MODEL + FEATURES + DEMO DATA
# ============================================================

try:
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURE_PATH)
    demo_data = pd.read_csv(DEMO_PATH)

except Exception as e:
    st.error("Unable to load project files.")
    st.exception(e)
    st.stop()


# ============================================================
# CLEAN FEATURE NAMES
# ============================================================

feature_names = list(feature_names)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_demand(input_data):

    # Make sure feature order is exactly the same
    input_data = input_data[feature_names]

    prediction = model.predict(input_data)

    return float(prediction[0])


# ============================================================
# SMART CHARGING RECOMMENDATION
# ============================================================

def get_charging_recommendation(predicted_demand):

    if predicted_demand < 300:

        return (
            "LOW DEMAND",
            "Charging demand is currently low.",
            "Good time to charge EVs. Charging can be scheduled immediately."
        )

    elif predicted_demand < 700:

        return (
            "MODERATE DEMAND",
            "Charging demand is currently moderate.",
            "Prefer staggered charging to avoid unnecessary congestion."
        )

    else:

        return (
            "HIGH DEMAND",
            "Charging demand is currently high.",
            "Delay non-critical charging and schedule it for a lower-demand period."
        )


# ============================================================
# HEADER
# ============================================================

st.markdown(
"""<div style="
font-size: 17px;
color: #E5E7EB;
margin-bottom: 8px;
">
Predict electric vehicle charging demand using a trained XGBoost model.
</div>""",
unsafe_allow_html=True
)


st.divider()


# ============================================================
# INPUT MODE
# ============================================================

mode = st.radio(
    "Select Input Mode",
    ["Demo Dataset", "Manual Input"],
    horizontal=True
)


# ============================================================
# DEMO DATASET
# ============================================================

if mode == "Demo Dataset":

    st.header("Demo Prediction")

    st.caption("Select a sample from the demo dataset.")

    # Check required columns
    if "sample_name" not in demo_data.columns:
        st.error(
            "demo_samples.csv must contain a 'sample_name' column."
        )
        st.stop()

    if "demand" not in demo_data.columns:
        st.error(
            "demo_samples.csv must contain a 'demand' column."
        )
        st.stop()

    sample_names = demo_data["sample_name"].tolist()

    selected_name = st.selectbox(
        "Select a demo sample",
        sample_names
    )

    selected_sample = demo_data[
        demo_data["sample_name"] == selected_name
    ].iloc[0]

    if st.button(
        "Predict Demand",
        type="primary"
    ):

        # ----------------------------------------------------
        # Prepare model input
        # ----------------------------------------------------

        input_data = pd.DataFrame(
            [
                selected_sample[feature_names].values
            ],
            columns=feature_names
        )

        # Make sure everything is numeric
        input_data = input_data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Check missing values
        if input_data.isnull().any().any():

            st.error(
                "Demo sample contains invalid or missing feature values."
            )

            st.dataframe(input_data)

        else:

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            prediction = predict_demand(input_data)

            actual_demand = float(
                selected_sample["demand"]
            )

            absolute_error = abs(
                actual_demand - prediction
            )

            # ------------------------------------------------
            # Results
            # ------------------------------------------------

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Actual Demand",
                    f"{actual_demand:.2f}"
                )

            with col2:

                st.metric(
                    "Predicted Demand",
                    f"{prediction:.2f}"
                )

            with col3:

                st.metric(
                    "Absolute Error",
                    f"{absolute_error:.2f}"
                )

            # ------------------------------------------------
            # Recommendation
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "⚡ Smart Charging Recommendation"
            )

            status, message, recommendation = (
                get_charging_recommendation(prediction)
            )

            st.markdown(
                f"### {status}"
            )

            st.write(message)

            st.info(recommendation)


# ============================================================
# MANUAL INPUT
# ============================================================

else:

    st.header("Manual Prediction")

    st.info(
        "Enter the 17 features used by the trained XGBoost model."
    )

    # --------------------------------------------------------
    # Default values
    # --------------------------------------------------------

    defaults = {

        "hour": 12,
        "day_of_week": 2,
        "month": 6,
        "day": 15,

        "TAZID": 100,
        "occupancy": 10,

        "duration": 10.0,
        "electricity_price": 1.0,
        "service_price": 10.0,

        "demand_lag_1": 100.0,
        "demand_lag_24": 100.0,

        "atmospheric_pressure": 1010.0,
        "sea_level_pressure": 1010.0,

        "humidity": 50.0,
        "rainfall": 0.0,
        "dew_point": 15.0,
        "temperature": 25.0
    }

    input_values = {}

    # --------------------------------------------------------
    # Create 3-column layout
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    for index, feature in enumerate(feature_names):

        if feature not in defaults:

            # Safe fallback if feature name differs
            default_value = 0.0

        else:

            default_value = defaults[feature]

        # Decide column
        if index % 3 == 0:
            column = col1

        elif index % 3 == 1:
            column = col2

        else:
            column = col3

        # ----------------------------------------------------
        # Input
        # ----------------------------------------------------

        input_values[feature] = column.number_input(
            feature.replace("_", " ").title(),
            value=float(default_value)
        )

    st.divider()

    # --------------------------------------------------------
    # Manual Prediction
    # --------------------------------------------------------

    if st.button(
        "Predict Charging Demand",
        type="primary"
    ):

        # Create dataframe
        input_data = pd.DataFrame(
            [input_values]
        )

        # Exact feature order
        input_data = input_data[
            feature_names
        ]

        # Numeric conversion
        input_data = input_data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        if input_data.isnull().any().any():

            st.error(
                "Please enter valid numeric values for all features."
            )

        else:

            prediction = predict_demand(
                input_data
            )

            # ------------------------------------------------
            # Result
            # ------------------------------------------------

            st.success(
                f"Predicted EV Charging Demand: "
                f"**{prediction:.2f}**"
            )

            # ------------------------------------------------
            # Recommendation
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "⚡ Smart Charging Recommendation"
            )

            status, message, recommendation = (
                get_charging_recommendation(prediction)
            )

            st.markdown(
                f"### {status}"
            )

            st.write(message)

            st.info(recommendation)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
"""<div style="
margin-top: 60px;
padding-top: 20px;
padding-bottom: 15px;
border-top: 1px solid #33343A;
text-align: center;
">

<div style="
font-size: 15px;
font-weight: 600;
color: #E5E7EB;
margin-bottom: 6px;
">
⚡ EV Charging Demand Predictor
</div>

<div style="
font-size: 13px;
color: #9CA3AF;
margin-bottom: 5px;
">
Developed by <span style="color:#F59E0B;">Shivendra Pratap Singh</span>
</div>

<div style="
font-size: 12px;
color: #6B7280;
">
Machine Learning • XGBoost • Time-Series Forecasting
</div>

</div>""",
unsafe_allow_html=True
)