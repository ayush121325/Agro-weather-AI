import streamlit as st
import pandas as pd
import sys
from pathlib import Path
import joblib

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Allow importing from models folder
sys.path.insert(0, str(ROOT))

from models.predict import predict_yield


@st.cache_data
def load_data():
    train_path = ROOT / "data" / "features_train.csv"
    test_path = ROOT / "data" / "features_test.csv"

    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    return train_data, test_data


train_data, test_data = load_data()

@st.cache_resource
def load_model_artifact():
    model_path = ROOT / "models" / "agrisense_model.joblib"
    return joblib.load(model_path)


model_artifact = load_model_artifact()


st.markdown("""
<style>

.stApp{
    background-color : #f7faf7;}

[data-testid="stSidebar"] {
    background-color: #123b2a}

[data-testid="stSidebar"] * {
    color : white;}

.main-title {
    color: #174b32;
    font-size: 38px;
    font-weight: 800;}

.subtitle {
    color: #647568;
    font-size: 15px;}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5eee5;}

</style>
""", unsafe_allow_html=True)

#sidebar navigation

st.sidebar.title("Agro-weather-AI")
st.sidebar.caption("Smart Agricultural Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Crop Yield Prediction",
        "Irrigation Advisory",
        "Rainfall Analytics",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.caption("AI-powered agricultural insights")

#Overview PAGE


if page == "Overview":

    # Welcome Header
    st.markdown(
        """
        <div style="
            padding: 40px 25px;
            border-radius: 18px;
            background: linear-gradient(120deg, #123c2a, #287a4b);
            color: white;
            text-align: center;
        ">
        <h1 style="font-size: 42px;">
                🌱 Welcome to Agro-Weather AI
        </h1>

        <h3>
                Smart Farming. Better Decisions. Sustainable Future.
        </h3>

        <p style="font-size: 17px;">
                An AI-powered agriculture platform designed to help
                farmers make smarter decisions through crop yield
                prediction and intelligent irrigation insights.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    # Introduction
    st.subheader("🌾 Transforming Agriculture with AI")

    st.write(
        """
        Agriculture faces challenges such as unpredictable rainfall,
        changing weather conditions and water scarcity.

        **Agro-Weather AI** combines machine learning and agricultural
        data to provide useful insights for better crop planning
        and water management.
        """
    )

    st.divider()

    # Platform Features
    st.subheader("🚀 Explore Our Platform")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🌾 Crop Yield Prediction")

        st.write(
            """
            Predict crop yield using machine learning
            and agricultural data to support better
            farming decisions.
            """
        )

        st.markdown("### 🌧️ Rainfall Analytics")

        st.write(
            """
            Explore historical rainfall patterns
            and understand their impact on agriculture.
            """
        )

    with col2:
        st.markdown("### 💧 Irrigation Advisory")

        st.write(
            """
            Understand water-stress signals and
            get field-condition-based irrigation suggestions.
            """
        )

        st.markdown("### 🤖 Model Performance")

        st.write(
            """
            Explore the machine learning model's
            validation results and performance.
            """
        )

    st.divider()

    # Closing Section
    st.markdown(
        """
        <div style="
            text-align: center;
            padding: 25px;
            border-radius: 15px;
            background-color: rgba(40, 122, 75, 0.10);
        ">
        <h3>🌍 Building a Smarter Agricultural Future</h3>

        <p>
            Empowering agriculture through data,
            artificial intelligence and innovation.
        </p>

        <h4>Agro-Weather AI | Smart Agriculture 🌱</h4>
        </div>
        """,
        unsafe_allow_html=True
    )




# -----------------------------
# CROP YIELD PREDICTION PAGE
# -----------------------------

elif page == "Crop Yield Prediction":

    st.title("🌾 Crop Yield Prediction")

    st.write(
        "Enter agricultural information to prepare a yield prediction."
    )

    with st.form("yield_form"):

        col1, col2 = st.columns(2)

        with col1:

            state = st.selectbox(
                "Select State",
                sorted(train_data["State"].dropna().unique())
            )

            crop = st.selectbox(
                "Select Crop",
                sorted(train_data["Crop"].dropna().unique())
            )

            season = st.selectbox(
                "Select Season",
                sorted(train_data["Season"].dropna().unique())
            )

            area = st.number_input(
                "Cultivated Area (hectares)",
                min_value=0.1,
                value=2.0
            )

        with col2:

            rainfall = st.number_input(
                "Annual Rainfall (mm)",
                min_value=0.0,
                value=800.0
            )

            fertilizer = st.number_input(
                "Fertilizer Usage (kg)",
                min_value=0.0,
                value=100.0
            )

            pesticide = st.number_input(
                "Pesticide Usage (kg)",
                min_value=0.0,
                value=10.0
            )

            year = st.number_input(
                "Crop Year",
                min_value=1997,
                max_value=2030,
                value=2026
            )

        submitted = st.form_submit_button(
            "Prepare Yield Prediction",
            use_container_width=True
        )

    if submitted:

        st.write("DEBUG: Prediction button clicked!")

        try:
            matching_data = train_data[
            (train_data["Crop"] == crop) &
            (train_data["State"] == state) &
            (train_data["Season"] == season)
            ]

            if matching_data.empty:
                matching_data = train_data[
                train_data["Crop"] == crop
                ]

            if matching_data.empty:
                raise ValueError("No matching historical records found.")

            sample = matching_data.iloc[
                (matching_data["Crop_Year"] - year).abs().argmin()
                ].copy()

            sample["Crop"] = crop
            sample["State"] = state
            sample["Season"] = season
            sample["Crop_Year"] = year
            sample["Area"] = area
            sample["Annual_Rainfall"] = rainfall
            sample["Fertilizer"] = fertilizer
            sample["Pesticide"] = pesticide

            sample["Fertilizer_per_ha"] = fertilizer / area
            sample["Pesticide_per_ha"] = pesticide / area

            st.write("DEBUG: Input features prepared.")

            prediction = predict_yield(sample.to_dict())

            st.session_state["yield_prediction"] = prediction

            st.success("Prediction generated!")
            st.metric("Predicted Crop Yield", f"{prediction:.2f}")

        except Exception as e:
            st.exception(e)


    st.divider()

    st.subheader("📋 Input Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Crop:**", crop)
        st.write("**State:**", state)
        st.write("**Season:**", season)
        st.write("**Cultivated Area:**", area, "hectares")

    with col2:
        st.write("**Annual Rainfall:**", rainfall, "mm")
        st.write("**Fertilizer:**", fertilizer, "kg")
        st.write("**Pesticide:**", pesticide, "kg")
        st.write("**Crop Year:**", year)

    st.divider()

    st.subheader("🌾 Crop Yield Prediction Result")

    if "yield_prediction" in st.session_state:

        prediction = st.session_state["yield_prediction"]

        col1, col2 = st.columns(2)

        col1.metric(
        "Predicted Crop Yield",
        f"{prediction:.2f}"
        )

        col2.metric(
        "Prediction Status",
        "Completed"
        )

        st.success(
        f"Your estimated crop yield is {prediction:.2f}."
        )

        st.caption(
        "This estimate uses historical environmental "
        "features from the training dataset."
        )

    else:

        st.info(
        "Enter agricultural information and click "
        "'Prepare Yield Prediction' to generate a prediction."
        )


# -----------------------------
# IRRIGATION ADVISORY PAGE
# -----------------------------


elif page == "Irrigation Advisory":

    st.title("💧 Smart Irrigation Advisory")

    st.write(
        "Assess historical rainfall, dry spells and soil "
        "adequacy to identify potential water-stress signals."
    )

    st.divider()

    # User selections
    col1, col2 = st.columns(2)

    with col1:
        selected_state = st.selectbox(
            "Select State",
            sorted(train_data["State"].dropna().unique()),
            key="irrigation_state"
        )

    with col2:
        selected_crop = st.selectbox(
            "Select Crop",
            sorted(train_data["Crop"].dropna().unique()),
            key="irrigation_crop"
        )

    # Historical records for selected crop and state
    filtered_data = train_data[
        (train_data["State"] == selected_state) &
        (train_data["Crop"] == selected_crop)
    ]

    st.divider()

    if filtered_data.empty:

        st.warning("No historical records found for this selection.")

    else:

        # Calculate historical averages
        rainfall_deviation = filtered_data[
            "Rainfall_Deviation_pct"
        ].mean()

        dry_spell = filtered_data[
            "season_max_dry_spell"
        ].mean()

        soil_index = filtered_data[
            "Soil_Adequacy_Index"
        ].mean()

        rainfall = filtered_data[
            "Annual_Rainfall"
        ].mean()

        rainy_days = filtered_data[
            "season_rainy_days"
        ].mean()

        # Dataset-relative reference thresholds
        dry_spell_threshold = train_data[
            "season_max_dry_spell"
        ].quantile(0.75)

        soil_threshold = train_data[
            "Soil_Adequacy_Index"
        ].quantile(0.25)

        rainfall_threshold = train_data[
            "Rainfall_Deviation_pct"
        ].quantile(0.25)

        # Identify historical risk signals
        rainfall_risk = rainfall_deviation <= rainfall_threshold
        dry_spell_risk = dry_spell >= dry_spell_threshold
        soil_risk = soil_index <= soil_threshold

        risk_count = sum([
            rainfall_risk,
            dry_spell_risk,
            soil_risk
        ])

        # Display historical indicators
        st.subheader("📊 Historical Agricultural Indicators")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average Rainfall",
            f"{rainfall:.1f} mm"
        )

        col2.metric(
            "Rainfall Deviation",
            f"{rainfall_deviation:.2f}%"
        )

        col3.metric(
            "Maximum Dry Spell",
            f"{dry_spell:.1f} days"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Soil Adequacy Index",
            f"{soil_index:.3f}"
        )

        col2.metric(
            "Average Rainy Days",
            f"{rainy_days:.1f}"
        )

        st.divider()

        

    # Current field conditions
    st.divider()
    st.subheader("🌱 Current Field Conditions")

    col1, col2 = st.columns(2)

    with col1:
        growth_stage = st.selectbox(
            "Crop Growth Stage",
            [
            "Establishment",
            "Vegetative",
            "Flowering",
            "Fruiting",
            "Maturity"
            ]
        )

        soil_condition = st.selectbox(
            "Current Soil Moisture Condition",
            [
            "Dry",
            "Moderate",
            "Moist"
            ]
        )

    with col2:
        recent_rainfall = st.number_input(
            "Rainfall in Last 7 Days (mm)",
            min_value=0.0,
            max_value=500.0,
            value=10.0,
            step=1.0
            )

        field_notes = st.text_input(
            "Optional Field Notes",
            placeholder="Example: Leaves appear dry"
        )

    st.caption(
        "Enter observed field conditions. These are manual inputs, "
        "not live sensor readings."
    )



# Water stress assessment
    st.subheader("💧 Water Stress Assessment")

    # Combine historical and current field conditions
    current_soil_risk = soil_condition == "Dry"
    current_rainfall_risk = recent_rainfall < 5

    assessment = pd.DataFrame({
        "Indicator": [
            "Historical rainfall deviation",
            "Historical maximum dry spell",
            "Historical soil adequacy",
            "Current soil condition",
            "Rainfall in last 7 days"
            ],
        "Value": [
            f"{rainfall_deviation:.2f}%",
            f"{dry_spell:.1f} days",
            f"{soil_index:.3f}",
            soil_condition,
            f"{recent_rainfall:.1f} mm"
        ],
        "Assessment": [
            "Elevated" if rainfall_risk else "Not elevated",
            "Elevated" if dry_spell_risk else "Not elevated",
            "Lower adequacy" if soil_risk else "Not low",
            "Elevated" if current_soil_risk else "Not elevated",
            "Low rainfall" if current_rainfall_risk else "Adequate rainfall"
        ]
    })

    st.dataframe(
        assessment,
        use_container_width=True,
        hide_index=True
    )


        
# Interactive irrigation advisory

    st.subheader("💧 Smart Irrigation Recommendation")

    field_risk = 0

    # Current soil condition
    if soil_condition == "Dry":
        field_risk += 2
    elif soil_condition == "Moderate":
        field_risk += 1

    # Recent rainfall screening
    if recent_rainfall < 5:
        field_risk += 1

    # Historical water stress
    field_risk += risk_count

    # Growth-stage monitoring priority
    sensitive_stage = growth_stage in [
    "Flowering",
    "Fruiting"
    ]

    if field_risk >= 4:

        st.warning(
        "Higher water-stress signals detected. "
        "Inspect the field and verify soil moisture. "
        "If the root zone is dry, consider irrigation "
        "according to the crop's local water requirements."
    )

    elif field_risk >= 2:

        st.info(
        "Moderate water-stress signals detected. "
        "Monitor soil moisture and recent rainfall "
        "before deciding whether irrigation is needed."
        )

    else:

        st.success(
        "Current inputs indicate relatively low water-stress "
        "signals. Continue monitoring field conditions."
        )

    if sensitive_stage:

        st.info(
            f"{growth_stage} stage: monitor crop water conditions "
            "carefully, as water stress during this stage can affect "
            "crop development."
        )

    
# Reasons and suggested actions
    st.subheader("📋 Reasons & Suggested Actions")

    reasons = []

    if rainfall_risk:
        reasons.append("Historical rainfall deviation indicates a possible rainfall shortage.")

    if dry_spell_risk:
        reasons.append("Historical data indicates longer dry spells.")

    if soil_risk:
        reasons.append("Historical soil adequacy is relatively low.")

    if soil_condition == "Dry":
        reasons.append("Current soil condition is reported as dry.")

    if recent_rainfall < 5:
        reasons.append("Very little rainfall was reported in the last 7 days.")

    if reasons:
        st.write("**Reasons detected:**")
        for reason in reasons:
            st.write(f"- {reason}")
    else:
        st.write("No major water-stress signals detected.")

    if field_risk >= 4:
        st.info("Suggested action: Check field moisture and review irrigation needs promptly.")
    elif field_risk >= 2:
        st.info("Suggested action: Monitor soil moisture and reassess field conditions.")
    else:
        st.info("Suggested action: Continue routine field monitoring.")


        st.divider()

        st.subheader("📋 Advisory Summary")

        summary = {
        "Crop": selected_crop,
        "State": selected_state,
        "Growth Stage": growth_stage,
        "Soil Condition": soil_condition,
        "Recent Rainfall": f"{recent_rainfall:.1f} mm",
        "Historical Risk Signals": f"{risk_count}/3",
        "Field Notes": field_notes if field_notes else "Not provided"
        }

        st.json(summary)

        st.caption(
            "Prototype decision-support assessment. Risk scores are "
            "heuristic indicators, not calibrated irrigation quantities. "
            "Check local crop guidance and actual root-zone moisture "
            "before making irrigation decisions."
        )


        # Seasonal rainfall analysis
        st.subheader("🌦️ Seasonal Rainfall Analysis")

        season_data = filtered_data.groupby(
            "Season"
        )["season_avg_rain_mm"].mean()

        st.bar_chart(season_data)

        st.divider()

        # Dry spell analysis
        st.subheader("Dry Spell Analysis")

        dry_data = filtered_data.groupby(
            "Season"
        )["season_max_dry_spell"].mean()

        st.bar_chart(dry_data)

        st.divider()

        # Rainfall deviation
        st.subheader("Rainfall Deviation Analysis")

        deviation_data = filtered_data.groupby(
            "Season"
        )["Rainfall_Deviation_pct"].mean()

        st.bar_chart(deviation_data)





# -----------------------------
# RAINFALL ANALYTICS PAGE
# -----------------------------

elif page == "Rainfall Analytics":

    st.title("🌧️ Rainfall Analytics")

    st.write(
        "Explore rainfall patterns using processed "
        "agricultural data."
    )

    st.divider()

    # State selection

    states = sorted(train_data["State"].dropna().unique())

    selected_state = st.selectbox(
        "Select State",
        states
    )

    filtered_data = train_data[
        train_data["State"] == selected_state
    ]

    # Rainfall metrics

    st.subheader("Rainfall Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Annual Rainfall",
        f"{filtered_data['Annual_Rainfall'].mean():.2f} mm"
    )

    col2.metric(
        "Average Rainfall Deviation",
        f"{filtered_data['Rainfall_Deviation_pct'].mean():.2f}%"
    )

    col3.metric(
        "Average Rainy Days",
        f"{filtered_data['season_rainy_days'].mean():.1f}"
    )

    st.divider()

    # Seasonal rainfall chart

    st.subheader("Average Rainfall by Season")

    season_data = (
        filtered_data.groupby("Season")["season_avg_rain_mm"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(season_data)

    st.divider()

    # Yearly rainfall chart

    st.subheader("Annual Rainfall Trend")

    yearly_data = (
        filtered_data.groupby("Crop_Year")["Annual_Rainfall"]
        .mean()
    )

    st.line_chart(yearly_data)

    st.divider()

    # Dataset preview

    st.subheader("Agricultural Data Preview")

    st.dataframe(
        filtered_data[
            [
                "Crop",
                "Crop_Year",
                "Season",
                "Annual_Rainfall",
                "Rainfall_Deviation_pct"
            ]
        ],
        use_container_width=True
    )


# -----------------------------
# MODEL PERFORMANCE PAGE
# -----------------------------


elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Evaluation results of the Agro-weather AI crop yield "
        "prediction model."
    )

    st.divider()

    # Model information
    st.subheader("Model Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Random Forest")
    col2.metric("Training Records", f"{len(train_data):,}")
    col3.metric("Testing Records", f"{len(test_data):,}")

    st.divider()

    # Actual validation metrics
    st.subheader("Evaluation Metrics")

    metrics = model_artifact["validation_metrics"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "R² Score",
        f"{metrics['R2']:.4f}"
    )

    col2.metric(
        "RMSE",
        f"{metrics['RMSE']:.2f}"
    )

    col3.metric(
        "MAE",
        f"{metrics['MAE']:.2f}"
    )

    st.caption(
        "Metrics are from the temporal validation set, "
        "not from the separate test dataset."
    )

    st.divider()

    # Explain metrics
    st.subheader("Understanding Model Performance")

    st.write(
        "**R² Score:** Measures how much variation in "
        "crop yield is explained by the model."
    )

    st.write(
        "**RMSE:** Measures prediction error while "
        "penalising larger errors more heavily."
    )

    st.write(
        "**MAE:** Measures the average absolute "
        "difference between actual and predicted yield."
    )

    st.divider()

    # Dataset information
    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Training Dataset**")
        st.write("Rows:", len(train_data))
        st.write("Columns:", len(train_data.columns))

    with col2:
        st.write("**Testing Dataset**")
        st.write("Rows:", len(test_data))
        st.write("Columns:", len(test_data.columns))

    st.divider()

    st.subheader("Features Used by the Model")

    st.dataframe(
        pd.DataFrame({
            "Feature": model_artifact["feature_cols"]
        }),
        use_container_width=True
    )

    st.success("Agro-weather AI model is loaded successfully.")
