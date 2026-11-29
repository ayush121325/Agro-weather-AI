import streamlit as st
import pandas as pd
from pathlib import Path


@st.cache_data
def load_data():
    BASE_DIR = Path(__file__).resolve().parent
    train_path = BASE_DIR / "features_train.csv"
    test_path = BASE_DIR / "features_test.csv"

    print("Training file exists :",train_path.exists())
    print("Testing file exists :",test_path.exists())

    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    return train_data , test_data

train_data , test_data = load_data()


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


if page=="Overview":

    st.markdown(
        '<p class="main-title"> Agriculture Dashboard </p>',
            unsafe_allow_html=True)


    st.markdown(
        '<p class="subtitle"> Monitor crop productivity and irrigation insights.</p>',
        unsafe_allow_html=True
    )

    st.info(
        "Prototype dashboard:displayed sample statistics"
        "are illustrative , not live model results." 
         
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Crop Yield", "4.2 t/ha", "+8%")
    col2.metric("Rainfall", "820 mm", "-5%")
    col3.metric("Water Status", "Monitor")
    col4.metric("Model Status", "Pending")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Monthly Rainfall")

        rainfall_data = pd.DataFrame({
            "Rainfall (mm)": [40, 65, 90, 120, 180, 210,
                              190, 150, 100, 70, 45, 30]
        }, index=[
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
        ])

        st.bar_chart(rainfall_data)

    with right:
        st.subheader("Crop Yield Trend")

        yield_data = pd.DataFrame({
            "Yield (t/ha)": [2.8, 3.1, 3.4, 3.7, 4.0, 4.2]
        }, index=["2016", "2017", "2018",
                  "2019", "2020", "2021"])

        st.line_chart(yield_data)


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

            st.success("Agricultural information submitted successfully!")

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

    st.info(
        "Your agricultural information has been captured. "
        "The trained ML model will generate the actual "
        "crop yield prediction once integrated."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Crop Yield",
        "Awaiting model"
    )

    col2.metric(
        "Prediction Status",
        "Model Pending"
    )

    st.caption(
        "Predictions will be available after ML model "
        "training and integration."
    )

    st.warning(
            "ML model integration is pending. "
            "A real yield prediction will appear after "
            "the trained model is connected."
        )


# -----------------------------
# IRRIGATION ADVISORY PAGE
# -----------------------------

elif page == "Irrigation Advisory":

    st.title("💧 Irrigation Advisory")

    st.write(
        "Explore rainfall and soil-related indicators "
        "using processed agricultural data."
    )

    st.divider()

    # State selection

    states = sorted(train_data["State"].dropna().unique())

    selected_state = st.selectbox(
        "Select State",
        states
    )

    # Crop selection

    crops = sorted(train_data["Crop"].dropna().unique())

    selected_crop = st.selectbox(
        "Select Crop",
        crops
    )

    # Filter dataset

    filtered_data = train_data[
        (train_data["State"] == selected_state) &
        (train_data["Crop"] == selected_crop)
    ]

    st.divider()

    if filtered_data.empty:

        st.warning("No records available for this selection.")

    else:

        # Calculate indicators

        rainfall_deviation = (
            filtered_data["Rainfall_Deviation_pct"].mean()
        )

        dry_spell = (
            filtered_data["season_max_dry_spell"].mean()
        )

        soil_index = (
            filtered_data["Soil_Adequacy_Index"].mean()
        )

        rainfall = (
            filtered_data["Annual_Rainfall"].mean()
        )

        # Display metrics

        st.subheader("Agricultural Indicators")

        col1, col2 = st.columns(2)

        col1.metric(
            "Rainfall Deviation",
            f"{rainfall_deviation:.2f}%"
        )

        col2.metric(
            "Average Maximum Dry Spell",
            f"{dry_spell:.1f} days"
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "Soil Adequacy Index",
            f"{soil_index:.3f}"
        )

        col4.metric(
            "Average Annual Rainfall",
            f"{rainfall:.2f} mm"
        )

        st.divider()

        # Seasonal analysis

        st.subheader("Seasonal Rainfall Analysis")

        season_data = (
            filtered_data.groupby("Season")[
                "season_avg_rain_mm"
            ].mean()
        )

        st.bar_chart(season_data)

        st.divider()

        # Rainfall deviation chart

        st.subheader("Rainfall Deviation Analysis")

        deviation_data = (
            filtered_data.groupby("Season")[
                "Rainfall_Deviation_pct"
            ].mean()
        )

        st.bar_chart(deviation_data)

        st.divider()

        st.info(
            "These indicators describe historical dataset "
            "patterns. They are not validated irrigation "
            "recommendations. Actual irrigation decisions "
            "require current soil moisture, crop growth stage "
            "and local agronomic validation."
        )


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
        "Monitor the performance and evaluation "
        "of our agricultural prediction model."
    )

    st.divider()

    # Model information

    st.subheader("Model Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Training Records",
        f"{len(train_data):,}"
    )

    col2.metric(
        "Testing Records",
        f"{len(test_data):,}"
    )

    st.divider()

    # Performance metrics

    st.subheader("Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("R² Score", "Pending")
    col2.metric("RMSE", "Pending")
    col3.metric("MAE", "Pending")

    st.divider()

    # Dataset information

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Training Dataset**")

        st.write("Rows:", len(train_data))

        st.write("Columns:", len(train_data.columns))

        st.write(
            "Features:",
            len(train_data.columns) - 1
        )

    with col2:

        st.write("**Testing Dataset**")

        st.write("Rows:", len(test_data))

        st.write("Columns:", len(test_data.columns))

    st.divider()

    # Feature overview

    st.subheader("Available Agricultural Features")

    st.dataframe(
        pd.DataFrame({
            "Feature": train_data.columns
        }),
        use_container_width=True
    )

    st.info(
        "Model evaluation results will appear after "
        "the ML team completes model training and testing."
    )