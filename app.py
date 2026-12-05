import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------------------------
# Bike-Sharing Demand Dashboard
# Keep app.py, bikes_clean.csv and bike_model.joblib together
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "bikes_clean.csv"
MODEL_PATH = BASE_DIR / "bike_model.joblib"

st.set_page_config(
    page_title="Bike-Sharing Demand Dashboard",
    page_icon="🚲",
    layout="wide"
)

# ------------------------- LOAD FILES ---------------------

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not DATA_PATH.exists():
    st.error(f"Could not find {DATA_PATH.name}. Place it in the same folder as app.py.")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Could not find {MODEL_PATH.name}. Place it in the same folder as app.py.")
    st.stop()

try:
    df = load_data(str(DATA_PATH))
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load the dataset or model: {exc}")
    st.stop()

required_columns = {
    "year", "season_name", "cnt", "casual", "hr",
    "weather", "date", "day_type"
}
missing = required_columns.difference(df.columns)

if missing:
    st.error("The CSV is missing required columns: " + ", ".join(sorted(missing)))
    st.stop()

# ------------------------- HEADER -------------------------

st.title("🚲 Bike-Sharing Demand Dashboard")
st.caption(
    "Explore historical bike rentals and predict demand using the trained "
    "machine-learning model."
)

# ------------------------- SIDEBAR FILTERS ----------------

st.sidebar.header("Filters")

years = sorted(df["year"].dropna().unique().tolist())
seasons = sorted(df["season_name"].dropna().unique().tolist())

selected_year = st.sidebar.selectbox("Year", years)
selected_season = st.sidebar.selectbox("Season", seasons)

filtered_df = df[
    (df["year"] == selected_year) &
    (df["season_name"] == selected_season)
].copy()

if filtered_df.empty:
    st.warning("No records are available for the selected filters.")
    st.stop()

# ------------------------- KPI METRICS ---------------------

total_rides = int(filtered_df["cnt"].sum())
average_rides = float(filtered_df["cnt"].mean())

total_all = filtered_df["cnt"].sum()
casual_share = (
    float(filtered_df["casual"].sum() / total_all * 100)
    if total_all else 0.0
)

busiest_hour = int(
    filtered_df.groupby("hr")["cnt"].mean().idxmax()
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Rides", f"{total_rides:,}")
k2.metric("Average Rides / Hour", f"{average_rides:,.1f}")
k3.metric("Casual Share", f"{casual_share:.1f}%")
k4.metric("Busiest Hour", f"{busiest_hour:02d}:00")

st.divider()

# ------------------------- CHARTS --------------------------

left, right = st.columns(2)

with left:
    st.subheader("Average Rides by Hour")
    hourly = (
        filtered_df.groupby("hr", as_index=False)["cnt"]
        .mean()
        .rename(columns={"hr": "Hour", "cnt": "Average rides"})
        .sort_values("Hour")
        .set_index("Hour")
    )
    st.line_chart(hourly)

with right:
    st.subheader("Average Rides by Weather")
    weather = (
        filtered_df.groupby("weather", as_index=False)["cnt"]
        .mean()
        .rename(columns={"weather": "Weather", "cnt": "Average rides"})
    )
    st.bar_chart(weather.set_index("Weather"))

st.subheader("Daily Rides Over Time")
daily = (
    filtered_df.groupby("date", as_index=False)["cnt"]
    .sum()
    .rename(columns={"date": "Date", "cnt": "Daily rides"})
)
daily["Date"] = pd.to_datetime(daily["Date"], errors="coerce")
daily = daily.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
st.line_chart(daily)

st.divider()

# ------------------------- WHAT-IF PREDICTOR ---------------

st.subheader("🔮 Demand Predictor (What-if)")
st.write("Choose the conditions below and select **Predict Bike Demand**.")

# These are the exact 12 features used when the uploaded model was trained.
feature_names = list(getattr(model, "feature_names_in_", []))

expected_features = [
    "hr", "workingday", "holiday", "weekday", "mnth", "season",
    "yr", "weathersit", "temp_c", "feels_like_c",
    "humidity_pct", "wind_speed"
]

if feature_names and feature_names != expected_features:
    st.warning(
        "The model's saved feature order differs from the expected order. "
        "The app will use the feature names saved inside the model."
    )

# Defaults are taken from the selected year/season where possible.
year_value = int(selected_year)
season_rows = filtered_df

season_code = int(season_rows["season"].mode().iloc[0])
year_code = int(season_rows["yr"].mode().iloc[0])
default_month = int(season_rows["mnth"].mode().iloc[0])

# Four main controls similar to the suggested dashboard layout.
c1, c2, c3, c4 = st.columns(4)

with c1:
    hour = st.selectbox("Hour", list(range(24)), index=8)

with c2:
    day_type = st.selectbox(
        "Day type",
        ["Working day", "Weekend / holiday"]
    )

with c3:
    weather_label = st.selectbox(
        "Weather",
        ["Clear", "Mist / cloudy", "Light rain / snow", "Heavy rain / storm"]
    )

with c4:
    temperature = st.slider(
        "Temperature (°C)",
        min_value=-10.0,
        max_value=40.0,
        value=20.0,
        step=0.5
    )

with st.expander("Additional prediction settings"):
    a1, a2, a3, a4 = st.columns(4)

    with a1:
        month = st.selectbox(
            "Month",
            list(range(1, 13)),
            index=default_month - 1
        )

    with a2:
        season_options = {
            "Winter": 1,
            "Spring": 2,
            "Summer": 3,
            "Fall": 4
        }
        selected_season_for_prediction = st.selectbox(
            "Season for prediction",
            list(season_options.keys()),
            index=max(0, min(3, season_code - 1))
        )

    with a3:
        weekday_names = [
            "Sunday", "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday"
        ]
        weekday_name = st.selectbox("Day of week", weekday_names, index=1)

    with a4:
        prediction_year = st.selectbox("Year for prediction", [2011, 2012], index=year_code)

    a5, a6, a7 = st.columns(3)

    with a5:
        feels_like = st.slider(
            "Feels-like temperature (°C)",
            min_value=-15.0,
            max_value=50.0,
            value=22.0,
            step=0.5
        )

    with a6:
        humidity = st.slider(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=1.0
        )

    with a7:
        wind_speed = st.slider(
            "Wind speed",
            min_value=0.0,
            max_value=70.0,
            value=10.0,
            step=0.5
        )

weather_mapping = {
    "Clear": 1,
    "Mist / cloudy": 2,
    "Light rain / snow": 3,
    "Heavy rain / storm": 4
}
weekday_mapping = {
    "Sunday": 0,
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6
}

# Working day and holiday are encoded separately in the training data.
is_non_working_day = day_type == "Weekend / holiday"
holiday_value = 0
workingday_value = 1 if not is_non_working_day else 0

# Keep the model's expected input feature names and order.
prediction_values = {
    "hr": int(hour),
    "workingday": int(workingday_value),
    "holiday": int(holiday_value),
    "weekday": int(weekday_mapping[weekday_name]),
    "mnth": int(month),
    "season": int(season_options[selected_season_for_prediction]),
    "yr": 0 if int(prediction_year) == 2011 else 1,
    "weathersit": int(weather_mapping[weather_label]),
    "temp_c": float(temperature),
    "feels_like_c": float(feels_like),
    "humidity_pct": float(humidity),
    "wind_speed": float(wind_speed)
}

if st.button("🚀 Predict Bike Demand", type="primary", use_container_width=True):
    try:
        input_columns = feature_names if feature_names else expected_features
        input_df = pd.DataFrame(
            [[prediction_values[col] for col in input_columns]],
            columns=input_columns
        )

        prediction = float(model.predict(input_df)[0])
        prediction = max(0, round(prediction))

        st.success("Prediction completed!")
        st.metric("Predicted Bike Rides", f"{prediction:,}")

        if prediction >= 300:
            st.success("High demand expected.")
        elif prediction >= 100:
            st.info("Moderate demand expected.")
        else:
            st.warning("Low demand expected.")

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

# ------------------------- FOOTER --------------------------

st.divider()
st.markdown(
    "<div style='text-align:center; color:gray;'>"
    "Bike-Sharing Demand Prediction System | Powered by Streamlit and Machine Learning"
    "</div>",
    unsafe_allow_html=True
)
