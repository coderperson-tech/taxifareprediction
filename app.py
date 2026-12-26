from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("fare_model.joblib")


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Dubai Taxi Fare Predictor")
st.title("Dubai Taxi Fare Predictor")
st.caption("Estimate a taxi fare in AED from trip details.")

with st.form("fare_inputs"):
    pickup_area = st.selectbox(
        "Pickup area",
        [
            "Dubai Airport",
            "Al Barsha",
            "Business Bay",
            "Deira",
            "Downtown Dubai",
            "Dubai Marina",
            "Jumeirah Village Circle",
        ],
    )
    time_of_day = st.selectbox(
        "Time of day", ["Daytime", "Morning peak", "Evening peak", "Night"]
    )
    booking_method = st.selectbox("Booking method", ["Street", "App"])
    distance_km = st.number_input("Distance (km)", min_value=0.1, value=5.0, step=0.5)
    trip_duration_min = st.number_input(
        "Trip duration (minutes)", min_value=1.0, value=15.0, step=1.0
    )
    waiting_time_min = st.number_input(
        "Waiting time (minutes)", min_value=0.0, value=2.0, step=1.0
    )
    toll_gates = st.number_input("Toll gates", min_value=0, value=0, step=1)
    passengers = st.number_input("Passengers", min_value=1, value=1, step=1)
    submitted = st.form_submit_button("Estimate fare")

if submitted:
    trip = pd.DataFrame(
        [
            {
                "pickup_area": pickup_area,
                "time_of_day": time_of_day,
                "booking_method": booking_method,
                "distance_km": distance_km,
                "trip_duration_min": trip_duration_min,
                "waiting_time_min": waiting_time_min,
                "toll_gates": toll_gates,
                "passengers": passengers,
            }
        ]
    )
    model = load_model()
    fare = float(model.predict(trip)[0])
    st.metric("Estimated fare", f"AED {fare:,.2f}")
    st.caption("Estimate only; actual fares may differ, especially for unusual trips.")
