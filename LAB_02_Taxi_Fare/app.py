from datetime import datetime
import streamlit as st
from models.predict_fare import TaxiFarePredictor

st.set_page_config(page_title="NYC Taxi Fare Predictor", page_icon="🚕", layout="centered")
st.title("NYC Taxi Fare Prediction")
st.caption("Coursework demonstration — estimated fare, not an official taxi quote.")
st.info("The model is trained on historical 2009–2015 data. Current fares, traffic, tolls and surcharges may differ.")

@st.cache_resource
def load_predictor():
    return TaxiFarePredictor("models")

try:
    predictor = load_predictor()
except Exception as exc:
    st.error(f"Trained model files are not available yet. Run `python main.py` first. Details: {exc}")
    st.stop()

LANDMARKS = {
    "Midtown Manhattan": (40.7549, -73.9840),
    "Downtown Manhattan": (40.7130, -74.0060),
    "Central Park": (40.7829, -73.9654),
    "JFK Airport": (40.6413, -73.7781),
    "LaGuardia Airport": (40.7769, -73.8740),
    "Newark Airport": (40.6895, -74.1745),
}
def location_inputs(label, prefix):
    st.subheader(label)
    mode = st.radio(f"{label} input method", ["Coordinates", "Landmark", "Address lookup"], key=f"{prefix}_mode", horizontal=True)
    if mode == "Landmark":
        name = st.selectbox(f"{label} landmark", list(LANDMARKS), key=f"{prefix}_landmark")
        return LANDMARKS[name]
    if mode == "Address lookup":
        address = st.text_input(f"{label} address", key=f"{prefix}_address")
        if st.button(f"Find {label.lower()}", key=f"{prefix}_find"):
            if not address.strip():
                st.warning("Enter an address first.")
            else:
                try:
                    from geopy.geocoders import Nominatim
                    result = Nominatim(user_agent="nyc_taxi_fare_coursework").geocode(address, timeout=10)
                    if result:
                        st.session_state[f"{prefix}_coords"] = (result.latitude, result.longitude)
                    else:
                        st.warning("Address not found. Try a landmark or coordinates.")
                except Exception as exc:
                    st.warning(f"Address lookup unavailable: {exc}")
        return st.session_state.get(f"{prefix}_coords", (40.7549, -73.9840))
    col1, col2 = st.columns(2)
    lat = col1.number_input(f"{label} latitude", min_value=-90.0, max_value=90.0, value=40.7549, format="%.6f", key=f"{prefix}_lat")
    lon = col2.number_input(f"{label} longitude", min_value=-180.0, max_value=180.0, value=-73.9840, format="%.6f", key=f"{prefix}_lon")
    return lat, lon

pickup = location_inputs("Pickup", "pickup")
dropoff = location_inputs("Drop-off", "dropoff")
col1, col2 = st.columns(2)
trip_date = col1.date_input("Pickup date", value=datetime(2014, 6, 15).date())
trip_time = col2.time_input("Pickup time", value=datetime.strptime("17:30", "%H:%M").time())
passengers = st.number_input("Passengers", min_value=1, max_value=6, value=1, step=1)

if st.button("Predict taxi fare", type="primary", use_container_width=True):
    trip = {
        "pickup_latitude": float(pickup[0]), "pickup_longitude": float(pickup[1]),
        "dropoff_latitude": float(dropoff[0]), "dropoff_longitude": float(dropoff[1]),
        "pickup_datetime": datetime.combine(trip_date, trip_time).isoformat(),
        "passenger_count": int(passengers)
    }
    try:
        result = predictor.predict(trip)
        st.metric("Estimated taxi fare", f"${result['estimated_fare']:.2f}")
        st.write(f"Straight-line trip distance: **{result['distance_km']:.2f} km**")
        for warning in result["warning"]:
            st.warning(warning)
        st.caption("This estimate is for educational use only. Actual metered fares may differ.")
    except Exception as exc:
        st.error(f"Could not make prediction: {exc}")
