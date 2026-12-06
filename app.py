
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/house_price_model.joblib")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction System")
st.write("Enter your house details to estimate its price.")

st.divider()

# User inputs
area = st.number_input(
    "House Area (Square Feet)",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.selectbox(
    "Number of Bedrooms",
    [1, 2, 3, 4, 5, 6]
)

bathrooms = st.selectbox(
    "Number of Bathrooms",
    [1, 2, 3, 4, 5]
)

age = st.number_input(
    "House Age (Years)",
    min_value=0,
    max_value=100,
    value=5
)

parking = st.selectbox(
    "Parking Spaces",
    [0, 1, 2, 3]
)

location = st.selectbox(
    "Location",
    ["Prime", "Mid-Range", "Suburban"]
)

# Prediction button
if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame([{
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age,
        "parking": parking,
        "location_tier": location
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        "Estimated House Price",
        f"₹{prediction:,.2f}"
    )

    st.info(
        "This is an educational estimate based on a synthetic dataset, "
        "not a verified market valuation."
    )

st.divider()

st.caption("Built using Python, Pandas, Scikit-learn and Streamlit.")
