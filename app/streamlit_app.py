
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_property

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "nestworth_train.csv"

st.set_page_config(
    page_title="NestWorth | Smart Property Insights",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------


st.markdown("""
<style>
    .stApp {
        background: #F7F9FC;
        color: #183746;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Ensure readable text */
    h1, h2, h3, p, label,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #183746 !important;
    }

    /* Hero */
    .hero {
        background: linear-gradient(120deg, #173746, #246477);
        padding: 35px;
        border-radius: 16px;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 38px;
        margin-bottom: 10px;
    }

    .hero p {
        color: #E3F0F3 !important;
        font-size: 16px;
    }

    /* Form container */
    [data-testid="stForm"] {
        background: #FFFFFF;
        padding: 24px;
        border: 1px solid #E1E8EF;
        border-radius: 14px;
    }

    /* Input fields */
    input, textarea {
        color: #183746 !important;
        background-color: #FFFFFF !important;
    }

    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #183746 !important;
    }

    [data-testid="stNumberInput"] button {
        color: #183746 !important;
        background: #F1F5F9 !important;
    }

    /* Buttons */
    div[data-testid="stFormSubmitButton"] button {
        background: #147D70;
        color: #FFFFFF !important;
        border: none;
        border-radius: 9px;
        min-height: 48px;
        font-weight: 650;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #106458;
        color: #FFFFFF !important;
    }

    /* Result cards */
    .result-card {
        background: #FFFFFF;
        padding: 24px;
        border-radius: 14px;
        border: 1px solid #E1E8EF;
        box-shadow: 0 3px 12px rgba(20, 50, 70, 0.05);
        min-height: 125px;
    }

    .result-label {
        color: #64748B !important;
        font-size: 14px;
    }

    .result-value {
        color: #147D70 !important;
        font-size: 30px;
        font-weight: 750;
    }

    .result-note {
        color: #64748B !important;
        font-size: 13px;
    }

    hr {
        border-color: #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)



# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_training_data():
    return pd.read_csv(TRAIN_PATH)


try:
    train_df = load_training_data()
except Exception as e:
    st.error(f"Unable to load training data: {e}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🏠 NestWorth</h1>
    <p>Know your property's worth. Understand its selling potential.</p>
    <p>
        Intelligent property price estimation and
        30-day quick-sale prediction for Pune.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Prediction Tasks", "02")

with col2:
    st.metric("Training Records", "4,000")

with col3:
    st.metric("Property Features", "15")


# --------------------------------------------------
# INPUT HELPERS
# --------------------------------------------------

def numeric_input(column, label, step=1.0):
    values = pd.to_numeric(
        train_df[column], errors="coerce"
    ).dropna()

    minimum = float(values.min())
    maximum = float(values.max())
    default = float(values.median())

    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=min(max(default, minimum), maximum),
        step=step,
        help=f"Training data range: {minimum:g} to {maximum:g}"
    )


def categorical_input(column, label):
    values = sorted(
        train_df[column].dropna().astype(str).unique().tolist()
    )

    if not values:
        values = ["Unknown"]

    return st.selectbox(label, values)


# --------------------------------------------------
# PROPERTY FORM
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">📍 Property Information</div>',
    unsafe_allow_html=True
)

st.write(
    "Provide the property characteristics below to generate "
    "your personalized estimates."
)

with st.form("property_form"):

    st.markdown("**Location and Configuration**")

    col1, col2 = st.columns(2)

    with col1:
        locality = categorical_input("locality", "Locality")
        area_sqft = numeric_input("area_sqft", "Area (sq. ft.)", 50.0)
        bhk = numeric_input("bhk", "Number of BHK")
        bathrooms = numeric_input("bathrooms", "Bathrooms")

    with col2:
        floor = numeric_input("floor", "Property Floor")
        total_floors = numeric_input("total_floors", "Total Building Floors")
        age_years = numeric_input("age_years", "Property Age (years)")
        parking_slots = numeric_input("parking_slots", "Parking Slots")

    st.divider()
    st.markdown("**Location Advantages and Amenities**")

    col3, col4 = st.columns(2)

    with col3:
        metro_km = numeric_input("metro_km", "Distance to Metro (km)", 0.5)
        school_rating = numeric_input(
            "school_rating", "Nearby School Rating", 0.5
        )

    with col4:
        amenities_score = numeric_input(
            "amenities_score", "Amenities Score"
        )
        listing_month = numeric_input(
            "listing_month", "Listing Month"
        )

    st.divider()
    st.markdown("**Property Specifications**")

    col5, col6 = st.columns(2)

    with col5:
        furnishing = categorical_input("furnishing", "Furnishing")
        facing = categorical_input("facing", "Property Facing")

    with col6:
        builder_grade = categorical_input(
            "builder_grade", "Builder Grade"
        )

    submitted = st.form_submit_button(
        "✨ Generate Property Insights",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

if submitted:

    property_data = {
        "area_sqft": area_sqft,
        "bhk": bhk,
        "bathrooms": bathrooms,
        "floor": floor,
        "total_floors": total_floors,
        "age_years": age_years,
        "parking_slots": parking_slots,
        "metro_km": metro_km,
        "school_rating": school_rating,
        "amenities_score": amenities_score,
        "listing_month": listing_month,
        "locality": locality,
        "furnishing": furnishing,
        "facing": facing,
        "builder_grade": builder_grade
    }

    try:
        with st.spinner("Analyzing your property..."):
            result = predict_property(property_data)

        price = result["predicted_price"]
        probability = result["sale_probability"]

        st.divider()

        st.markdown(
            '<div class="section-heading">📊 Your Property Insights</div>',
            unsafe_allow_html=True
        )

        st.success("Property analysis completed successfully.")

        col7, col8 = st.columns(2)

        with col7:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Estimated Market Price</div>
                <div class="result-value">₹ {price:,.2f} Lakh</div>
                <div class="result-note">
                    Model-estimated property value
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col8:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">30-Day Sale Probability</div>
                <div class="result-value">{probability * 100:.2f}%</div>
                <div class="result-note">
                    Estimated probability of sale within 30 days
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Quick-Sale Assessment")

        st.progress(max(0.0, min(1.0, probability)))

        threshold = result["classification_threshold"]

        st.caption(
            f"Classification threshold: {threshold:.2f}"
        )

        if result["likely_to_sell"]:
            st.success(
                "The model classifies this property as likely to sell "
                "within 30 days."
            )
        else:
            st.warning(
                "The model classifies this property as less likely to sell "
                "within 30 days."
            )

        st.caption(
            "This is a model classification, not a guarantee of an actual sale."
        )

        st.markdown("### Property Summary")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:
            st.metric("Locality", locality)

        with summary_col2:
            st.metric("Configuration", f"{int(bhk)} BHK")

        with summary_col3:
            st.metric("Area", f"{area_sqft:,.0f} sq. ft.")

        st.caption(
            "This probability is a model estimate, not a guarantee "
            "that the property will sell within 30 days."
        )

        with st.expander("View submitted property details"):
            st.json(property_data)

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#64748B; padding:15px;">
    <b>NestWorth</b> | Pune Real Estate Intelligence<br>
    <small>
        Machine learning estimates are for informational purposes only.
        Actual market prices and sale outcomes may vary.
    </small>
</div>
""", unsafe_allow_html=True)
