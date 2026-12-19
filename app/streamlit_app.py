
import streamlit as st

st.set_page_config(
    page_title="NestWorth",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 NestWorth")
st.subheader("Pune Housing Price & Quick-Sale Prediction")

st.write(
    "Enter property details to estimate its market value "
    "and probability of sale within 30 days."
)

st.divider()

st.header("Property Details")

col1, col2 = st.columns(2)

with col1:
    locality = st.text_input("Locality")

    area = st.number_input(
        "Area (sq. ft.)",
        min_value=100,
        value=950
    )

    bhk = st.selectbox(
        "Number of BHK",
        [1, 2, 3, 4, 5]
    )

with col2:
    bathrooms = st.selectbox(
        "Number of Bathrooms",
        [1, 2, 3, 4]
    )

    property_age = st.number_input(
        "Property Age (years)",
        min_value=0,
        value=5
    )

    furnishing = st.selectbox(
        "Furnishing",
        ["Unfurnished", "Semi-furnished", "Furnished"]
    )

st.divider()

if st.button("Submit Property Details", type="primary"):

    if not locality.strip():
        st.warning("Please enter a locality.")
    else:
        st.success("Property details captured successfully.")

        st.write({
            "locality": locality,
            "area": area,
            "bhk": bhk,
            "bathrooms": bathrooms,
            "property_age": property_age,
            "furnishing": furnishing
        })

        st.info(
            "Model integration will be enabled after "
            "the final trained models and all required "
            "features are received."
        )
