
import streamlit as st
import pandas as pd
import joblib
import os

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SuperKart Sales Prediction",
    page_icon="🛒",
    layout="centered"
)

# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "superkart_sales_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# ============================================================
# APPLICATION TITLE
# ============================================================

st.title("🛒 SuperKart Sales Prediction")

st.write(
    "Enter the product and store details below to predict "
    "the expected product-store sales."
)

st.divider()

# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("Product Information")

product_weight = st.number_input(
    "Product Weight",
    min_value=0.0,
    value=12.0,
    step=0.1
)

product_sugar_content = st.selectbox(
    "Product Sugar Content",
    ["Low Fat", "Regular"]
)

product_allocated_area = st.number_input(
    "Product Allocated Area",
    min_value=0.0,
    value=0.05,
    step=0.01
)

product_type = st.text_input(
    "Product Type",
    value="FD"
)

product_mrp = st.number_input(
    "Product MRP",
    min_value=0.0,
    value=150.0,
    step=1.0
)

st.subheader("Store Information")

store_id = st.text_input(
    "Store ID",
    value="OUT049"
)

store_establishment_year = st.number_input(
    "Store Establishment Year",
    min_value=1900,
    max_value=2100,
    value=1999,
    step=1
)

store_size = st.selectbox(
    "Store Size",
    ["Small", "Medium", "High"]
)

store_location_city_type = st.selectbox(
    "Store Location City Type",
    ["Tier 1", "Tier 2", "Tier 3"]
)

store_type = st.selectbox(
    "Store Type",
    [
        "Grocery Store",
        "Supermarket Type1",
        "Supermarket Type2",
        "Supermarket Type3"
    ]
)

# ============================================================
# PREDICTION
# ============================================================

if st.button("Predict Product-Store Sales"):

    input_data = pd.DataFrame({
        "Product_Weight": [product_weight],
        "Product_Sugar_Content": [product_sugar_content],
        "Product_Allocated_Area": [product_allocated_area],
        "Product_Type": [product_type],
        "Product_MRP": [product_mrp],
        "Store_Id": [store_id],
        "Store_Establishment_Year": [store_establishment_year],
        "Store_Size": [store_size],
        "Store_Location_City_Type": [store_location_city_type],
        "Store_Type": [store_type]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Product-Store Sales: {prediction:,.2f}"
    )

    st.info(
        "The prediction is generated using the Tuned Random Forest "
        "model selected during the model evaluation stage."
    )

# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.subheader("Model Information")

st.write("**Final Model:** Tuned Random Forest")
st.write("**R²:** 0.9319")
st.write("**RMSE:** 278.78")
st.write("**MAE:** 105.47")

st.caption(
    "The model demonstrates strong overall predictive performance; "
    "individual predictions may have larger errors."
)
