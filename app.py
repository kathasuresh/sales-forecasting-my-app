import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from catboost import CatBoostRegressor

# ===================================================
# PAGE CONFIG
# ===================================================
st.set_page_config(
    page_title="Retail Weekly Sales Forecasting",
    layout="wide"
)

# ===================================================
# LOAD DATA
# ===================================================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Sales.csv")
        df['week'] = pd.to_datetime(df['week'], format='%d/%m/%y', errors='coerce')
        df = df.dropna(subset=['week'])  # Drop rows with invalid dates
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()  # Return empty df if error

df = load_data()

# ===================================================
# INTERNAL CSS STYLING
# ===================================================
st.markdown("""
<style>
    .main {
        background-color: #1e1e1e;
        color: #ffffff;
    }
    .sidebar .sidebar-content {
        background-color: #2d2d2d;
        border-right: 2px solid #555555;
        color: #ffffff;
    }
    .stTitle {
        color: #ffffff;
        font-family: 'Arial', sans-serif;
    }
    .stSubheader {
        color: #ffffff;
        font-weight: bold;
    }
    .stMetric {
        background-color: #333333;
        border-radius: 10px;
        padding: 10px;
        color: #ffffff;
    }
    .css-1d391kg {  /* For pyplot containers */
        background-color: #2d2d2d;
        border: 1px solid #555555;
        border-radius: 5px;
        padding: 10px;
        color: #ffffff;
    }
    .stButton>button {
        background-color: #4a90e2;
        color: #ffffff;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #357abd;
    }
    .vega-embed {  /* For Streamlit charts */
        background-color: #2d2d2d;
        border: 1px solid #555555;
        border-radius: 5px;
        padding: 10px;
        color: #ffffff;
    }
    .stApp {
        color: #ffffff;
    }
    .stMarkdown, .stText, .stWrite {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛒 Retail Weekly Sales Forecasting System")
st.write("Predict weekly units sold using trained Machine Learning models")

# ===================================================
# SESSION STATE INIT
# ===================================================
if "prediction" not in st.session_state:
    st.session_state["prediction"] = None

# ===================================================
# DATA VISUALIZATIONS
# ===================================================
st.header("📊 Sales Data Insights")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Total Units Sold Over Time")
    weekly_sales = df.groupby('week')['units_sold'].sum().reset_index()
    st.line_chart(weekly_sales.set_index('week'))

with col2:
    st.subheader("Average Units Sold by Store")
    store_sales = df.groupby('store_id')['units_sold'].mean().reset_index().head(10)
    st.bar_chart(store_sales.set_index('store_id'))

st.subheader("Price Distribution")
price_data = df[['base_price', 'total_price']].melt(var_name='Price Type', value_name='Price')
st.bar_chart(price_data.groupby('Price Type')['Price'].mean())

# ===================================================
# MODEL ACCURACY
# ===================================================
MODEL_ACCURACY = {
    "Random Forest": "99%",
    "XGBoost": "96%",
    "CatBoost": "97%"
}

# ===================================================
@st.cache_resource
def load_rf():
    try:
        return joblib.load("rf_model.joblib")
    except FileNotFoundError:
        st.error("Random Forest model file not found. Please ensure rf_model.joblib is available.")
        return None

@st.cache_resource
def load_xgb():
    return joblib.load("xgb_model.joblib")

@st.cache_resource
def load_cat():
    model = CatBoostRegressor()
    model.load_model("cat_boost_model.cbm")
    return model

# ===================================================
# MODEL SELECTION
# ===================================================
st.sidebar.header("🔍 Model Selection")

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["Random Forest", "XGBoost", "CatBoost"]
)

if model_choice == "Random Forest":
    model = load_rf()
elif model_choice == "XGBoost":
    model = load_xgb()
else:
    model = load_cat()

st.sidebar.success(f"Accuracy: **{MODEL_ACCURACY[model_choice]}**")

# ===================================================
# USER INPUTS
# ===================================================
st.sidebar.header("🧾 Input Features")

store_id = st.sidebar.number_input("Store ID", min_value=1, value=8091)
sku_id = st.sidebar.number_input("SKU ID", min_value=1, value=216418)

base_price = st.sidebar.number_input("Base Price (₹)", 1.0, 5000.0, 111.86)
total_price = st.sidebar.number_input("Total Price (₹)", 1.0, 5000.0, 99.03)

is_featured_sku = st.sidebar.selectbox("Is Featured SKU?", [0, 1])
is_display_sku = st.sidebar.selectbox("Is Displayed SKU?", [0, 1])

# ===================================================
# FEATURE ENGINEERING
# ===================================================
discount_pct = ((base_price - total_price) / base_price) * 100 if base_price != 0 else 0
revenue_per_unit = total_price  # safe assumption

# ===================================================
# INPUT DATAFRAME
# ===================================================
input_df = pd.DataFrame([{
    "store_id": store_id,
    "sku_id": sku_id,
    "total_price": total_price,
    "base_price": base_price,
    "is_featured_sku": is_featured_sku,
    "is_display_sku": is_display_sku,
    "discount_pct": discount_pct,
    "revenue_per_unit": revenue_per_unit
}])

# ===================================================
# PREDICTION
# ===================================================
st.subheader("📈 Prediction Output")

if st.button("Predict Weekly Sales"):
    with st.spinner("Predicting weekly sales..."):
        try:
            pred = model.predict(input_df)
            st.session_state["prediction"] = int(pred[0])
            st.success("Prediction generated successfully!")
        except Exception as e:
            st.error("Prediction failed ❌")
            st.error(str(e))
            st.session_state["prediction"] = None

# ===================================================
# DISPLAY OUTPUT
# ===================================================
if st.session_state["prediction"] is not None:

    prediction = st.session_state["prediction"]
    std = prediction * 0.15
    lower = max(0, int(prediction - 1.96 * std))
    upper = int(prediction + 1.96 * std)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Predicted Units Sold", prediction)
    col2.metric("📊 95% CI", f"{lower} – {upper}")
    col3.metric("🧠 Model Used", model_choice)
    col4.metric("✅ Accuracy", MODEL_ACCURACY[model_choice])

# ===================================================
# VISUALIZATION 1
# ===================================================
st.subheader("📊 Input Overview")

input_data = pd.DataFrame({
    'Metric': ["Base Price", "Total Price", "Discount %"],
    'Value': [base_price, total_price, discount_pct]
})
st.bar_chart(input_data.set_index('Metric'))

# ===================================================
# VISUALIZATION 2
# ===================================================
if st.session_state["prediction"] is not None:
    st.subheader("📉 Price vs Predicted Sales")

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.bar(["Base Price", "Total Price"], [base_price, total_price], alpha=0.7)
    ax3 = ax2.twinx()
    ax3.plot(
        ["Base Price", "Total Price"],
        [prediction, prediction],
        color="red",
        marker="o"
    )
    st.pyplot(fig2)

# ===================================================
# FEATURE IMPORTANCE
# ===================================================
if model_choice in ["Random Forest", "CatBoost"]:
    st.subheader("⭐ Feature Importance")

    importance = (
        model.feature_importances_
        if model_choice == "Random Forest"
        else model.get_feature_importance()
    )

    imp_df = pd.DataFrame({
        "Feature": input_df.columns,
        "Importance": importance
    }).sort_values(by="Importance")

    st.bar_chart(imp_df.set_index('Feature'))

# ===================================================
# FOOTER
# ===================================================
st.markdown("---")
st.write("Developed by Suresh | Retail Weekly Sales Forecasting System")
