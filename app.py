import streamlit as st
import pandas as pd
import joblib
import os

# 1. Page Config
st.set_page_config(page_title="Sales Forecasting App", layout="wide")
st.title("📈 Store Sales Prediction")

# --- PATH CONFIGURATION (The only change) ---
# Use "." to look in the current folder (works on Cloud & Local)
MODEL_DIR = "." 
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "pre-proccess.pkl")

# --- CLEAR CACHE BUTTON ---
if st.sidebar.button("Clear Cache & Reset"):
    st.cache_resource.clear()
    st.rerun()

@st.cache_resource
def load_preprocessor():
    if os.path.exists(PREPROCESSOR_PATH):
        return joblib.load(PREPROCESSOR_PATH)
    return None

@st.cache_resource
def load_model(store_id):
    model_path = os.path.join(MODEL_DIR, f"{store_id}.pkl")
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"File found but failed to load: {e}")
            return None
    return None

preprocessor = load_preprocessor()

# 3. User Inputs
st.sidebar.header("Select Store")
available_stores = ['CA_1', 'CA_2', 'CA_3', 'CA_4', 'TX_1', 'TX_2', 'TX_3', 'WI_1', 'WI_2', 'WI_3']
selected_store = st.sidebar.selectbox("Choose a Store ID", available_stores)

st.header("Enter Product Details")
col1, col2, col3 = st.columns(3)

with col1:
    item_category = st.text_input("Item Category", "FOODS")
    item_subcategory = st.selectbox("Item Subcategory", [1, 2, 3])
    item_number = st.number_input("Item Number", 0)
    year = st.number_input("Year", 2011, 2030, 2012)
    month = st.slider("Month", 1, 12, 6)
    day = st.slider("Day", 1, 31, 15)

with col2:
    sell_price = st.number_input("Sell Price", value=1.0)
    wm_yr_wk = st.number_input("(wm_yr_wk)", 1, 53, 27)
    wday = st.slider("Weekday", 1, 7, 1)
    lag_1 = st.number_input("Lag 1 (Sales yesterday)", 0, 763, 1)
    lag_7 = st.number_input("Lag 7 (Sales last week)", 0)

with col3:
    snap = st.selectbox("SNAP Day?", [0, 1])
    is_weekend = st.selectbox("Is Weekend?", [0, 1])
    is_event = st.selectbox("Is Event?", [0, 1])
    event_impact = st.number_input("Event Impact", 0.0)
    event_count = st.selectbox("Event Count", [0, 1, 2])
    price_flag = st.selectbox("Price Flag", [0, 1])
    snap_weekend = st.selectbox("Snap Weekend?", [0, 1])
    wday_x_snap = st.number_input("Event Impact (wday_x_snap)", 0)

# 4. Predict
if st.button("Predict Sales"):
    model_file = os.path.join(MODEL_DIR, f"{selected_store}.pkl")

    if not os.path.exists(model_file):
        st.error(f"❌ ERROR: Model file `{selected_store}.pkl` missing.")
    elif not preprocessor:
        st.error("❌ ERROR: Preprocessor not loaded.")
    else:
        model = load_model(selected_store)
        if model:
            input_data = {
                "wm_yr_wk": [wm_yr_wk], "wday": [wday], "snap": [snap],
                "year": [year], "month": [month], "day": [day],
                "sell_price": [sell_price], "lag_1": [lag_1], "price_flag": [price_flag],
                "lag_7": [lag_7], "snap_weekend": [snap_weekend], "wday_x_snap": [wday_x_snap],
                "is_weekend": [is_weekend], "event_impact": [event_impact],
                "event_count": [event_count], "is_event": [is_event],
                "item_category": [item_category], "item_subcategory": [item_subcategory],
                "item_number": [item_number]
            }
            try:
                X_processed = preprocessor.transform(pd.DataFrame(input_data))
                prediction = model.predict(X_processed)
                final_sales = int(round(prediction[0]))
                st.success(f"💰 Predicted Sales: {final_sales} units")
            except Exception as e:
                st.error(f"Calculation Error: {e}")
        else:
            st.error("❌ Model failed to load.")
