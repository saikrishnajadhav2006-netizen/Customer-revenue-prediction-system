import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.markdown("""
<style>
.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Load models and features
clf_model = joblib.load("classification_model.pkl")
reg_model = joblib.load("regression_model.pkl")
selected_features = joblib.load("features.pkl")

st.set_page_config(page_title="Revenue Predictor", layout="centered")

# Title
st.title("💰 Customer Revenue Prediction System")
st.info("💡 Tip: Higher activity = higher purchase chance")
st.caption("AI-powered purchase & revenue prediction")
st.markdown("Predict if a customer will purchase and estimate revenue")

# ---- INPUT UI ----
st.subheader("📊 Enter User Behavior Data")

col1, col2 = st.columns(2)

with col1:
    timeOnSite = st.number_input("Time on Site (seconds)", min_value=0, value=60)
    pageviews = st.number_input("Pageviews", min_value=0, value=5)
    visitNumber = st.number_input("Visit Number", min_value=1, value=1)

with col2:
    sessionQualityDim = st.number_input("Session Quality", min_value=0, value=1)
    hour = st.slider("Hour of Visit", 0, 23, 12)
    month = st.slider("Month", 1, 12, 6)
    weekday = st.slider("Weekday (0=Mon, 6=Sun)", 0, 6, 2)

# ---- CREATE INPUT DATAFRAME ----
input_data = pd.DataFrame({
    'timeOnSite': [timeOnSite],
    'pageviews': [pageviews],
    'visitNumber': [visitNumber],
    'sessionQualityDim': [sessionQualityDim],
    'hour': [hour],
    'month': [month],
    'weekday': [weekday] 
})

# Ensure correct order
input_data = input_data[selected_features]

# ---- PREDICTION ----
if st.button("🔍 Predict"):

    purchase = clf_model.predict(input_data)[0]
    prob = clf_model.predict_proba(input_data)[0][1]

    st.write(f"📊 Purchase Probability: {round(prob*100,2)}%")

    if purchase == 0:
        st.error("❌ No Purchase Expected")
        st.progress(int(prob*100))

    else:
        revenue = reg_model.predict(input_data)[0]
        st.success("🛒 Purchase Likely!")
        st.metric("💰 Estimated Revenue", f"₹ {round(revenue, 2)}")
        st.progress(int(prob*100))