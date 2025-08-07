
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from predictor import predict_with_model

st.set_page_config(page_title="Traffic Volume Forecaster", layout="centered")
st.title("🚦 Traffic Volume Forecaster")
st.markdown("Upload hourly traffic data to forecast future traffic volume using LSTM, XGBoost, or ARIMA models.")

uploaded_file = st.file_uploader("📤 Upload your traffic data CSV", type=["csv"])
model_choice = st.selectbox("🧠 Choose a prediction model", ("LSTM", "XGBoost", "ARIMA"))

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file, parse_dates=["date_time"])
        st.success("✅ File uploaded successfully!")

        st.subheader("📄 Uploaded Data Preview")
        st.write(data.head())

        if st.button("🚀 Predict Traffic Volume"):
            forecast_df = predict_with_model(data, model_choice)
            st.subheader("📈 Forecast Results")
            st.line_chart(forecast_df.set_index("date_time")["predicted_volume"])
            st.subheader("📥 Forecast Table")
            st.dataframe(forecast_df)
    except Exception as e:
        st.error(f"❌ Error processing file: {e}")
