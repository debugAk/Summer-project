
import pandas as pd
import numpy as np
import joblib
from keras.models import load_model
import warnings
warnings.filterwarnings("ignore")

lstm_model = load_model("lstm_model.h5")
xgb_model = joblib.load("xgb_model.pkl")
arima_model = joblib.load("arima_model.pkl")
lstm_scaler = joblib.load("lstm_scaler.pkl")

def preprocess(data):
    df = data.copy()
    df["hour"] = df["date_time"].dt.hour
    df["dayofweek"] = df["date_time"].dt.dayofweek
    return df

def predict_with_model(data, model_name):
    df = preprocess(data)
    forecast_horizon = 24

    if model_name == "LSTM":
        return predict_lstm(df, forecast_horizon)
    elif model_name == "XGBoost":
        return predict_xgb(df, forecast_horizon)
    elif model_name == "ARIMA":
        return predict_arima(df, forecast_horizon)

def predict_lstm(df, steps):
    scaled = lstm_scaler.transform(df[["traffic_volume"]])
    sequence_length = 24
    recent_sequence = scaled[-sequence_length:]
    X_input = np.reshape(recent_sequence, (1, sequence_length, 1))

    forecasts = []
    current_input = X_input

    for _ in range(steps):
        pred = lstm_model.predict(current_input, verbose=0)[0][0]
        forecasts.append(pred)
        current_input = np.append(current_input[:, 1:, :], [[[pred]]], axis=1)

    forecast_values = lstm_scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()
    return build_forecast_df(df["date_time"], forecast_values, steps)

def predict_xgb(df, steps):
    last_time = df["date_time"].iloc[-1]
    future_dates = pd.date_range(start=last_time + pd.Timedelta(hours=1), periods=steps, freq="H")

    future_df = pd.DataFrame({"date_time": future_dates})
    future_df["hour"] = future_df["date_time"].dt.hour
    future_df["dayofweek"] = future_df["date_time"].dt.dayofweek

    X_future = future_df[["hour", "dayofweek"]]
    y_pred = xgb_model.predict(X_future)

    return pd.DataFrame({
        "date_time": future_df["date_time"],
        "predicted_volume": y_pred
    })

def predict_arima(df, steps):
    y_pred = arima_model.forecast(steps=steps)
    future_dates = pd.date_range(start=df["date_time"].iloc[-1] + pd.Timedelta(hours=1), periods=steps, freq="H")

    return pd.DataFrame({
        "date_time": future_dates,
        "predicted_volume": y_pred
    })

def build_forecast_df(last_dates, predictions, steps):
    future_dates = pd.date_range(start=last_dates.iloc[-1] + pd.Timedelta(hours=1), periods=steps, freq="H")
    return pd.DataFrame({
        "date_time": future_dates,
        "predicted_volume": predictions
    })
