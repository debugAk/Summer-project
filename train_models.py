
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
import pandas as pd


import warnings
warnings.filterwarnings("ignore")

# Load dataset
df = pd.read_csv("Sample_Traffic_Data.csv", parse_dates=["date_time"])
df.sort_values("date_time", inplace=True)
df["hour"] = df["date_time"].dt.hour
df["dayofweek"] = df["date_time"].dt.dayofweek

# 1. XGBoost
X = df[["hour", "dayofweek"]]
y = df["traffic_volume"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
xgb_model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1)
xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, "xgb_model.pkl")

# 2. ARIMA
arima_model = ARIMA(y, order=(3, 1, 2)).fit()
joblib.dump(arima_model, "arima_model.pkl")

# 3. LSTM
scaler = MinMaxScaler()
scaled_y = scaler.fit_transform(df[["traffic_volume"]])

def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_len = 24
X_seq, y_seq = create_sequences(scaled_y, seq_len)
X_train_lstm, y_train_lstm = X_seq[:-24], y_seq[:-24]

model = Sequential([
    LSTM(50, activation='relu', input_shape=(seq_len, 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train_lstm, y_train_lstm, epochs=10, batch_size=16, verbose=1)
model.save("lstm_model.h5")
joblib.dump(scaler, "lstm_scaler.pkl")
