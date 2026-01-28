import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# =========================
# Load NASA CMAPSS FD001
# =========================
columns = [
    "engine_id", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]

data = pd.read_csv(
    "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

print("Data loaded:", data.shape)

# =========================
# Compute RUL
# =========================
max_cycles = data.groupby("engine_id")["cycle"].max().reset_index()
max_cycles.columns = ["engine_id", "max_cycle"]
data = data.merge(max_cycles, on="engine_id")
data["RUL"] = data["max_cycle"] - data["cycle"]

# =========================
# Select sensor & normalize
# =========================
sensor_col = "sensor_2"
scaler = MinMaxScaler()
data[sensor_col] = scaler.fit_transform(data[[sensor_col]])

# =========================
# Create sequences
# =========================
def create_sequences(df, time_steps=50):
    X, y = [], []
    for engine_id in df["engine_id"].unique():
        engine_data = df[df["engine_id"] == engine_id]
        values = engine_data[sensor_col].values
        rul = engine_data["RUL"].values

        for i in range(len(values) - time_steps):
            X.append(values[i:i + time_steps])
            y.append(rul[i + time_steps])

    return np.array(X), np.array(y)

TIME_STEPS = 50
X, y = create_sequences(data, TIME_STEPS)
X = X.reshape((X.shape[0], X.shape[1], 1))

print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# =========================
# LSTM Model
# =========================
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(TIME_STEPS, 1)),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")
model.summary()


history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)


model.save("lstm_rul_fd001.h5")
print("Model saved!")


y_pred = model.predict(X_test)

# =========================
# Plot RUL prediction
# =========================
plt.figure(figsize=(10, 4))
plt.plot(y_test, label="Actual RUL")
plt.plot(y_pred, label="Predicted RUL")
plt.title("LSTM Remaining Useful Life Prediction (FD001)")
plt.xlabel("Time")
plt.ylabel("RUL")
plt.legend()
plt.show()

# =========================
# RMSE Evaluation
# =========================
from sklearn.metrics import mean_squared_error

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)

from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)


