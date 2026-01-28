import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# =========================
# Create dummy vibration data (temporary)
# =========================
##time = np.arange(0, 2000)
##vibration = np.sin(0.02 * time) + np.random.normal(0, 0.1, len(time))

##data = pd.DataFrame({
  ##  "time": time,
    ##"vibration": vibration
##})

# =========================
# Normalize
# =========================
scaler = MinMaxScaler()
data["vibration_scaled"] = scaler.fit_transform(data[["vibration"]])

# =========================
# Create LSTM sequences
# =========================
def create_sequences(series, time_steps=100):
    X, y = [], []
    for i in range(len(series) - time_steps):
        X.append(series[i:i + time_steps])
        y.append(series[i + time_steps])
    return np.array(X), np.array(y)

TIME_STEPS = 100
X, y = create_sequences(data["vibration_scaled"].values, TIME_STEPS)

X = X.reshape((X.shape[0], X.shape[1], 1))

print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================
# Plot vibration signal
# =========================
plt.figure(figsize=(8, 4))
plt.plot(data["vibration"])
plt.title("Bearing Vibration Signal")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.show()
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# =========================
# Build LSTM model
# =========================
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(TIME_STEPS, 1)),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

model.summary()

# =========================
# Train model
# =========================
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# =========================
# Predict
# =========================
y_pred = model.predict(X_test)

# Inverse scale
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_inv = scaler.inverse_transform(y_pred)

# =========================
# Plot predictions
# =========================
plt.figure(figsize=(10, 4))
plt.plot(y_test_inv, label="Actual")
plt.plot(y_pred_inv, label="Predicted")
plt.title("LSTM Bearing Vibration Prediction")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.legend()
plt.show()
