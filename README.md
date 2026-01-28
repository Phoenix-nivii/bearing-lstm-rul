# LSTM-Based Remaining Useful Life (RUL) Prediction

This project implements an LSTM-based Remaining Useful Life (RUL) prediction model using NASA's C-MAPSS turbofan engine dataset (FD001).

## Objective
Predict time-to-failure of engines using time-series sensor data to enable predictive maintenance.

## Dataset
- NASA C-MAPSS FD001
- Multiple engines with degradation cycles

## Methodology
- Time-series preprocessing and normalization
- Sliding window sequence generation
- LSTM-based regression model
- Evaluation using RMSE and MAE

## Results
- The predicted RUL closely follows actual degradation trends
- RMSE and MAE demonstrate effective learning of long-term dependencies

## Tech Stack
- Python
- TensorFlow / Keras
- Pandas, NumPy, Scikit-learn
- Matplotlib

## Future Work
- Multi-sensor modeling
- Real-time deployment
- Bearing vibration datasets
