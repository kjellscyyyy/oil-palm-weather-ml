import joblib
import pandas as pd
import numpy as np
import os


# Load model 
model = joblib.load("models/rainfall_model.pkl")
with open("models/feature_columns.txt", "r") as f:
    feature_cols = f.read().split(",")

def predict_rainfall(temp, humidity, month, lag1, lag2, roll3,
                     pressure=None, windspeed=None, solar_radiation=None):
    """
    Prediksi curah hujan bulanan.
    Parameter:
        temp : suhu rata-rata bulanan (°C)
        humidity : kelembaban relatif (%)
        month : bulan (1-12)
        lag1 : curah hujan bulan sebelumnya (mm)
        lag2 : curah hujan 2 bulan sebelumnya (mm)
        roll3 : rata-rata curah hujan 3 bulan sebelumnya (mm)
        pressure : tekanan permukaan (hPa) - opsional
        windspeed : kecepatan angin (m/s) - opsional
        solar_radiation : radiasi matahari (MJ/m²/hari) - opsional
    """
    # Dicksyoneri
    data_dict = {
        'temperature': temp,
        'humidity': humidity,
        'rainfall_lag1': lag1,
        'rainfall_lag2': lag2,
        'rainfall_roll3': roll3
    }
    
    # Fitur opsyionel klo maw
    if pressure is not None:
        data_dict['pressure'] = pressure
    if windspeed is not None:
        data_dict['windspeed'] = windspeed
    if solar_radiation is not None:
        data_dict['solar_radiation'] = solar_radiation
    
    # DataFrame
    data = pd.DataFrame([data_dict])
    
    # Encode
    for m in range(1, 13):
        data[f'month_{m}'] = 1 if month == m else 0
    
    for col in feature_cols:
        if col not in data.columns:
            data[col] = 0
    
    data = data[feature_cols]
    
    # Prediksi
    pred = model.predict(data)[0]
    return pred

if __name__ == "__main__":
  
    hasil = predict_rainfall(27, 85, 6, 150, 140, 145)
    print(f"🌧️ Prediksi curah hujan: {hasil:.2f} mm")