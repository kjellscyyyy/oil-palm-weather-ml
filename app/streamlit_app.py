import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

# Sunnah
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
# Tapi kita akan langsung panggil model, ngak perlu import fungsi

# Konfigurasi halaman
st.set_page_config(page_title="Prediksi Curah Hujan Sawit", layout="centered")
st.title("🌴 Prediksi Curah Hujan untuk Kebun Sawit")
st.markdown("Masukkan data cuaca yang diperkirakan untuk bulan depan, lalu dapatkan prediksi curah hujan.")

# Load model 
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'rainfall_model.pkl')
    cols_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'feature_columns.txt')
    
    if not os.path.exists(model_path) or not os.path.exists(cols_path):
        st.error("klo gk nemu")
        st.stop()
    
    model = joblib.load(model_path)
    with open(cols_path, 'r') as f:
        feature_cols = f.read().split(',')
    return model, feature_cols

model, feature_cols = load_model()

# Layout input 
col1, col2 = st.columns(2)

with col1:
    temp = st.number_input("🌡️ Suhu rata-rata (°C)", value=27.0, step=0.1, format="%.1f")
    humidity = st.number_input("💧 Kelembaban relatif (%)", value=85.0, step=1.0, format="%.1f")
    month = st.selectbox("📅 Bulan", range(1, 13), format_func=lambda x: f"Bulan {x}")

with col2:
    lag1 = st.number_input("🌧️ Curah hujan bulan lalu (mm)", value=150.0, step=1.0, format="%.1f")
    lag2 = st.number_input("🌧️ Curah hujan 2 bulan lalu (mm)", value=140.0, step=1.0, format="%.1f")
    roll3 = st.number_input("📊 Rata-rata 3 bulan terakhir (mm)", value=145.0, step=1.0, format="%.1f")


st.subheader("Cek dulu yuk!👩🏻‍🌾")
extra_cols = {}

if 'pressure' in feature_cols:
    extra_cols['pressure'] = st.number_input("🔄 Tekanan permukaan (hPa)", value=1010.0, step=0.1)
if 'windspeed' in feature_cols:
    extra_cols['windspeed'] = st.number_input("💨 Kecepatan angin (m/s)", value=3.5, step=0.1)
if 'solar_radiation' in feature_cols:
    extra_cols['solar_radiation'] = st.number_input("☀️ Radiasi matahari (MJ/m²/hari)", value=18.0, step=0.1)

# Pencetan prediksi
if st.button("🔮 Prediksi Curah Hujan"):
    # Dicksyioneri
    data_dict = {
        'temperature': temp,
        'humidity': humidity,
        'rainfall_lag1': lag1,
        'rainfall_lag2': lag2,
        'rainfall_roll3': roll3
    }
    
    # Fitur tambahan
    for key, val in extra_cols.items():
        data_dict[key] = val
    
    # DataFrame
    data = pd.DataFrame([data_dict])
    
    # Encoding 
    for m in range(1, 13):
        data[f'month_{m}'] = 1 if month == m else 0
    
    for col in feature_cols:
        if col not in data.columns:
            data[col] = 0
    
    # Urutan kolom sesuai feature_cols
    data = data[feature_cols]
    
    # Prediksi
    pred = model.predict(data)[0]
    
    # Tampilan hasil
    st.success(f"### 🌧️ Prediksi curah hujan: **{pred:.2f} mm**")
    
    # Rekomendasi dr gwch
    if pred > 200:
        st.warning("🌊 Hujan tinggi (>200 mm). Jangan ditumpuk sawit kita. Kelen ati-ati lah.")
    elif pred < 50:
        st.info("🏝️ Hujan rendah (<50 mm). Siap-siap bikin irigasi. Pantau terus soil moisturenya yh wak.")
    else:
        st.info("❤️ Kondisi normal. Kegiatan kebun boleh lanjut nich.")