
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Bike Sharing Prediction",
    page_icon="🚲",
    layout="wide"
)


# ==========================================
# TEMA ORANYE, PINK, DAN UNGU
# ==========================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background: linear-gradient(
        135deg,
        #FFF5EC 0%,
        #FFF0F6 50%,
        #F5EEFF 100%
    );
}

/* Judul */
h1 {
    color: #743B91 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #A34D91 !important;
}

/* Teks */
p, label, .stMarkdown {
    color: #51445A;
}

/* Tombol */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(
        90deg,
        #FF914D,
        #F46A9B,
        #A66AE8
    );
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 600;
    transition: 0.3s;
}

/* Efek hover tombol */
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border: none;
    filter: brightness(1.08);
    transform: translateY(-2px);
}

/* Form */
[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.85);
    padding: 25px;
    border: 1px solid #F3D5E9;
    border-radius: 18px;
}

/* Input dan select */
.stSelectbox, .stSlider {
    margin-bottom: 10px;
}

/* Hasil prediksi */
[data-testid="stAlert"] {
    border-radius: 14px;
}

/* Garis pemisah */
hr {
    border-color: #E9CDEB;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. MEMUAT MODEL DAN PREPROCESSING
# ==========================================

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"

rf_model = joblib.load(MODEL_DIR / "random_forest_model.joblib")
encoder = joblib.load(MODEL_DIR / "onehot_encoder.joblib")
feature_names = joblib.load(MODEL_DIR / "feature_names.joblib")

# ==========================================
# 3. JUDUL APLIKASI
# ==========================================

st.title("🚲 Bike Sharing Prediction")

st.write(
    "Prediksi jumlah penyewaan sepeda per jam "
    "menggunakan algoritma Random Forest Regressor."
)

st.divider()

# ==========================================
# 4. FORM INPUT PENGGUNA
# ==========================================

st.subheader("Masukkan Kondisi Penyewaan Sepeda")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        season = st.selectbox(
            "Musim",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "Spring",
                2: "Summer",
                3: "Fall",
                4: "Winter"
            }[x]
        )

        yr = st.selectbox(
            "Tahun",
            options=[0, 1],
            format_func=lambda x: {
                0: "2011",
                1: "2012"
            }[x]
        )

        mnth = st.selectbox(
            "Bulan",
            options=list(range(1, 13)),
            format_func=lambda x: [
                "Januari", "Februari", "Maret",
                "April", "Mei", "Juni",
                "Juli", "Agustus", "September",
                "Oktober", "November", "Desember"
            ][x - 1]
        )

        hr = st.slider(
            "Jam",
            min_value=0,
            max_value=23,
            value=12
        )

        weekday = st.selectbox(
            "Hari",
            options=list(range(7)),
            format_func=lambda x: [
                "Minggu", "Senin", "Selasa",
                "Rabu", "Kamis", "Jumat", "Sabtu"
            ][x]
        )

    with col2:
        holiday = st.selectbox(
            "Hari Libur",
            options=[0, 1],
            format_func=lambda x: "Ya" if x == 1 else "Tidak"
        )

        workingday = st.selectbox(
            "Hari Kerja",
            options=[0, 1],
            format_func=lambda x: "Ya" if x == 1 else "Tidak"
        )

        weathersit = st.selectbox(
            "Kondisi Cuaca",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "Cerah / Sedikit Berawan",
                2: "Berkabut / Berawan",
                3: "Hujan atau Salju Ringan",
                4: "Hujan atau Salju Lebat"
            }[x]
        )

        temp = st.slider(
            "Suhu (Normalized)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

        hum = st.slider(
            "Kelembapan (Normalized)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

        windspeed = st.slider(
            "Kecepatan Angin (Normalized)",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.01
        )

    submitted = st.form_submit_button(
        "Prediksi Jumlah Penyewaan Sepeda"
    )

# ==========================================
# 5. PROSES PREDIKSI
# ==========================================

if submitted:

    # Data input awal
    input_data = pd.DataFrame([{
        "season": season,
        "yr": yr,
        "mnth": mnth,
        "hr": hr,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weathersit,
        "temp": temp,
        "hum": hum,
        "windspeed": windspeed
    }])

    # Memisahkan fitur kategorikal
    categorical_data = input_data[
        ["season", "weathersit"]
    ]

    # One-Hot Encoding
    encoded_data = encoder.transform(categorical_data)

    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out(
            ["season", "weathersit"]
        )
    )

    # Fitur numerik
    numerical_df = input_data[
        [
            "yr",
            "holiday",
            "workingday",
            "temp",
            "hum",
            "windspeed"
        ]
    ].copy()

    # Cyclical Encoding
    numerical_df["hr_sin"] = np.sin(
        2 * np.pi * input_data["hr"] / 24
    )

    numerical_df["hr_cos"] = np.cos(
        2 * np.pi * input_data["hr"] / 24
    )

    numerical_df["mnth_sin"] = np.sin(
        2 * np.pi * input_data["mnth"] / 12
    )

    numerical_df["mnth_cos"] = np.cos(
        2 * np.pi * input_data["mnth"] / 12
    )

    numerical_df["weekday_sin"] = np.sin(
        2 * np.pi * input_data["weekday"] / 7
    )

    numerical_df["weekday_cos"] = np.cos(
        2 * np.pi * input_data["weekday"] / 7
    )

    # Menggabungkan fitur hasil preprocessing
    final_input = pd.concat(
        [numerical_df, encoded_df],
        axis=1
    )

    # Menyesuaikan urutan fitur dengan saat training
    final_input = final_input.reindex(
        columns=feature_names
    )

    # Prediksi menggunakan Random Forest
    prediction = rf_model.predict(final_input)[0]

    # Menampilkan hasil
    st.divider()
    st.subheader("Hasil Prediksi")

    st.success(
        f"Perkiraan jumlah penyewaan sepeda: "
        f"{max(0, round(prediction))} sepeda"
    )

    st.caption(
        "Hasil merupakan estimasi jumlah penyewaan sepeda "
        "dalam satu jam berdasarkan model Random Forest Regressor."
    )
