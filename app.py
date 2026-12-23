import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Retur Produk E-Commerce",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource
def load_assets():
    model = joblib.load('model_retur_ecommerce.joblib')
    with open('model_retur_metadata.json', 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    return model, metadata

try:
    model, metadata = load_assets()
except Exception as e:
    st.error(
        "⚠️ Gagal memuat aset model/metadata. "
        f"Pastikan file tersimpan di direktori utama. Detail Error: {e}"
    )
    st.stop()

expected_cols = metadata.get('feature_columns') or metadata.get('feature_names') or []
if not expected_cols:
    st.error("⚠️ Daftar fitur di 'model_retur_metadata.json' kosong.")
    st.stop()

st.title("📦 E-Commerce Product Return Request Predictor")
st.markdown(
    "Aplikasi prediksi risiko retur produk pelanggan berbasis "
    "**Random Forest Tuned Model** (Akurasi: 90.04%, F1-Score: 77.71%)."
)
st.divider()

st.sidebar.header("📋 Input Data Transaksi Baru")

def user_input_features():
    product_price = st.sidebar.number_input("Harga Produk (Rp / $)", min_value=1.0, max_value=5000.0, value=150.0)
    shipping_cost = st.sidebar.number_input("Biaya Pengiriman", min_value=0.0, max_value=500.0, value=25.0)
    discount_percent = st.sidebar.slider("Persentase Diskon (%)", 0, 100, 10)
    account_age_months = st.sidebar.number_input("Umur Akun Pelanggan (Bulan)", min_value=0, max_value=120, value=12)
    customer_age = st.sidebar.number_input("Usia Pelanggan (Tahun)", min_value=17, max_value=90, value=30)
    rating = st.sidebar.slider("Rating Pelanggan (1-5)", 1, 5, 4)
    product_category = st.sidebar.selectbox(
        "Kategori Produk",
        ['Electronics', 'Fashion', 'Home & Living', 'Beauty', 'Books', 'Sports']
    )
    payment_method = st.sidebar.selectbox(
        "Metode Pembayaran",
        ['Credit Card', 'E-Wallet', 'Bank Transfer', 'COD']
    )
    shipping_speed = st.sidebar.selectbox(
        "Kecepatan Pengiriman",
        ['Standard', 'Express', 'Same Day']
    )

    data = {
        'product_price': product_price,
        'shipping_cost': shipping_cost,
        'discount_percent': discount_percent,
        'account_age_months': account_age_months,
        'customer_age': customer_age,
        'rating': rating,
        'product_category': product_category,
        'payment_method': payment_method,
        'shipping_speed': shipping_speed
    }
    df_raw = pd.DataFrame([data])
    return df_raw.reindex(columns=expected_cols, fill_value=np.nan)

input_df = user_input_features()

col1, col2 = st.columns(2)

with col1:
    st.subheader("🔍 Data Transaksi Input")
    st.dataframe(input_df.T.astype(str), use_container_width=True)

with col2:
    st.subheader("🎯 Hasil Prediksi Retur")
    if st.button("🚀 Prediksi Sekarang", type="primary", use_container_width=True):
        try:
            prediction = model.predict(input_df)
            prediction_proba = model.predict_proba(input_df)

            pred = int(prediction[0])
            prob_return = float(prediction_proba[0][1]) * 100

            st.divider()
            if pred == 1:
                st.error(f"⚠️ **RISIKO TINGGI RETUR** (Probabilitas Retur: {prob_return:.2f}%)")
                st.warning(
                    "**Rekomendasi Bisnis:**\n"
                    "- Periksa kembali QC produk & kualitas kemasan sebelum dikirim.\n"
                    "- Berikan voucher insentif atau diskon pengiriman berikutnya."
                )
            else:
                st.success(f"✅ **RISIKO RENDAH RETUR** (Probabilitas Retur: {prob_return:.2f}%)")
                st.info("Transaksi aman untuk diproses ke pengiriman standar.")
        except Exception as err:
            st.error(f"Terjadi kesalahan saat pemrosesan prediksi: {err}")

st.divider()
st.caption("Capstone Project Data Science 2026/2027 | Model: Random Forest (Hyperparameter Tuned)")
