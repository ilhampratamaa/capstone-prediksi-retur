import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Prediksi Retur Produk E-Commerce",
    page_icon="📦",
    layout="wide",
)


# Load Model & Metadata
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("model_retur_ecommerce.joblib")
        with open("model_retur_metadata.json", "r") as f:
            metadata = json.load(f)
        return model, metadata
    except Exception as e:
        st.error(f"⚠️ Gagal memuat aset model/metadata: {e}")
        st.stop()


model, metadata = load_assets()
expected_cols = metadata.get(
    "feature_columns", metadata.get("feature_names", [])
)

# Header Utama Aplikasi
st.title("📦 E-Commerce Product Return Request Predictor")
st.markdown(
    "Aplikasi prediksi risiko retur produk pelanggan berbasis **Random"
    " Forest Tuned Model**."
)
st.divider()

# Input Form di Sidebar
st.sidebar.header("📋 Input Data Transaksi Baru")


def user_input_features():
    # Fitur Numerik Utama Sesuai Dataset
    support_contact_count = st.sidebar.number_input(
        "Jumlah Kontak Support (support_contact_count)",
        min_value=0,
        max_value=10,
        value=1,
    )
    customer_rating = st.sidebar.slider(
        "Rating Pelanggan (customer_rating)", 1, 5, 4
    )
    survey_satisfaction_score = st.sidebar.slider(
        "Skor Kepuasan Survei (survey_satisfaction_score)", 1.0, 10.0, 7.0
    )
    warehouse_processing_hours = st.sidebar.number_input(
        "Lama Pemrosesan Gudang (Jam) (warehouse_processing_hours)",
        min_value=0.0,
        max_value=100.0,
        value=12.0,
    )
    order_amount_hike_pct = st.sidebar.slider(
        "Persentase Kenaikan Nilai Pesanan (%) (order_amount_hike_pct)",
        10.0,
        30.0,
        15.0,
    )
    estimated_monthly_spend_usd = st.sidebar.number_input(
        "Estimasi Pengeluaran Bulanan ($) (estimated_monthly_spend_usd)",
        min_value=10.0,
        max_value=1000.0,
        value=300.0,
    )
    locker_distance_km = st.sidebar.number_input(
        "Jarak Locker (km) (locker_distance_km)",
        min_value=0.0,
        max_value=35.0,
        value=3.5,
    )

    # Fitur Kategorikal Utama Sesuai Dataset
    product_category = st.sidebar.selectbox(
        "Kategori Produk (product_category)",
        [
            "Electronics",
            "Fashion",
            "Home & Kitchen",
            "Beauty",
            "Books",
            "Automotive",
            "Grocery",
            "Toys",
            "Office Supplies",
            "Pet Supplies",
            "Sports & Fitness",
            "Health & Personal Care",
        ],
    )
    shipping_method = st.sidebar.selectbox(
        "Metode Pengiriman (shipping_method)",
        ["Standard", "Express", "Same Day", "Economy", "International"],
    )
    payment_method = st.sidebar.selectbox(
        "Metode Pembayaran (payment_method)",
        [
            "Credit Card",
            "Debit Card",
            "Digital Wallet",
            "PayPal",
            "Bank Transfer",
            "Cash on Delivery",
        ],
    )
    customer_segment = st.sidebar.selectbox(
        "Segmen Pelanggan (customer_segment)",
        ["Consumer", "Small Business", "Enterprise", "Premium"],
    )
    delivery_status = st.sidebar.selectbox(
        "Status Pengiriman (delivery_status)",
        ["Delivered", "In Transit", "Delayed", "Failed Delivery"],
    )
    package_size = st.sidebar.selectbox(
        "Ukuran Paket (package_size)",
        ["Small", "Medium", "Large", "Oversized"],
    )

    data = {
        "support_contact_count": support_contact_count,
        "customer_rating": str(customer_rating),
        "survey_satisfaction_score": survey_satisfaction_score,
        "warehouse_processing_hours": warehouse_processing_hours,
        "order_amount_hike_pct": order_amount_hike_pct,
        "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
        "locker_distance_km": locker_distance_km,
        "product_category": product_category,
        "shipping_method": shipping_method,
        "payment_method": payment_method,
        "customer_segment": customer_segment,
        "delivery_status": delivery_status,
        "package_size": package_size,
    }
    df_raw = pd.DataFrame([data])
    return df_raw.reindex(columns=expected_cols, fill_value=np.nan)


input_df = user_input_features()

# Tampilan Ringkasan & Hasil Prediksi
col1, col2 = st.columns(2)
with col1:
    st.subheader("🔍 Data Transaksi Input")
    st.dataframe(input_df.T.astype(str), use_container_width=True)
with col2:
    st.subheader("🎯 Hasil Prediksi Retur")
    if st.button(
        "🚀 Prediksi Sekarang", type="primary", use_container_width=True
    ):
        try:
            prediction = model.predict(input_df)
            prediction_proba = model.predict_proba(input_df)

            # Perbaikan Indexing NumPy Array
            pred = int(prediction[0])
            prob_return = float(prediction_proba[0, 1]) * 100
            st.write("---")
            if pred == 1:
                st.error(
                    "⚠️ **RISIKO TINGGI RETUR** (Probabilitas Retur:"
                    f" {prob_return:.2f}%)"
                )
                st.warning("""
**Rekomendasi Bisnis:**
- Periksa kembali QC produk & kualitas kemasan sebelum dikirim.
- Berikan insentif layanan atau konfirmasi prioritas pengiriman.
""")
            else:
                st.success(
                    "✅ **RISIKO RENDAH RETUR** (Probabilitas Retur:"
                    f" {prob_return:.2f}%)"
                )
                st.info("Transaksi aman untuk diproses ke pengiriman standar.")
        except Exception as err:
            st.error(f"Terjadi kesalahan saat pemrosesan prediksi: {err}")
st.divider()
st.caption(
    "Capstone Project Data Science 2026/2027 | Model: Random Forest"
    " (Hyperparameter Tuned)"
)
