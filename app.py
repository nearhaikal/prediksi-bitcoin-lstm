import re
import numpy as np
import streamlit as st
import tensorflow as tf

# ====== ISI DARI COLAB (hasil print scaler) ======
DATA_MIN = 4.230000019073486
DATA_MAX = 67559.0
# =================================================

LOOKBACK = 30

st.set_page_config(page_title="Prediksi Harga Bitcoin", page_icon="₿")

@st.cache_resource
def muat_model():
    import keras
    from keras.layers import Dense

    # Model dari Colab (Keras baru) menyimpan pengaturan 'quantization_config'
    # yang tidak dikenal Keras lama. Pengaturan ini dibuang saat memuat model.
    init_asli = Dense.__init__

    def init_baru(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        init_asli(self, *args, **kwargs)

    Dense.__init__ = init_baru

    return keras.models.load_model("model_lstm_bitcoin.keras", compile=False)

model = muat_model()

st.title("Prediksi Harga Bitcoin dengan LSTM")
st.write(
    "Masukkan **30 harga penutupan (Close) Bitcoin harian** secara berurutan, "
    "dari yang paling lama sampai yang paling baru. Model akan memprediksi "
    "harga penutupan hari berikutnya."
)

contoh = (
    "42000, 42150, 41900, 42300, 42500, 42450, 42700, 42900, 43100, 43000, "
    "43250, 43400, 43300, 43600, 43800, 43700, 43950, 44100, 44000, 44250, "
    "44400, 44350, 44600, 44800, 44700, 44950, 45100, 45000, 45250, 45400"
)

teks = st.text_area(
    "Harga penutupan 30 hari terakhir (USD), pisahkan dengan koma, spasi, atau baris baru:",
    value=contoh,
    height=160,
)

if st.button("Prediksi Harga"):
    bagian = [b for b in re.split(r"[,\s;]+", teks.strip()) if b]
    try:
        harga = np.array([float(b) for b in bagian], dtype="float32")
    except ValueError:
        st.error("Ada nilai yang bukan angka. Gunakan angka saja, contoh: 42000.5")
        st.stop()

    if len(harga) != LOOKBACK:
        st.error(f"Jumlah data harus tepat {LOOKBACK}. Saat ini: {len(harga)}.")
        st.stop()

    skala = (harga - DATA_MIN) / (DATA_MAX - DATA_MIN)
    x = skala.reshape(1, LOOKBACK, 1)
    hasil_skala = model.predict(x, verbose=0)[0, 0]
    prediksi = hasil_skala * (DATA_MAX - DATA_MIN) + DATA_MIN

    st.success(f"Prediksi harga penutupan hari berikutnya: **${prediksi:,.2f}**")
    st.metric("Harga terakhir yang dimasukkan", f"${harga[-1]:,.2f}",
              delta=f"{prediksi - harga[-1]:,.2f}")
    st.line_chart(np.append(harga, prediksi))
    st.caption("Titik terakhir pada grafik adalah hasil prediksi.")