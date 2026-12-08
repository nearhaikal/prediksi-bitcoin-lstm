# Prediksi Harga Bitcoin dengan LSTM

Aplikasi web sederhana untuk memprediksi **harga penutupan (Close) Bitcoin hari berikutnya** menggunakan model LSTM (Long Short-Term Memory). Antarmuka dibuat dengan [Streamlit](https://streamlit.io), dan model hasil training dari Google Colab dimuat langsung di dalam source code.

> Aplikasi ini dibuat untuk keperluan tugas kuliah (Tugas Besar Part 3) dan **bukan merupakan saran investasi**.

## Fitur

- Input 30 harga penutupan Bitcoin harian (USD) secara berurutan, dari yang paling lama sampai yang paling baru.
- Tombol **Prediksi Harga** untuk menjalankan model.
- Menampilkan prediksi harga hari berikutnya, selisihnya dari harga terakhir, dan grafik.

## Struktur Repository

```
.
├── app.py                      # Kode aplikasi (antarmuka + pemanggilan model)
├── model_lstm_bitcoin.keras    # Model LSTM hasil training di Google Colab
├── requirements.txt            # Daftar library
└── README.md                   # Dokumentasi ini
```

## Tentang Model

| Item | Keterangan |
|---|---|
| Dataset | `btcusd_1-min_data.csv`, diagregasi menjadi data harian |
| Fitur / target | Harga `Close` harian |
| Input model | 30 hari harga Close sebelumnya |
| Output model | Prediksi harga Close hari berikutnya |
| Arsitektur | LSTM (64 unit) → Dropout (0.3) → Dense (16, ReLU) → Dense (1) |
| Normalisasi | `MinMaxScaler` (fit pada data training: min = 4.23, max = 67559.0) |
| Pembagian data | 80% training, 10% validation, 10% testing |
| Format model | `.keras` (TensorFlow/Keras) |

Nilai min dan max di atas dipakai di `app.py` (`DATA_MIN` dan `DATA_MAX`) agar input pengguna dinormalisasi dengan cara yang sama seperti saat training.

## Cara Menjalankan (Windows)

### 1. Persiapan

Pastikan sudah terpasang:

- **Python 3.10** (centang "Add python.exe to PATH" saat instalasi)
- **Git**

### 2. Clone repository

Buka **Command Prompt**, lalu jalankan:

```
git clone https://github.com/nearhaikal/prediksi-bitcoin-lstm.git
cd prediksi-bitcoin-lstm
```

### 3. Buat virtual environment

```
py -3.10 -m venv venv
venv\Scripts\activate
```

Tanda `(venv)` akan muncul di depan baris perintah.

### 4. Pasang library

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Jalankan aplikasi

```
streamlit run app.py
```

Jika muncul pertanyaan email, cukup tekan **Enter**. Browser akan terbuka otomatis di `http://localhost:8501`. Jika tidak, buka alamat tersebut secara manual.

Untuk menghentikan aplikasi, tekan **Ctrl + C** di Command Prompt.

## Cara Menggunakan

1. Buka aplikasi di browser.
2. Isi kotak teks dengan **tepat 30 angka** harga penutupan Bitcoin (USD), dipisahkan koma, spasi, atau baris baru. Contoh:

   ```
   42000, 42150, 41900, 42300, 42500, 42450, 42700, 42900, 43100, 43000,
   43250, 43400, 43300, 43600, 43800, 43700, 43950, 44100, 44000, 44250,
   44400, 44350, 44600, 44800, 44700, 44950, 45100, 45000, 45250, 45400
   ```

3. Klik **Prediksi Harga**.
4. Hasil prediksi akan muncul beserta grafiknya.

## Catatan

- Model dilatih pada data dengan harga tertinggi sekitar **$67.559**. Input yang jauh di atas rentang tersebut dapat menghasilkan prediksi yang kurang akurat.
- Model dibuat dengan TensorFlow 2.21 (Keras 3). Pada `app.py`, fungsi `muat_model()` berisi penyesuaian kecil agar file model dapat dibaca oleh versi Keras yang berbeda. Penyesuaian ini tidak mengubah bobot model maupun hasil prediksi.
- Prediksi harga aset kripto sangat dipengaruhi banyak faktor di luar data harga historis, sehingga hasil model hanya bersifat eksperimen.

## Teknologi

- Python 3.10
- TensorFlow / Keras
- Streamlit
- NumPy

## Pembuat

- Nama: *(MUHAMAD FAHMI HAIKAL)*
- NPM: *(202343501646)*
- Mata kuliah: *(MACHINE LEARNING)*
