# ArthaAI

ArthaAI adalah proyek *machine learning* yang dirancang untuk menganalisis kebiasaan pengeluaran pribadi dan memprediksi apakah seorang pengguna mengalami "overbudget" (boros) berdasarkan batas kredit (*credit limit*) dan riwayat transaksi mereka.

## Struktur Proyek
```text
ArthaAI/
├── notebooks/
│   └── ArthaplanAi.ipynb         # Notebook eksperimental asli
├── scripts/
│   ├── train_model.py            # Skrip pelatihan model siap produksi
│   ├── inference.py              # Skrip untuk menjalankan prediksi
│   └── requirements.txt          # Daftar dependensi Python
├── reports/
│   └── model_performance.md      # Laporan dan analisis performa model secara detail
├── models/                       # (Dihasilkan otomatis) Hasil ekspor model dan scaler
└── README.md                     # Dokumentasi proyek
```

## Setup & Instalasi

1. Pastikan Anda telah menginstal Python 3.10+.
2. Buat *virtual environment* (opsional tapi sangat disarankan):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Untuk Windows: .venv\Scripts\activate
   ```
3. Instal dependensi yang diperlukan:
   ```bash
   pip install -r scripts/requirements.txt
   ```

## Cara Penggunaan

### 1. Melatih Model (Training)
Untuk melatih model dari awal menggunakan dataset `main_data.csv`, jalankan perintah berikut:
```bash
python scripts/train_model.py
```
Skrip ini akan memproses data, melatih jaringan saraf tiruan (*neural network*) hingga mencapai ambang batas akurasi 90%, dan mengekspor dua file penting ke dalam folder `models/`:
- `arthaplan_model.keras` (Model *Neural Network*)
- `scaler.pkl` (Parameter normalisasi data)

### 2. Menjalankan Prediksi (Inference)
Untuk memprediksi status pengguna berdasarkan data mereka, Anda dapat menjalankan skrip *inference*. Skrip ini sudah mencakup pengujian bawaan:
```bash
python scripts/inference.py
```
*Catatan: Anda harus menjalankan skrip pelatihan (`train_model.py`) terlebih dahulu agar file model dan scaler dihasilkan.*

Anda juga dapat mengimpor fungsi `prediksi_overbudget` dari `inference.py` langsung ke dalam aplikasi Python lain:

```python
from scripts.inference import prediksi_overbudget

status = prediksi_overbudget(credit_limit=5000000, total_spending=4500000, trx_count=15)
print(status) # Output: "BAHAYA (Overbudget)"
```

## Dokumentasi
Untuk mempelajari lebih dalam mengenai arsitektur dan performa model, silakan lihat [Laporan Performa Model](reports/model_performance.md).
