# Anomaly Detection Examples

Folder ini berisi contoh implementasi algoritma **anomaly detection** (juga dikenal sebagai outlier detection) untuk mengidentifikasi titik data yang tidak biasa atau menyimpang.

## 📋 Daftar Contoh

### 1. Deteksi Anomali pada Data Sintetis (`anomaly_detection.py`)
**Mengidentifikasi outlier dalam dataset 2D menggunakan berbagai metode.**

- **Dataset**: Data sintetis yang terdiri dari cluster normal (inliers) dan titik acak (outliers).
- **Metode**: Isolation Forest, One-Class SVM, Local Outlier Factor (LOF).
- **Tujuan**: Membandingkan kemampuan berbagai algoritma dalam memisahkan anomali dari data normal.

**Key Learning Points:**
- ✅ Memahami berbagai pendekatan untuk deteksi anomali (berbasis isolasi, batas, dan kepadatan).
- ✅ Menangani data tanpa label (unsupervised).
- ✅ Menggunakan parameter `contamination` untuk menentukan proporsi anomali yang diharapkan.
- ✅ Mengevaluasi model deteksi anomali menggunakan metrik seperti F1-score dan ROC AUC.
- ✅ Visualisasi decision boundary untuk setiap metode.

```bash
# Run example
python anomaly_detection.py
```

## 🎯 Anomaly Detection Fundamentals

Tugas ini berfokus pada identifikasi item, event, atau observasi yang tidak sesuai dengan pola yang diharapkan dalam sebuah dataset.

### Tipe Anomali:
- **Point Anomaly**: Satu instance data yang anomali terhadap data lainnya.
- **Contextual Anomaly**: Sebuah instance yang anomali dalam konteks tertentu.
- **Collective Anomaly**: Sekumpulan instance data yang secara kolektif anomali.

### Metode Utama:
- **Isolation Forest**: Mengisolasi observasi dengan membangun pohon acak. Anomali lebih mudah diisolasi.
- **One-Class SVM**: Membangun batas di sekitar data normal. Apa pun di luar batas dianggap anomali.
- **Local Outlier Factor (LOF)**: Mengukur deviasi kepadatan lokal suatu titik data terhadap tetangganya.

---
**Selesai!** Anda telah menjelajahi semua kategori utama dalam repositori ini. Coba kembali ke [README utama](../README.md) untuk melihat langkah selanjutnya.