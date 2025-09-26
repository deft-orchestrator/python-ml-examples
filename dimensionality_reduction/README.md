# Dimensionality Reduction Examples

Folder ini berisi contoh implementasi teknik **dimensionality reduction** untuk mengurangi jumlah fitur dalam dataset sambil mempertahankan informasi penting.

## 📋 Daftar Contoh

### 1. PCA dan t-SNE pada Dataset Digit (`dimensionality_reduction.py`)
**Mengurangi dimensi dari 64 (gambar 8x8) menjadi 2 atau 3 untuk visualisasi dan analisis.**

- **Dataset**: Handwritten Digits dataset
- **Metode**: Principal Component Analysis (PCA), t-Distributed Stochastic Neighbor Embedding (t-SNE)
- **Features**: 64 fitur (nilai piksel).
- **Tujuan**: Visualisasi, kompresi data, dan evaluasi dampak pada performa klasifikasi.

**Key Learning Points:**
- ✅ Memahami konsep explained variance pada PCA.
- ✅ Menentukan jumlah komponen optimal.
- ✅ Perbedaan antara PCA (linear) dan t-SNE (non-linear).
- ✅ Visualisasi data berdimensi tinggi dalam ruang 2D.
- ✅ Menganalisis trade-off antara reduksi dimensi dan performa model.
- ✅ Rekonstruksi data dari ruang berdimensi rendah.

```bash
# Run example
python dimensionality_reduction.py
```

## 🎯 Dimensionality Reduction Fundamentals

Teknik ini digunakan untuk mengubah data dari ruang berdimensi tinggi ke ruang berdimensi lebih rendah.

### Manfaat:
- **Visualisasi**: Memungkinkan visualisasi data berdimensi tinggi dalam 2D atau 3D.
- **Efisiensi**: Mengurangi waktu training dan kebutuhan memori.
- **Noise Reduction**: Dapat menghilangkan fitur yang tidak relevan atau redundan.
- **Mengatasi "Curse of Dimensionality"**: Meningkatkan performa model pada beberapa kasus.

### Metode Utama:
- **PCA (Principal Component Analysis)**: Teknik linear yang menemukan arah (principal components) dengan varians maksimum. Cepat dan dapat diinterpretasikan.
- **t-SNE (t-Distributed Stochastic Neighbor Embedding)**: Teknik non-linear yang sangat baik untuk visualisasi, berfokus pada menjaga struktur lokal data.

---
**Next Steps**: Lanjut ke [anomaly_detection](../anomaly_detection/) untuk belajar cara mendeteksi data yang tidak biasa.