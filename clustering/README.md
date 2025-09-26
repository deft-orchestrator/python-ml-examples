# Clustering Examples

Folder ini berisi contoh implementasi algoritma **clustering** (unsupervised learning) untuk mengelompokkan data berdasarkan kesamaan.

## 📋 Daftar Contoh

### 1. Clustering Bunga Iris (`iris_clustering.py`)
**Mengelompokkan bunga Iris ke dalam spesies berdasarkan fitur morfologis.**

- **Dataset**: Iris dataset (150 samples, 4 features)
- **Metode**: K-Means Clustering
- **Features**: Panjang dan lebar sepal & petal.
- **Target**: 3 spesies (Setosa, Versicolor, Virginica) - digunakan hanya untuk evaluasi.
- **Expected Adjusted Rand Index**: ~0.7-0.9

**Key Learning Points:**
- ✅ Menentukan jumlah cluster optimal dengan Elbow Method dan Silhouette Score.
- ✅ Evaluasi clustering menggunakan metrik internal (Silhouette) dan eksternal (Adjusted Rand Index).
- ✅ Visualisasi hasil clustering menggunakan PCA.
- ✅ Interpretasi karakteristik setiap cluster yang terbentuk.
- ✅ Perbedaan antara unsupervised learning dan supervised learning.

```bash
# Run example
python iris_clustering.py
```

## 🎯 Clustering Fundamentals

Clustering adalah task **unsupervised learning** untuk menemukan grup (cluster) alami dalam data tanpa menggunakan label yang sudah ada sebelumnya.

### Key Concepts:
- **Centroid**: Titik pusat dari sebuah cluster.
- **Inertia**: Jumlah kuadrat jarak dari setiap titik ke centroid clusternya (within-cluster sum of squares).
- **Unsupervised**: Tidak ada label `y` yang digunakan selama training.

### Evaluation Metrics:
- **Silhouette Score**: Mengukur seberapa mirip sebuah objek dengan clusternya sendiri dibandingkan dengan cluster lain. (Nilai lebih tinggi lebih baik).
- **Adjusted Rand Index (ARI)**: Membandingkan hasil clustering dengan label asli (jika tersedia). (Nilai lebih tinggi lebih baik).
- **Calinski-Harabasz Score**: Rasio antara dispersi antar-cluster dan dispersi intra-cluster.

---
**Next Steps**: Lanjut ke [dimensionality_reduction](../dimensionality_reduction/) untuk menyederhanakan data berdimensi tinggi.