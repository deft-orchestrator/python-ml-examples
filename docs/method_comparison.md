# Perbandingan Metode Machine Learning

Dokumen ini memberikan perbandingan tingkat tinggi dari berbagai metode yang diimplementasikan dalam repositori ini.

## Tabel Perbandingan Utama

| Kategori | Metode | Kapan Digunakan | Kelebihan | Kekurangan |
| :--- | :--- | :--- | :--- | :--- |
| **Classification** | Random Forest | Dataset tabular, fitur campuran, baseline yang kuat. | Kuat, memberikan feature importance. | Kurang dapat diinterpretasikan, bisa overfit. |
| | SVM | Data berdimensi tinggi, margin pemisahan yang jelas. | Efektif, hemat memori. | Lambat pada dataset besar, sensitif pada kernel. |
| **Regression** | Ridge Regression | Ketika ada multikolinieritas, untuk mencegah overfitting. | Menstabilkan model, mengurangi koefisien. | Tidak melakukan seleksi fitur (koefisien tidak nol). |
| | Lasso Regression | Ketika seleksi fitur otomatis diinginkan. | Dapat menghasilkan model yang lebih sederhana (sparse). | Bisa tidak stabil dengan fitur yang berkorelasi. |
| **Clustering** | K-Means | Cepat, dataset besar, asumsi cluster berbentuk bola. | Sederhana, cepat, dan terukur. | Perlu menentukan jumlah cluster (k), sensitif terhadap outlier. |
| **Dimensionality Reduction** | PCA | Reduksi fitur linear, visualisasi awal, kompresi. | Cepat, dapat diinterpretasikan (komponen). | Hanya menangkap hubungan linear. |
| | t-SNE | Visualisasi data berdimensi tinggi dalam 2D/3D. | Sangat baik dalam menjaga struktur lokal. | Komputasi mahal, outputnya stokastik. |
| **Anomaly Detection** | Isolation Forest | Dataset besar, deteksi cepat. | Cepat, tidak memerlukan penskalaan fitur. | Kurang efektif pada data yang sangat padat. |
| | One-Class SVM | Ketika data normal terdefinisi dengan baik. | Baik dalam menemukan batas yang ketat. | Sensitif terhadap parameter (nu, gamma). |
| | LOF | Ketika anomali ditentukan oleh kepadatan lokal. | Efektif untuk anomali berbasis kepadatan. | Komputasi mahal pada data besar. |

## Skenario Penggunaan

### "Saya ingin memprediksi apakah email adalah spam atau bukan."
- **Rekomendasi**: Mulai dengan **Random Forest** atau **Logistic Regression** sebagai baseline. Jika performanya kurang, coba **SVM**.

### "Saya ingin memprediksi harga sebuah rumah."
- **Rekomendasi**: Gunakan **Ridge Regression** untuk model yang stabil. Coba **Lasso** jika Anda mencurigai banyak fitur tidak relevan.

### "Saya ingin mengelompokkan pelanggan saya ke dalam beberapa segmen."
- **Rekomendasi**: **K-Means** adalah titik awal yang bagus. Gunakan metode Elbow untuk menemukan jumlah segmen yang optimal.

### "Saya ingin mendeteksi transaksi kartu kredit yang mencurigakan."
- **Rekomendasi**: **Isolation Forest** sangat cepat dan efektif. **LOF** bisa lebih baik jika anomali didefinisikan oleh lingkungan sekitarnya.