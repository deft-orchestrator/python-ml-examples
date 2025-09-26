# Best Practices dalam Machine Learning

Dokumen ini menguraikan beberapa praktik terbaik yang direkomendasikan saat bekerja pada proyek machine learning, seperti yang diilustrasikan dalam repositori ini.

## 1. Struktur Proyek yang Terorganisir
Struktur yang bersih membuat proyek lebih mudah dipelihara dan dipahami.
```
project/
├── data/         # Data mentah dan yang telah diproses
├── notebooks/    # Eksplorasi dan eksperimen (Jupyter)
├── scripts/      # Skrip utama yang dapat dieksekusi
├── src/          # Kode sumber (fungsi utilitas, kelas model)
├── tests/        # Tes unit
├── requirements.txt
└── README.md
```
Repositori ini menggunakan struktur serupa dengan memisahkan contoh berdasarkan kategori (`classification`, `regression`, dll.) dan menyediakan direktori `utils`.

## 2. Gunakan Lingkungan Virtual
Selalu gunakan lingkungan virtual (`venv`, `conda`) untuk setiap proyek untuk mengisolasi dependensi dan memastikan reproduktifitas.
```bash
python -m venv my_project_env
source my_project_env/bin/activate
pip install -r requirements.txt
```

## 3. Preprocessing Data adalah Kunci
- **Feature Scaling**: Selalu skalakan fitur Anda (misalnya, menggunakan `StandardScaler` atau `MinMaxScaler`), terutama untuk algoritma yang sensitif terhadap jarak seperti SVM, K-Means, dan regresi linear.
- **Handling Missing Values**: Tentukan strategi untuk menangani data yang hilang (misalnya, imputasi dengan mean, median, atau metode yang lebih canggih).

## 4. Pisahkan Data dengan Benar
- **Train-Test Split**: Selalu pisahkan data Anda menjadi set pelatihan dan pengujian untuk evaluasi yang tidak bias.
- **Stratification**: Saat melakukan klasifikasi, gunakan `stratify=y` dalam `train_test_split` untuk memastikan proporsi kelas yang sama di kedua set.
- **Cross-Validation**: Gunakan cross-validation (misalnya, `cv=5`) selama hyperparameter tuning untuk evaluasi yang lebih kuat.

## 5. Mulai dengan Baseline yang Sederhana
Jangan langsung melompat ke model yang kompleks. Mulailah dengan model sederhana (seperti Logistic Regression untuk klasifikasi atau Linear Regression untuk regresi) untuk mendapatkan baseline performa.

## 6. Hyperparameter Tuning
Gunakan teknik seperti `GridSearchCV` atau `RandomizedSearchCV` untuk menemukan kombinasi hyperparameter terbaik untuk model Anda secara sistematis.

## 7. Evaluasi Model Secara Menyeluruh
- **Pilih Metrik yang Tepat**: Jangan hanya menggunakan akurasi, terutama pada dataset yang tidak seimbang. Gunakan precision, recall, F1-score, dan ROC AUC untuk klasifikasi. Gunakan MAE, RMSE, dan R² untuk regresi.
- **Analisis Error**: Periksa di mana model Anda membuat kesalahan. Confusion matrix dan analisis residual adalah alat yang sangat baik untuk ini.

## 8. Kode yang Dapat Digunakan Kembali (Reusable)
Abstraksikan fungsionalitas umum ke dalam fungsi atau kelas utilitas, seperti yang dilakukan di direktori `utils/` untuk fungsi visualisasi. Ini mengurangi duplikasi kode dan membuat skrip utama lebih mudah dibaca.

## 9. Dokumentasi dan Komentar
- **Komentari Kode Anda**: Jelaskan "mengapa" di balik keputusan kode Anda, bukan hanya "apa" yang dilakukannya.
- **Gunakan Docstrings**: Dokumentasikan fungsi dan kelas Anda dengan docstrings yang jelas.
- **README yang Informatif**: File `README.md` yang baik adalah pintu gerbang ke proyek Anda.

## 10. Gunakan Kontrol Versi (Git)
Gunakan Git sejak awal untuk melacak perubahan, berkolaborasi, dan kembali ke versi sebelumnya jika terjadi kesalahan. Manfaatkan file `.gitignore` untuk mengecualikan file yang tidak perlu (seperti data besar, cache, atau file lingkungan).