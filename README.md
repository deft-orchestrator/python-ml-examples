# Python Machine Learning Examples Repository

Repository ini berisi kumpulan contoh program Python untuk berbagai metode machine learning menggunakan scikit-learn. Setiap contoh dilengkapi dengan penjelasan, visualisasi, dan evaluasi yang komprehensif.

## 📚 Daftar Isi

### 1. [Classification](./classification/)
- **[Wine Classification dengan Random Forest](./classification/wine_classification.py)**
  - Dataset: Wine recognition (13 fitur kimia, 3 kelas)
  - Metode: Random Forest Classifier
  - Akurasi: ~95-100%
  - Fitur: Feature importance, confusion matrix, classification report

- **[Digit Recognition dengan SVM](./classification/digit_classification.py)**
  - Dataset: Handwritten digits (8x8 pixels, 10 kelas)
  - Metode: Support Vector Machine (RBF kernel)
  - Akurasi: ~95-98%
  - Fitur: Hyperparameter tuning, error analysis, confidence scoring

### 2. [Regression](./regression/)
- **[California Housing Price Prediction](./regression/housing_regression.py)**
  - Dataset: California Housing (8 fitur, harga rumah)
  - Metode: Ridge Regression
  - Performance: R² ~0.6-0.7
  - Fitur: Model comparison, residual analysis, feature scaling

### 3. [Clustering](./clustering/)
- **[Iris Clustering dengan K-Means](./clustering/iris_clustering.py)**
  - Dataset: Iris flowers (4 fitur, 3 spesies)
  - Metode: K-Means Clustering
  - Evaluasi: Silhouette score, Adjusted Rand Index
  - Fitur: Elbow method, cluster analysis, PCA visualization

### 4. [Dimensionality Reduction](./dimensionality_reduction/)
- **[PCA dan t-SNE pada Digits](./dimensionality_reduction/dimensionality_reduction.py)**
  - Dataset: Digits (64D → 2D/3D)
  - Metode: PCA, t-SNE, MDS, Isomap
  - Fitur: Variance analysis, reconstruction quality, visualization

### 5. [Anomaly Detection](./anomaly_detection/)
- **[Isolation Forest dan Multi-Method](./anomaly_detection/anomaly_detection.py)**
  - Dataset: Synthetic + Credit fraud simulation
  - Metode: Isolation Forest, One-Class SVM, LOF
  - Fitur: Multiple dataset testing, performance comparison

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Menjalankan Contoh
```bash
# Classification
python classification/wine_classification.py
python classification/digit_classification.py

# Regression
python regression/housing_regression.py

# Clustering
python clustering/iris_clustering.py

# Dimensionality Reduction
python dimensionality_reduction/dimensionality_reduction.py

# Anomaly Detection
python anomaly_detection/anomaly_detection.py
```

## 📦 Dependencies

```
scikit-learn>=1.3.0
pandas>=1.5.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

## 📁 Struktur Repository

```
ml-examples/
│
├── README.md                          # File ini
├── requirements.txt                   # Dependencies
├── LICENSE                           # MIT License
│
├── classification/
│   ├── README.md                     # Penjelasan classification
│   ├── wine_classification.py        # Wine classification example
│   ├── digit_classification.py       # Digit recognition example
│   └── results/                      # Output images/plots
│
├── regression/
│   ├── README.md                     # Penjelasan regression
│   ├── housing_regression.py         # Housing price prediction
│   └── results/
│
├── clustering/
│   ├── README.md                     # Penjelasan clustering
│   ├── iris_clustering.py            # Iris clustering example
│   └── results/
│
├── dimensionality_reduction/
│   ├── README.md                     # Penjelasan dimensionality reduction
│   ├── dimensionality_reduction.py   # PCA & t-SNE example
│   └── results/
│
├── anomaly_detection/
│   ├── README.md                     # Penjelasan anomaly detection
│   ├── anomaly_detection.py          # Multi-method anomaly detection
│   └── results/
│
├── utils/
│   ├── __init__.py
│   ├── visualization.py              # Utility functions untuk plotting
│   ├── evaluation.py                 # Evaluation metrics
│   └── data_generators.py            # Synthetic data generators
│
├── notebooks/
│   ├── 01_classification_tutorial.ipynb
│   ├── 02_regression_tutorial.ipynb
│   ├── 03_clustering_tutorial.ipynb
│   ├── 04_dimensionality_reduction_tutorial.ipynb
│   └── 05_anomaly_detection_tutorial.ipynb
│
└── docs/
    ├── getting_started.md
    ├── method_comparison.md
    └── best_practices.md
```

## 🎯 Learning Objectives

Setelah menggunakan repository ini, Anda akan memahami:

### Classification
- ✅ Cara memilih algorithm classification yang tepat
- ✅ Hyperparameter tuning dengan GridSearch
- ✅ Evaluasi model dengan berbagai metrics
- ✅ Feature importance analysis
- ✅ Cross-validation techniques

### Regression
- ✅ Linear vs regularized regression (Ridge/Lasso)
- ✅ Residual analysis dan model diagnostics
- ✅ Feature scaling dan preprocessing
- ✅ Model comparison dan selection
- ✅ Prediction intervals

### Clustering
- ✅ Menentukan jumlah cluster optimal
- ✅ Evaluasi clustering tanpa ground truth
- ✅ Interpretasi cluster results
- ✅ Visualization techniques
- ✅ Cluster validation methods

### Dimensionality Reduction
- ✅ PCA untuk variance analysis
- ✅ t-SNE untuk non-linear visualization
- ✅ Memilih jumlah components optimal
- ✅ Impact pada downstream tasks
- ✅ Reconstruction quality assessment

### Anomaly Detection
- ✅ Berbagai approach: isolation, density, boundary
- ✅ Handling imbalanced data
- ✅ Contamination rate tuning
- ✅ Evaluation pada unlabeled data
- ✅ Real-world application scenarios

## 📊 Expected Performance

| Method | Dataset | Metric | Expected Range |
|--------|---------|---------|----------------|
| Random Forest | Wine | Accuracy | 95-100% |
| SVM | Digits | Accuracy | 95-98% |
| Ridge Regression | Housing | R² Score | 0.6-0.7 |
| K-Means | Iris | ARI Score | 0.7-0.9 |
| PCA | Digits | 90% Variance | ~25 components |
| Isolation Forest | Synthetic | F1 Score | 0.7-0.8 |

## 🛠️ Customization

### Mengganti Dataset
```python
# Contoh: menggunakan dataset sendiri
from sklearn.datasets import load_your_data
X, y = load_your_data()

# Atau load dari file
import pandas as pd
df = pd.read_csv('your_dataset.csv')
X = df.drop('target', axis=1).values
y = df['target'].values
```

### Menambah Method Baru
```python
# Contoh: menambah method baru di classification
from sklearn.ensemble import GradientBoostingClassifier

models = {
    'Random Forest': RandomForestClassifier(),
    'SVM': SVC(),
    'Gradient Boosting': GradientBoostingClassifier()  # Method baru
}
```

## 🤝 Contributing

Kontribusi sangat diterima! Silakan:

1. Fork repository ini
2. Buat feature branch (`git checkout -b feature/new-example`)
3. Commit perubahan (`git commit -am 'Add new example'`)
4. Push ke branch (`git push origin feature/new-example`)
5. Buat Pull Request

### Format Kontribusi
- Setiap contoh harus standalone dan self-contained
- Include comprehensive comments dalam bahasa Indonesia
- Provide expected output dan performance metrics
- Add visualization untuk interpretasi results
- Follow existing code style dan naming conventions

## 📄 License

Project ini menggunakan MIT License - lihat file [LICENSE](LICENSE) untuk detail.

## 📞 Support

Jika Anda memiliki pertanyaan atau menemukan issues:

1. Cek [dokumentasi](./docs/) terlebih dahulu
2. Lihat [Issues](https://github.com/deft-orchestrator/ml-examples/issues) yang sudah ada
3. Buat Issue baru dengan template yang sesuai
4. Untuk pertanyaan umum, gunakan [Discussions](https://github.com/username/ml-examples/discussions)

## 🎓 Resources Tambahan

### Scikit-learn Documentation
- [Official Documentation](https://scikit-learn.org/stable/)
- [User Guide](https://scikit-learn.org/stable/user_guide.html)
- [API Reference](https://scikit-learn.org/stable/modules/classes.html)

### Machine Learning Concepts
- [Andrew Ng's Course](https://www.coursera.org/learn/machine-learning)
- [Hands-On ML Book](https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/)
- [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/)

## 🏆 Acknowledgments

- **Scikit-learn team** untuk library yang luar biasa
- **Community contributors** untuk feedback dan improvements
- **Educational institutions** yang menyediakan datasets public

---

**Happy Learning! 🚀📊**

> Repository ini dibuat untuk tujuan edukasi dan pembelajaran machine learning dengan Python. Semua code examples dirancang untuk kemudahan pemahaman dan implementasi praktis.