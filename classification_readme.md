# Classification Examples

Folder ini berisi contoh-contoh implementasi algoritma **classification** menggunakan scikit-learn dengan berbagai dataset dan metode.

## 📋 Daftar Contoh

### 1. Wine Classification (`wine_classification.py`)
**Klasifikasi jenis wine berdasarkan karakteristik kimia**

- **Dataset**: Wine recognition dataset (178 samples, 13 features, 3 classes)
- **Metode**: Random Forest Classifier
- **Features**: 13 karakteristik kimia (alcohol, malic_acid, ash, dll.)
- **Target**: 3 jenis wine (class_0, class_1, class_2)
- **Expected Accuracy**: 95-100%

**Key Learning Points:**
- ✅ Feature importance analysis
- ✅ Cross-validation techniques  
- ✅ Classification report interpretation
- ✅ Confusion matrix visualization
- ✅ Model comparison (RF vs others)

```bash
# Run example
python wine_classification.py

# Expected output:
# - Training/test accuracy
# - Feature importance ranking
# - Confusion matrix
# - Classification report
# - Visualizations
```

### 2. Digit Recognition (`digit_classification.py`)
**Pengenalan digit tulisan tangan (0-9)**

- **Dataset**: Digits dataset (1797 samples, 64 features, 10 classes)
- **Metode**: Support Vector Machine (SVM) dengan RBF kernel
- **Features**: 64 pixel values (8x8 grayscale images)
- **Target**: 10 digit classes (0-9)
- **Expected Accuracy**: 95-98%

**Key Learning Points:**
- ✅ High-dimensional data handling
- ✅ Hyperparameter tuning dengan GridSearchCV
- ✅ Multi-class classification
- ✅ Error analysis dan misclassification patterns
- ✅ Confidence scoring dengan decision functions
- ✅ PCA impact analysis

```bash
# Run example
python digit_classification.py

# Expected output:
# - Model comparison (SVM vs RF vs KNN)
# - Optimal hyperparameters
# - Per-class accuracy analysis
# - Most confused digit pairs
# - Sample misclassifications
```

## 🎯 Classification Fundamentals

### Supervised Learning
Classification adalah supervised learning task dimana kita memprediksi **categorical labels** berdasarkan input features.

### Key Concepts:
1. **Training Set**: Data dengan known labels untuk training
2. **Test Set**: Data untuk evaluasi performance
3. **Features (X)**: Input variables/predictors
4. **Labels (y)**: Target categories/classes
5. **Decision Boundary**: Pemisah antar kelas dalam feature space

### Evaluation Metrics:
- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP) - "How many selected are relevant?"
- **Recall**: TP / (TP + FN) - "How many relevant are selected?"
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)

## 🛠️ Methods Comparison

| Method | Pros | Cons | Best For |
|--------|------|------|----------|
| **Random Forest** | - Robust<br>- Feature importance<br>- Handles overfitting | - Less interpretable<br>- Can overfit with noisy data | Tabular data, mixed features |
| **SVM** | - Effective in high-dim<br>- Memory efficient<br>- Versatile kernels | - Slow on large datasets<br>- No probability estimates | High-dimensional data, clear margins |
| **Logistic Regression** | - Fast<br>- Probabilistic output<br>- No tuning required | - Linear assumptions<br>- Sensitive to outliers | Linear relationships, baseline |
| **K-Nearest Neighbors** | - Simple<br>- No assumptions<br>- Works with small datasets | - Slow prediction<br>- Sensitive to irrelevant features | Small datasets, non-linear |

## 📊 Performance Expectations

### Wine Dataset:
- **Random Forest**: 98-100% accuracy
- **SVM**: 95-98% accuracy  
- **Logistic Regression**: 90-95% accuracy
- **Most Important Features**: Usually alcohol, flavanoids, color_intensity

### Digits Dataset:
- **SVM (RBF)**: 95-98% accuracy
- **Random Forest**: 92-96% accuracy
- **KNN**: 90-95% accuracy
- **Most Confused**: 8↔3, 4↔9, 5↔6

## 🔧 Customization Tips

### Menggunakan Dataset Sendiri:
```python
# Load your own dataset
import pandas as pd
from sklearn.model_selection import train_test_split

# Read data
df = pd.read_csv('your_dataset.csv')
X = df.drop('target_column', axis=1).values
y = df['target_column'].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

### Hyperparameter Tuning:
```python
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

# Grid search
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring='accuracy'
)
```

### Feature Engineering:
```python
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Encode categorical labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Select best features
selector = SelectKBest(score_func=f_classif, k=10)
X_selected = selector.fit_transform(X_scaled, y_encoded)
```

## 🎓 Learning Exercises

### Beginner:
1. Run both examples dan pahami output
2. Ubah test_size dan lihat impact pada accuracy
3. Coba different random_state values

### Intermediate:
1. Tambahkan metode classification baru (Naive Bayes, Decision Tree)
2. Implement manual train-validation-test split
3. Create learning curves untuk different training sizes

### Advanced:
1. Implement ensemble methods (Voting, Stacking)
2. Add feature engineering steps
3. Create custom evaluation metrics
4. Handle class imbalance dengan SMOTE

## 🔍 Troubleshooting

### Common Issues:

**Low Accuracy:**
- Check data quality dan missing values
- Try feature scaling
- Increase model complexity
- Check for data leakage

**Overfitting:**
- Reduce model complexity
- Add regularization
- Use more training data
- Apply cross-validation

**Long Training Time:**
- Reduce dataset size for testing
- Use simpler models
- Optimize hyperparameters
- Check feature dimensionality

**Memory Issues:**
- Use batch processing
- Reduce feature dimensions with PCA
- Use sparse matrices if applicable

## 📚 Additional Resources

- [Scikit-learn Classification Guide](https://scikit-learn.org/stable/supervised_learning.html)
- [Understanding Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [Random Forest Documentation](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)

---

**Next Steps**: Setelah menguasai classification, lanjut ke [regression](../regression/) untuk memprediksi nilai kontinu!