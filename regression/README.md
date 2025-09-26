# Regression Examples

Folder ini berisi contoh implementasi algoritma **regression** untuk memprediksi nilai kontinu.

## 📋 Daftar Contoh

### 1. Prediksi Harga Rumah (`housing_regression.py`)
**Memprediksi harga median rumah di California.**

- **Dataset**: California Housing dataset
- **Metode**: Ridge Regression (Regularized Linear Regression)
- **Features**: 8 fitur demografis dan geografis (pendapatan, umur rumah, dll.)
- **Target**: Nilai median rumah (kontinu)
- **Expected R² Score**: ~0.6-0.7

**Key Learning Points:**
- ✅ Perbedaan antara Linear, Ridge, dan Lasso Regression.
- ✅ Pentingnya feature scaling untuk model linear.
- ✅ Analisis residual untuk diagnosis model.
- ✅ Interpretasi koefisien model.
- ✅ Hyperparameter tuning untuk parameter regularisasi (alpha).

```bash
# Run example
python housing_regression.py
```

## 🎯 Regression Fundamentals

Regression adalah supervised learning task untuk memprediksi **nilai numerik (kontinu)**.

### Key Concepts:
- **Features (X)**: Variabel independen.
- **Target (y)**: Variabel dependen yang ingin diprediksi.
- **Model Fit**: Menemukan fungsi matematika yang paling baik memetakan X ke y.
- **Residuals**: Perbedaan antara nilai aktual dan nilai prediksi (`y_true - y_pred`).

### Evaluation Metrics:
- **Mean Absolute Error (MAE)**: Rata-rata dari nilai absolut error.
- **Mean Squared Error (MSE)**: Rata-rata dari kuadrat error.
- **Root Mean Squared Error (RMSE)**: Akar dari MSE, dalam unit yang sama dengan target.
- **R-squared (R²)**: Proporsi varians target yang dapat dijelaskan oleh model.

---
**Next Steps**: Lanjut ke [clustering](../clustering/) untuk menemukan pola dalam data tanpa label.