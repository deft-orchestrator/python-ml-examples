# Program Deteksi Anomali menggunakan Isolation Forest, One-Class SVM, dan LOF
# Dataset: Data sintetis dengan anomali

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score, roc_auc_score

def main():
    print("=== PROGRAM DETEKSI ANOMALI DENGAN BERBAGAI METODE ===\n")

    # 1. Generate synthetic data
    print("1. Membuat dataset sintetis...")
    n_samples = 500
    n_inliers = int(n_samples * 0.9)
    n_outliers = n_samples - n_inliers

    # Inliers (data normal)
    X_inliers, _ = make_blobs(n_samples=n_inliers, centers=[[2, 2]],
                              cluster_std=[1.0], random_state=42)

    # Outliers (anomali)
    X_outliers = np.random.uniform(low=-4, high=8, size=(n_outliers, 2))

    # Gabungkan data
    X = np.vstack([X_inliers, X_outliers])

    # Buat label asli (1 untuk inlier, -1 untuk outlier)
    y_true = np.ones(n_samples)
    y_true[-n_outliers:] = -1

    print(f"Total sampel: {n_samples}")
    print(f"Inliers: {n_inliers} (90%)")
    print(f"Outliers: {n_outliers} (10%)")

    # 2. Preprocessing
    print("\n2. Standardisasi fitur...")
    X_scaled = StandardScaler().fit_transform(X)

    # 3. Model Comparison
    print("\n3. Membandingkan model deteksi anomali...")

    # contamination = persentase outlier yang diharapkan
    contamination_rate = n_outliers / n_samples

    models = {
        'Isolation Forest': IsolationForest(
            contamination=contamination_rate,
            random_state=42
        ),
        'One-Class SVM': OneClassSVM(
            nu=contamination_rate,  # nu ~ contamination rate
            kernel='rbf',
            gamma=0.1
        ),
        'Local Outlier Factor (LOF)': LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination_rate,
            novelty=True  # novelty=True untuk bisa predict()
        )
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        # Fit model dan prediksi
        if name == 'Local Outlier Factor (LOF)':
            # LOF tidak punya predict() di mode asli, fit_predict() digunakan
            # Untuk novelty detection, kita fit di training set
            model.fit(X_scaled)
            y_pred = model.predict(X_scaled)
        else:
            y_pred = model.fit_predict(X_scaled)

        # Evaluasi
        # (Label 1=inlier, -1=outlier. Kita sesuaikan untuk metrik)
        f1 = f1_score(y_true, y_pred, pos_label=-1)
        roc_auc = roc_auc_score(y_true, model.decision_function(X_scaled))

        results[name] = {
            'predictions': y_pred,
            'f1_score': f1,
            'roc_auc': roc_auc
        }

        print(f"  F1 Score (outliers): {f1:.4f}")
        print(f"  ROC AUC Score: {roc_auc:.4f}")

    # 4. Visualisasi hasil
    print("\n4. Membuat visualisasi...")

    try:
        n_models = len(models)
        fig, axes = plt.subplots(1, n_models + 1, figsize=(20, 5))

        # Plot 1: Data asli
        axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='coolwarm', alpha=0.7)
        axes[0].set_title('Data Asli (Merah=Outlier)')
        axes[0].set_xlabel('Fitur 1')
        axes[0].set_ylabel('Fitur 2')

        # Plot untuk setiap model
        for i, (name, result) in enumerate(results.items()):
            ax = axes[i+1]

            # Buat grid untuk decision boundary
            xx, yy = np.meshgrid(np.linspace(-5, 9, 50), np.linspace(-5, 9, 50))
            Z = models[name].decision_function(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)

            # Plot decision boundary
            ax.contourf(xx, yy, Z, levels=np.linspace(Z.min(), 0, 7), cmap=plt.cm.PuBu)
            ax.contour(xx, yy, Z, levels=[0], linewidths=2, colors='darkred')

            # Plot data points
            ax.scatter(X[:, 0], X[:, 1], c=result['predictions'], cmap='coolwarm', alpha=0.7)

            ax.set_title(f'{name}\nF1={result["f1_score"]:.3f}, AUC={result["roc_auc"]:.3f}')
            ax.set_xlabel('Fitur 1')
            ax.set_ylabel('Fitur 2')

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Visualisasi tidak dapat ditampilkan: {e}")

    # 5. Ringkasan
    print("\n=== RINGKASAN ===")
    print("Model\t\t\tF1 Score (Outlier)\tROC AUC")
    print("-" * 50)
    for name, result in results.items():
        print(f"{name:25s}\t{result['f1_score']:.4f}\t\t\t{result['roc_auc']:.4f}")

    best_f1_model = max(results, key=lambda name: results[name]['f1_score'])
    best_auc_model = max(results, key=lambda name: results[name]['roc_auc'])

    print(f"\nModel terbaik berdasarkan F1 Score: {best_f1_model}")
    print(f"Model terbaik berdasarkan ROC AUC: {best_auc_model}")
    print("\nCatatan: One-Class SVM dan LOF sensitif terhadap parameter (gamma, n_neighbors).")

    print("\n=== PROGRAM SELESAI ===")

if __name__ == "__main__":
    main()