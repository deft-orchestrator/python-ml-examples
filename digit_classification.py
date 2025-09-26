# Program Klasifikasi Digit (0-9) menggunakan SVM
# Dataset: Digits dataset dari scikit-learn (8x8 pixel images)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report, 
                           confusion_matrix, precision_recall_fscore_support)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

def plot_digits_sample(X, y, n_samples=24):
    """Plot sample digits"""
    fig, axes = plt.subplots(4, 6, figsize=(10, 6))
    for i, ax in enumerate(axes.flat):
        if i < n_samples:
            # Reshape dari 64 features ke 8x8 image
            image = X[i].reshape(8, 8)
            ax.imshow(image, cmap='gray')
            ax.set_title(f'Label: {y[i]}')
        ax.axis('off')
    plt.tight_layout()
    return fig

def main():
    print("=== PROGRAM KLASIFIKASI DIGIT (0-9) DENGAN SVM ===\n")
    
    # 1. Load dataset
    print("1. Loading dataset Digits...")
    digits = load_digits()
    X = digits.data    # 64 features (8x8 pixel values)
    y = digits.target  # 10 classes (0-9)
    
    # Informasi dataset
    print(f"Jumlah sampel: {X.shape[0]:,}")
    print(f"Jumlah fitur: {X.shape[1]} (8x8 pixel images)")
    print(f"Jumlah kelas: {len(np.unique(y))} (digit 0-9)")
    print(f"Shape gambar: 8 x 8 pixels")
    print(f"Pixel values range: {X.min():.0f} - {X.max():.0f}")
    
    # 2. Explorasi data
    print("\n2. Explorasi Data:")
    
    # Distribusi kelas
    class_counts = np.bincount(y)
    print("Distribusi kelas (digit):")
    for digit, count in enumerate(class_counts):
        print(f"  Digit {digit}: {count} sampel ({count/len(y)*100:.1f}%)")
    
    # Statistik pixel
    print(f"\nStatistik pixel:")
    print(f"Mean pixel value: {X.mean():.2f}")
    print(f"Std pixel value: {X.std():.2f}")
    
    # Check for constant features
    constant_features = (X.std(axis=0) == 0).sum()
    print(f"Constant features: {constant_features}")
    
    # 3. Visualisasi sample data
    print("\n3. Visualisasi sample digits...")
    
    try:
        plt.figure(figsize=(15, 10))
        
        # Plot sample digits
        plt.subplot(2, 3, 1)
        for i in range(10):
            # Ambil sample pertama dari setiap digit
            idx = np.where(y == i)[0][0]
            plt.subplot(2, 5, i+1)
            plt.imshow(X[idx].reshape(8, 8), cmap='gray')
            plt.title(f'Digit {i}')
            plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Sample visualization tidak dapat ditampilkan: {e}")
    
    # 4. Split data
    print("\n4. Membagi data (80% training, 20% testing)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]:,} sampel")
    print(f"Test set: {X_test.shape[0]:,} sampel")
    
    # Cek distribusi setelah split
    print("Distribusi kelas di training set:")
    train_counts = np.bincount(y_train)
    for digit, count in enumerate(train_counts):
        print(f"  Digit {digit}: {count} sampel")
    
    # 5. Feature scaling
    print("\n5. Standardisasi fitur...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Scaled features - Mean: {X_train_scaled.mean():.4f}, Std: {X_train_scaled.std():.4f}")
    
    # 6. Model comparison
    print("\n6. Perbandingan Model Klasifikasi:")
    
    models = {
        'SVM (RBF)': SVC(kernel='rbf', random_state=42),
        'SVM (Linear)': SVC(kernel='linear', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                   cv=5, scoring='accuracy')
        
        # Fit and predict
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )
        
        results[name] = {
            'CV_accuracy_mean': cv_scores.mean(),
            'CV_accuracy_std': cv_scores.std(),
            'Test_accuracy': accuracy,
            'Test_precision': precision,
            'Test_recall': recall,
            'Test_f1': f1,
            'model': model,
            'predictions': y_pred
        }
        
        print(f"  CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Test F1-Score: {f1:.4f}")
    
    # 7. Hyperparameter tuning untuk SVM (model terbaik)
    print("\n7. Hyperparameter Tuning untuk SVM (RBF)...")
    
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
    }
    
    svm_grid = GridSearchCV(
        SVC(kernel='rbf', random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    svm_grid.fit(X_train_scaled, y_train)
    
    print(f"Best parameters: {svm_grid.best_params_}")
    print(f"Best CV score: {svm_grid.best_score_:.4f}")
    
    # 8. Final model evaluation
    print("\n8. Evaluasi Model Final (Optimal SVM):")
    best_svm = svm_grid.best_estimator_
    y_pred_final = best_svm.predict(X_test_scaled)
    
    # Final metrics
    final_accuracy = accuracy_score(y_test, y_pred_final)
    
    print(f"Final Test Accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred_final, 
                              target_names=[f'Digit {i}' for i in range(10)]))
    
    # 9. Confusion Matrix Analysis
    print("\n9. Analisis Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_final)
    
    print("Confusion Matrix:")
    print(cm)
    
    # Per-class accuracy
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    print(f"\nPer-class Accuracy:")
    for i, acc in enumerate(class_accuracy):
        print(f"  Digit {i}: {acc:.4f} ({acc*100:.1f}%)")
    
    # Most confused pairs
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    np.fill_diagonal(cm_normalized, 0)  # Remove diagonal
    
    max_confusion_idx = np.unravel_index(cm_normalized.argmax(), cm_normalized.shape)
    print(f"\nMost confused pair: Digit {max_confusion_idx[0]} → Digit {max_confusion_idx[1]} "
          f"({cm_normalized[max_confusion_idx]:.3f})")
    
    # 10. Error Analysis
    print("\n10. Analisis Kesalahan Prediksi:")
    
    # Find misclassified samples
    misclassified_idx = np.where(y_test != y_pred_final)[0]
    print(f"Total misclassified: {len(misclassified_idx)} dari {len(y_test)} "
          f"({len(misclassified_idx)/len(y_test)*100:.1f}%)")
    
    # Show some misclassified examples
    if len(misclassified_idx) > 0:
        print("\nContoh kesalahan klasifikasi (5 pertama):")
        for i, idx in enumerate(misclassified_idx[:5]):
            actual = y_test[idx]
            predicted = y_pred_final[idx]
            print(f"  Sample {idx}: Actual={actual}, Predicted={predicted}")
    
    # 11. Visualisasi lengkap
    print("\n11. Membuat visualisasi...")
    
    try:
        plt.figure(figsize=(16, 12))
        
        # Plot 1: Model comparison
        plt.subplot(2, 4, 1)
        model_names = list(results.keys())
        accuracies = [results[name]['Test_accuracy'] for name in model_names]
        colors = ['blue', 'green', 'orange', 'red']
        
        bars = plt.bar(model_names, accuracies, color=colors, alpha=0.7)
        plt.ylabel('Test Accuracy')
        plt.title('Model Comparison')
        plt.xticks(rotation=45)
        plt.ylim(0.9, 1.0)  # Focus on high accuracy range
        
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # Plot 2: Class distribution
        plt.subplot(2, 4, 2)
        plt.bar(range(10), class_counts, alpha=0.7)
        plt.xlabel('Digit')
        plt.ylabel('Count')
        plt.title('Class Distribution')
        plt.xticks(range(10))
        
        # Plot 3: Confusion Matrix Heatmap
        plt.subplot(2, 4, 3)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=range(10), yticklabels=range(10))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # Plot 4: Per-class accuracy
        plt.subplot(2, 4, 4)
        plt.bar(range(10), class_accuracy, alpha=0.7, color='green')
        plt.xlabel('Digit')
        plt.ylabel('Accuracy')
        plt.title('Per-Class Accuracy')
        plt.xticks(range(10))
        plt.ylim(0.9, 1.0)
        
        # Plot 5-8: Sample misclassified digits
        if len(misclassified_idx) >= 4:
            for i in range(4):
                plt.subplot(2, 4, 5 + i)
                idx = misclassified_idx[i]
                image = X_test[idx].reshape(8, 8)
                plt.imshow(image, cmap='gray')
                plt.title(f'True: {y_test[idx]}, Pred: {y_pred_final[idx]}')
                plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Additional plot: Feature importance using PCA
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        # Average digit representation
        avg_digits = []
        for digit in range(10):
            avg_digit = X_train[y_train == digit].mean(axis=0)
            avg_digits.append(avg_digit)
        
        for i in range(10):
            plt.subplot(2, 5, i + 1)
            plt.imshow(avg_digits[i].reshape(8, 8), cmap='gray')
            plt.title(f'Avg {i}')
            plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Visualisasi tidak dapat ditampilkan: {e}")
    
    # 12. PCA Analysis
    print("\n12. Analisis PCA (Dimensionality Reduction):")
    
    pca = PCA()
    X_train_pca = pca.fit_transform(X_train_scaled)
    
    # Explained variance
    cumsum_var = np.cumsum(pca.explained_variance_ratio_)
    n_components_90 = np.argmax(cumsum_var >= 0.9) + 1
    n_components_95 = np.argmax(cumsum_var >= 0.95) + 1
    
    print(f"Components needed for 90% variance: {n_components_90}/64")
    print(f"Components needed for 95% variance: {n_components_95}/64")
    
    # Test SVM with reduced dimensions
    pca_reduced = PCA(n_components=n_components_90)
    X_train_pca_red = pca_reduced.fit_transform(X_train_scaled)
    X_test_pca_red = pca_reduced.transform(X_test_scaled)
    
    svm_pca = SVC(**svm_grid.best_params_, random_state=42)
    svm_pca.fit(X_train_pca_red, y_train)
    y_pred_pca = svm_pca.predict(X_test_pca_red)
    
    pca_accuracy = accuracy_score(y_test, y_pred_pca)
    print(f"SVM accuracy with PCA ({n_components_90} components): {pca_accuracy:.4f}")
    print(f"Accuracy difference: {final_accuracy - pca_accuracy:.4f}")
    
    # 13. Prediction confidence analysis
    print("\n13. Analisis Confidence Prediksi:")
    
    # Decision function scores (confidence)
    decision_scores = best_svm.decision_function(X_test_scaled)
    
    # Find most and least confident predictions
    confidence_scores = []
    for i in range(len(y_test)):
        # Max decision score for predicted class
        pred_class = y_pred_final[i]
        # For multi-class SVM, we need to handle decision scores differently
        max_score = np.max(decision_scores[i])
        confidence_scores.append(max_score)
    
    confidence_scores = np.array(confidence_scores)
    
    print(f"Average confidence: {confidence_scores.mean():.4f}")
    print(f"Confidence std: {confidence_scores.std():.4f}")
    
    # Most confident correct predictions
    correct_mask = (y_test == y_pred_final)
    if correct_mask.sum() > 0:
        most_confident_correct = np.argmax(confidence_scores[correct_mask])
        correct_indices = np.where(correct_mask)[0]
        most_conf_idx = correct_indices[most_confident_correct]
        print(f"Most confident correct: Sample {most_conf_idx}, "
              f"True: {y_test[most_conf_idx]}, Pred: {y_pred_final[most_conf_idx]}, "
              f"Confidence: {confidence_scores[most_conf_idx]:.4f}")
    
    # 14. Contoh prediksi sampel baru
    print("\n14. Contoh Prediksi Sampel Baru:")
    
    # Ambil beberapa sampel dari test set
    sample_indices = [0, 10, 20, 30]
    
    for i, idx in enumerate(sample_indices):
        sample_data = X_test_scaled[idx:idx+1]
        prediction = best_svm.predict(sample_data)[0]
        confidence = confidence_scores[idx]
        actual = y_test[idx]
        
        print(f"\nSample {i+1}:")
        print(f"  Actual: {actual}")
        print(f"  Predicted: {prediction}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Correct: {'Yes' if actual == prediction else 'No'}")
    
    # 15. Summary dan insights
    print(f"\n=== RINGKASAN & INSIGHTS ===")
    print(f"• Model terbaik: SVM (RBF) dengan C={svm_grid.best_params_['C']}, "
          f"γ={svm_grid.best_params_['gamma']}")
    print(f"• Akurasi final: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    print(f"• Total error: {len(misclassified_idx)} dari {len(y_test)} sampel")
    
    print(f"\n• Digit paling sulit dikenali: {np.argmin(class_accuracy)} "
          f"(akurasi: {class_accuracy[np.argmin(class_accuracy)]*100:.1f}%)")
    print(f"• Digit paling mudah dikenali: {np.argmax(class_accuracy)} "
          f"(akurasi: {class_accuracy[np.argmax(class_accuracy)]*100:.1f}%)")
    
    print(f"\n• PCA dapat mengurangi dimensi dari 64 ke {n_components_90} "
          f"dengan minimal loss accuracy ({final_accuracy - pca_accuracy:.3f})")
    
    print(f"• SVM dengan RBF kernel sangat efektif untuk digit recognition")
    print(f"• Feature scaling crucial untuk performa SVM yang optimal")
    
    print("\n=== PROGRAM SELESAI ===")

if __name__ == "__main__":
    main()
