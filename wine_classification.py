# Program Klasifikasi Wine menggunakan Random Forest
# Dataset: Wine recognition dataset dari scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

def main():
    print("=== PROGRAM KLASIFIKASI WINE MENGGUNAKAN RANDOM FOREST ===\n")
    
    # 1. Load dataset
    print("1. Loading dataset Wine...")
    wine = load_wine()
    X = wine.data  # Features (13 fitur kimia wine)
    y = wine.target  # Target (3 kelas wine: 0, 1, 2)
    
    # Informasi dataset
    print(f"Jumlah sampel: {X.shape[0]}")
    print(f"Jumlah fitur: {X.shape[1]}")
    print(f"Jumlah kelas: {len(np.unique(y))}")
    print(f"Nama kelas: {wine.target_names}")
    print(f"Nama fitur: {wine.feature_names[:5]}... (dan 8 lainnya)")
    
    # 2. Explorasi data sederhana
    print("\n2. Explorasi Data:")
    df = pd.DataFrame(X, columns=wine.feature_names)
    df['target'] = y
    print("Distribusi kelas:")
    print(df['target'].value_counts().sort_index())
    
    print("\nStatistik deskriptif beberapa fitur utama:")
    print(df[['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'target']].describe())
    
    # 3. Split data training dan testing
    print("\n3. Membagi data (80% training, 20% testing)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Preprocessing - Standardisasi fitur
    print("4. Standardisasi fitur...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Training model Random Forest
    print("5. Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100,  # 100 pohon keputusan
        random_state=42,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1
    )
    
    rf_model.fit(X_train_scaled, y_train)
    print("Training selesai!")
    
    # 6. Prediksi dan evaluasi
    print("\n6. Evaluasi Model:")
    
    # Prediksi pada data training
    y_train_pred = rf_model.predict(X_train_scaled)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    
    # Prediksi pada data testing
    y_test_pred = rf_model.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"Akurasi Training: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Akurasi Testing: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=wine.target_names))
    
    # 7. Feature Importance
    print("\n7. Feature Importance (Top 10):")
    feature_importance = pd.DataFrame({
        'feature': wine.feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(feature_importance.head(10))
    
    # 8. Confusion Matrix
    print("\n8. Confusion Matrix:")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    # 9. Visualisasi (opsional - untuk environment yang mendukung matplotlib)
    try:
        print("\n9. Membuat visualisasi...")
        
        # Plot 1: Feature Importance
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        top_features = feature_importance.head(10)
        plt.barh(top_features['feature'], top_features['importance'])
        plt.title('Top 10 Feature Importance')
        plt.xlabel('Importance')
        
        # Plot 2: Confusion Matrix
        plt.subplot(2, 2, 2)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=wine.target_names,
                    yticklabels=wine.target_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # Plot 3: Distribusi kelas
        plt.subplot(2, 2, 3)
        plt.bar(wine.target_names, np.bincount(y))
        plt.title('Distribusi Kelas dalam Dataset')
        plt.xlabel('Kelas Wine')
        plt.ylabel('Jumlah Sampel')
        
        # Plot 4: Scatter plot 2 fitur terpenting
        plt.subplot(2, 2, 4)
        top_2_features = feature_importance.head(2)['feature'].tolist()
        feature_idx = [wine.feature_names.tolist().index(f) for f in top_2_features]
        
        scatter = plt.scatter(X[:, feature_idx[0]], X[:, feature_idx[1]], 
                            c=y, cmap='viridis', alpha=0.7)
        plt.xlabel(top_2_features[0])
        plt.ylabel(top_2_features[1])
        plt.title('Scatter Plot 2 Fitur Terpenting')
        plt.colorbar(scatter)
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Visualisasi tidak dapat ditampilkan: {e}")
    
    # 10. Contoh prediksi sampel baru
    print("\n10. Contoh Prediksi Sampel Baru:")
    sample_idx = 0  # Ambil sampel pertama dari test set
    sample_data = X_test_scaled[sample_idx].reshape(1, -1)
    prediction = rf_model.predict(sample_data)[0]
    probability = rf_model.predict_proba(sample_data)[0]
    actual = y_test[sample_idx]
    
    print(f"Sampel fitur: {X_test[sample_idx][:5]}... (5 dari 13 fitur)")
    print(f"Prediksi: {wine.target_names[prediction]} (Kelas {prediction})")
    print(f"Aktual: {wine.target_names[actual]} (Kelas {actual})")
    print(f"Probabilitas: {dict(zip(wine.target_names, probability.round(4)))}")
    
    print(f"\n=== PROGRAM SELESAI ===")
    print(f"Model berhasil mengklasifikasi wine dengan akurasi {test_accuracy*100:.2f}%")

if __name__ == "__main__":
    main()
