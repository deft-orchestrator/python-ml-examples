# Program Clustering Iris menggunakan K-Means
# Dataset: Iris dataset dari scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.decomposition import PCA

def main():
    print("=== PROGRAM CLUSTERING IRIS MENGGUNAKAN K-MEANS ===\n")
    
    # 1. Load dataset
    print("1. Loading dataset Iris...")
    iris = load_iris()
    X = iris.data  # Features (4 fitur: panjang/lebar sepal dan petal)
    y_true = iris.target  # True labels (untuk evaluasi)
    
    # Informasi dataset
    print(f"Jumlah sampel: {X.shape[0]}")
    print(f"Jumlah fitur: {X.shape[1]}")
    print(f"Nama fitur: {iris.feature_names}")
    print(f"Spesies: {iris.target_names}")
    
    # 2. Explorasi data
    print("\n2. Explorasi Data:")
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species'] = y_true
    print("Distribusi spesies:")
    species_counts = pd.Series(y_true).value_counts().sort_index()
    for i, count in species_counts.items():
        print(f"  {iris.target_names[i]}: {count}")
    
    print("\nStatistik deskriptif:")
    print(df.describe().round(2))
    
    # 3. Preprocessing - Standardisasi
    print("\n3. Standardisasi fitur...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. Mencari optimal number of clusters menggunakan Elbow Method
    print("4. Mencari jumlah cluster optimal (Elbow Method)...")
    inertias = []
    silhouette_scores = []
    k_range = range(2, 11)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
    
    # Tampilkan hasil
    print("K\tInertia\t\tSilhouette Score")
    for i, k in enumerate(k_range):
        print(f"{k}\t{inertias[i]:.2f}\t\t{silhouette_scores[i]:.4f}")
    
    # 5. Training K-Means dengan k=3 (sesuai jumlah spesies asli)
    print(f"\n5. Training K-Means dengan k=3...")
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    print("Training selesai!")
    print(f"Cluster centers shape: {kmeans.cluster_centers_.shape}")
    
    # 6. Evaluasi clustering
    print("\n6. Evaluasi Clustering:")
    
    # Adjusted Rand Index (membandingkan dengan true labels)
    ari_score = adjusted_rand_score(y_true, cluster_labels)
    sil_score = silhouette_score(X_scaled, cluster_labels)
    
    print(f"Adjusted Rand Index: {ari_score:.4f}")
    print(f"Silhouette Score: {sil_score:.4f}")
    print(f"Inertia (within-cluster sum of squares): {kmeans.inertia_:.2f}")
    
    # 7. Analisis hasil clustering
    print("\n7. Analisis Hasil Clustering:")
    df_result = df.copy()
    df_result['cluster'] = cluster_labels
    
    print("Distribusi cluster:")
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    for cluster, count in cluster_counts.items():
        print(f"  Cluster {cluster}: {count} sampel")
    
    # Cross-tabulation antara cluster dan spesies asli
    print("\nCross-tabulation (Cluster vs Spesies Asli):")
    crosstab = pd.crosstab(cluster_labels, y_true, 
                          rownames=['Cluster'], colnames=['Spesies'])
    crosstab.columns = iris.target_names
    print(crosstab)
    
    # 8. Cluster centers dalam ruang asli
    print("\n8. Cluster Centers (dalam ruang asli):")
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(centers_original, columns=iris.feature_names)
    centers_df.index = [f'Cluster {i}' for i in range(optimal_k)]
    print(centers_df.round(2))
    
    # 9. Visualisasi menggunakan PCA untuk dimensi reduction
    print("\n9. Membuat visualisasi...")
    
    try:
        # PCA untuk mengurangi dimensi ke 2D untuk visualisasi
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        centers_pca = pca.transform(kmeans.cluster_centers_)
        
        plt.figure(figsize=(15, 12))
        
        # Plot 1: Elbow Method
        plt.subplot(2, 3, 1)
        plt.plot(k_range, inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method untuk Optimal k')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Silhouette Scores
        plt.subplot(2, 3, 2)
        plt.plot(k_range, silhouette_scores, 'ro-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Score vs k')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Clustering Results (PCA space)
        plt.subplot(2, 3, 3)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                            cmap='viridis', alpha=0.7, s=50)
        plt.scatter(centers_pca[:, 0], centers_pca[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, label='Centroids')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('K-Means Clustering (PCA space)')
        plt.colorbar(scatter)
        plt.legend()
        
        # Plot 4: True Species (untuk perbandingan)
        plt.subplot(2, 3, 4)
        scatter2 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_true, 
                             cmap='Set1', alpha=0.7, s=50)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('True Species Labels')
        plt.colorbar(scatter2)
        
        # Plot 5: Feature comparison (2 fitur terpenting)
        plt.subplot(2, 3, 5)
        scatter3 = plt.scatter(X[:, 2], X[:, 3], c=cluster_labels, 
                             cmap='viridis', alpha=0.7, s=50)
        centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
        plt.scatter(centers_orig[:, 2], centers_orig[:, 3], 
                   c='red', marker='x', s=200, linewidths=3, label='Centroids')
        plt.xlabel('Petal Length (cm)')
        plt.ylabel('Petal Width (cm)')
        plt.title('Clustering: Petal Length vs Width')
        plt.colorbar(scatter3)
        plt.legend()
        
        # Plot 6: Cluster sizes
        plt.subplot(2, 3, 6)
        plt.bar(range(optimal_k), cluster_counts.sort_index())
        plt.xlabel('Cluster')
        plt.ylabel('Number of Samples')
        plt.title('Cluster Sizes')
        plt.xticks(range(optimal_k))
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Visualisasi tidak dapat ditampilkan: {e}")
    
    # 10. Prediksi cluster untuk sampel baru
    print("\n10. Contoh Prediksi Cluster untuk Sampel Baru:")
    
    # Buat sampel baru (nilai rata-rata dari setiap fitur)
    new_sample = np.array([[5.8, 3.0, 4.3, 1.3]])  # Contoh bunga iris baru
    new_sample_scaled = scaler.transform(new_sample)
    predicted_cluster = kmeans.predict(new_sample_scaled)[0]
    
    # Hitung jarak ke setiap centroid
    distances = np.linalg.norm(new_sample_scaled - kmeans.cluster_centers_, axis=1)
    
    print(f"Sampel baru: {new_sample[0]}")
    print(f"Fitur: Sepal Length={new_sample[0][0]}, Sepal Width={new_sample[0][1]}")
    print(f"       Petal Length={new_sample[0][2]}, Petal Width={new_sample[0][3]}")
    print(f"Prediksi cluster: {predicted_cluster}")
    print("Jarak ke setiap centroid:")
    for i, dist in enumerate(distances):
        print(f"  Cluster {i}: {dist:.4f}")
    
    # 11. Ringkasan interpretasi
    print(f"\n=== INTERPRETASI HASIL ===")
    print(f"• Dataset Iris berhasil dikelompokkan menjadi {optimal_k} cluster")
    print(f"• Adjusted Rand Index: {ari_score:.4f} (semakin mendekati 1, semakin mirip dengan pengelompokan asli)")
    print(f"• Silhouette Score: {sil_score:.4f} (0.5-0.7 = reasonable, >0.7 = strong structure)")
    
    # Analisis setiap cluster
    print(f"\nKarakteristik setiap cluster (rata-rata fitur):")
    for i in range(optimal_k):
        cluster_data = X[cluster_labels == i]
        cluster_mean = np.mean(cluster_data, axis=0)
        print(f"Cluster {i}:")
        for j, feature in enumerate(iris.feature_names):
            print(f"  {feature}: {cluster_mean[j]:.2f}")
        print()
    
    print("=== PROGRAM SELESAI ===")

if __name__ == "__main__":
    main()
